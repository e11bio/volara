import logging
import multiprocessing
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING

import daisy
import numpy as np
from funlib.geometry import Coordinate, Roi
from funlib.persistence.arrays.array import stored_chunks

from volara.logging import get_log_basedir, set_log_basedir

from ..artifacts import Artifact, drop_all
from ..datasets import ArraySchedulerName, Dataset, MaskDataset, array_scheduler
from ..utils import PydanticRoi, StrictBaseModel
from ..workers import Worker

if TYPE_CHECKING:
    from .pipeline import Pipeline

logger = logging.getLogger(__name__)


class BlockwiseTask(StrictBaseModel, ABC):
    roi: PydanticRoi | None = None
    """
    An optional `roi` defining the total region to output.
    """
    num_workers: int = 1
    """
    The number of workers that will be started to process blocks in parallel
    """
    num_cache_workers: int | None = None
    """
    The number of threads running the process_block function per worker.
    This allows you to start e.g. 4 gpu workers, each with 1 copy of the gpu loaded
    and running 8 threads to read, pre/postprocess, and write your data; maximizing
    your gpu utilization.
    """
    worker_config: Worker | None = None
    """
    The configuration for each worker you start. This allows you to specify
    arguments for running workers on various platforms such as slurm/lsf clusters
    or AWS EC2.
    """
    _out_array_dtype: np.dtype = np.dtype(np.uint8)
    """
    The output array data type
    """

    fit: str
    """
    The strategy to use for blocks that overhang your total write roi.
    """
    read_write_conflict: bool
    """
    Whether blocks have read/write dependencies on neighborhing blocks requiring
    a specific ordering to the block processing to compute a seamless result.
    """
    resource_tracking: bool = True
    """
    Ask daisy to measure every block: wall time, CPU time, peak RSS and IO
    bytes of the worker process while it ran the block. The figures land in
    the tracking group under :attr:`tracking_path` beside the done markers,
    and daisy prints them in its Resource Utilization panel after the run.
    """
    uses_gpu: bool = False
    """
    Ask daisy to also measure the GPU for every block: the peak GPU memory
    of the worker process while it ran the block (``gpu_mem_bytes``, summed
    over its devices) and the mean utilisation of those devices
    (``gpu_util_pct``), sampled from NVML inside the worker. Set it on a task
    whose workers compute on a GPU; it has no effect without
    :attr:`resource_tracking`. A worker NVML does not list on any device (no
    GPU, no NVIDIA driver, a block that ran on the CPU) records no reading.

    Like :attr:`resource_tracking` it only says what is measured: it is no
    part of :attr:`task_name`, so changing it keeps the task's completed
    blocks and outputs.
    """
    block_timeout: float | None = None
    """
    Per-block timeout in seconds. ``None`` (the default) delegates to daisy's
    default (600s). daisy v2 always enforces a timeout -- there is no "unlimited"
    option -- so blocks should be sized to process well within it; a task whose
    single block legitimately runs long (e.g. the global mutex watershed) must set
    an explicit large value instead (see ``GraphMWS``). When a block exceeds the
    timeout daisy reclaims it and retries under ``max_retries``.
    """
    array_scheduler: ArraySchedulerName | None = "single-threaded"
    """
    The dask scheduler the workers compute array reads with. Every array a
    worker opens through :meth:`Dataset.array` (in :meth:`process_block_func`
    and while processing blocks) is opened with
    ``funlib.persistence.open_ds(..., scheduler=array_scheduler)``.

    ``"single-threaded"`` (the default) runs each read in the worker's own
    thread: daisy already runs one block per worker, so dask's thread pool would
    only add contention, and with many workers per machine it oversubscribes
    the cores. ``None`` leaves the choice to dask (its threaded scheduler for
    arrays), which is what volara did before this field existed.
    """
    skip_mask: MaskDataset | None = None
    """
    An optional per-block skip mask (a :class:`~volara.datasets.MaskDataset`): a
    zarr array with one cell per block of this task (see
    :attr:`block_grid_shape`), nonzero = skip the block, zero = run it. Cell
    ``(0, 0, ...)`` is the first block of ``write_roi`` whatever the context.

    It is handed to daisy as ``Task(skip_mask=...)``. Masked blocks are reported
    as skipped and release their downstream dependencies, but are not recorded
    as done, so the mask applies to the run it is passed to: a later run with a
    narrower mask (or none) runs the blocks it no longer covers, and blocks that
    completed stay done. A mask of the wrong shape is rejected before the run
    starts.
    """

    def __hash__(self):
        return hash(self.task_name)

    @property
    @abstractmethod
    def task_name(self) -> str:
        """
        A unique identifier for a task. This allows us to store log files
        in an unambiguous location as well as storing a block_done dataset
        that allows us to cache completed blocks and resume processing
        at a later time.
        """
        pass

    @property
    @abstractmethod
    def write_roi(self) -> Roi:
        """
        The total roi of any data output by a task.
        """
        pass

    @property
    @abstractmethod
    def write_size(self) -> Coordinate:
        """
        The write size of each block processed as part of a task.
        """
        pass

    @property
    @abstractmethod
    def context_size(self) -> Coordinate | tuple[Coordinate, Coordinate]:
        """
        The amount of context needed to process each block for a task.
        """
        pass

    def init(self):
        """
        Any one time initializations that need to be made before starting a
        task such as creating dbs and zarrs.
        """
        pass

    @abstractmethod
    def process_block_func(self):
        """
        A constructor for a function that will take a single block
        as input and process it.
        """
        pass

    @property
    def artifacts(self) -> list[Artifact]:
        """
        Everything this task writes: whole arrays
        (:class:`~volara.datasets.Dataset`), look up tables
        (:class:`~volara.lut.LUT`) and, for a graph, the parts of it the task
        writes (:class:`~volara.dbs.GraphPart`: the nodes, the edges, and
        each attribute as a part of its own). No two tasks name the same
        part; :mod:`volara.artifacts` says which task owns which.
        A task that writes nothing has none, which is the default.

        A task class written before this property, which declares
        :attr:`output_datasets` and not ``artifacts``, reports those arrays
        here, so it is not taken for a task that writes nothing. Anything
        else it writes (a graph, a look up table) it shall declare by
        overriding this property.

        :meth:`drop_artifacts` removes exactly these, and the bytes the task
        wrote are :func:`volara.artifacts.total_bytes` of them at any time
        after it ran. ``bytes`` is ``None`` for an artifact whose size cannot
        be measured (see :class:`~volara.artifacts.Artifact`), and the total
        is then ``None`` too. Temporary files, worker logs and block tracking
        are not artifacts.
        """
        if type(self).output_datasets is not BlockwiseTask.output_datasets:
            return list(self.output_datasets)
        return []

    @property
    def output_datasets(self) -> list[Dataset]:
        """
        The arrays among :attr:`artifacts`.
        """
        return [a for a in self.artifacts if isinstance(a, Dataset)]

    def check_output_block_grids(self) -> None:
        """Verify every block covers whole stored units (shards when sharded, else chunks)
        of each output array and starts on that array's unit grid.

        ``daisy`` anchors the block grid at ``write_roi.offset``, so a block that is a
        multiple of the stored unit size can still straddle units if
        ``write_roi.offset - array.roi.offset`` is not a multiple of the unit. Writing
        a partial chunk or shard triggers a read-modify-write, so concurrent writers
        silently overwrite one another. Checked fail-closed on the driver after
        :meth:`init` and before any worker starts, regardless of ``num_workers``.
        """
        dims = self.write_roi.dims
        for ds in self.output_datasets:
            try:
                arr = ds.array("r")
            except FileNotFoundError:
                continue
            unit = stored_chunks(arr._source_data)
            if unit is None:
                continue
            spatial_unit = Coordinate(unit[len(unit) - dims :])
            vs = arr.voxel_size
            rel = self.write_roi.offset - arr.roi.offset
            for label, val in (
                ("write_size", self.write_size),
                ("relative offset", rel),
            ):
                bad_vs = [d for d in range(dims) if val[d] % vs[d] != 0]
                if bad_vs:
                    raise ValueError(
                        f"{self.task_name}: {label} {tuple(val)} for {ds.store} is not "
                        f"an exact multiple of voxel_size {tuple(vs)} on axes {bad_vs}."
                    )
            block_vox = self.write_size / vs
            off_vox = rel / vs
            bad_size = [d for d in range(dims) if block_vox[d] % spatial_unit[d] != 0]
            bad_off = [d for d in range(dims) if off_vox[d] % spatial_unit[d] != 0]
            if bad_size or bad_off:
                what = (
                    "shards"
                    if getattr(arr._source_data, "shards", None) is not None
                    else "chunks"
                )
                unit_world = spatial_unit * vs
                shifted = self.write_roi.shift(-arr.roi.offset)
                shrink_roi = shifted.snap_to_grid(unit_world, "shrink").shift(
                    arr.roi.offset
                )
                grow_roi = shifted.snap_to_grid(unit_world, "grow").shift(
                    arr.roi.offset
                )
                details = []
                if bad_size:
                    details.append(
                        f"block size {tuple(block_vox)} is not a whole multiple of "
                        f"{what} {tuple(spatial_unit)} on axes {bad_size}"
                    )
                if bad_off:
                    details.append(
                        f"relative offset {tuple(off_vox)} is off the {what[:-1]} "
                        f"grid {tuple(spatial_unit)} on axes {bad_off}"
                    )
                raise ValueError(
                    f"{self.task_name}: blocks do not align to the {what} of "
                    f"{ds.store} ({what}={tuple(spatial_unit)} voxels, "
                    f"block={tuple(block_vox)} voxels, "
                    f"relative_offset={tuple(off_vox)} voxels): "
                    f"{'; '.join(details)}. "
                    f"Aligned ROI suggestions in array frame: "
                    f"shrink={shrink_roi}, grow={grow_roi}."
                )

    def drop_artifacts(self):
        """
        A helper function to reset anything produced by a task
        to a clean state equivalent to not having run the task at all:
        every one of :attr:`artifacts` is dropped, and nothing else.
        Dropping a task that added attributes to a graph leaves its nodes,
        its edges and the other attributes; dropping the task that created
        the edges leaves the nodes and their attributes; dropping the task
        that created the nodes removes the graph (see
        :meth:`volara.dbs.GraphPart.drop`).
        """
        drop_all(self.artifacts)

    @property
    def block_write_roi(self) -> Roi:
        """
        The write roi of a block with zero offset
        """
        return Roi((0,) * self.write_size.dims, self.write_size)

    @property
    def block_grid_shape(self) -> Coordinate:
        """
        The number of blocks per axis: the shape a :attr:`skip_mask` must
        have. Computed from :attr:`write_roi` and :attr:`write_size` alone, so a
        mask can be built without building the task: ``fit="valid"`` drops a
        partial trailing block, ``overhang`` and ``shrink`` keep it, matching
        ``daisy.Task.block_grid_shape``.
        """
        shape = self.write_roi.shape
        if self.fit == "valid":
            return shape // self.write_size
        return -(-shape // self.write_size)

    @property
    def meta_dir(self) -> Path:
        """
        The path to the meta directory where we will store log files
        and a block done cache for resuming work if processing is
        interrupted.
        """
        return get_log_basedir() / f"{self.task_name}-meta"

    @property
    def config_file(self) -> Path:
        """
        The config file that will be used to serialize this task for
        logging purposes.
        """
        return self.meta_dir / "config.json"

    @property
    def tracking_path(self) -> Path:
        """
        The directory daisy keeps this task's block tracking in (which blocks
        are done, how often each failed). Handed to ``daisy.Task`` as
        ``tracking_path``; :meth:`drop` removes it with the rest of
        :attr:`meta_dir` so every block is recomputed.
        """
        return self.meta_dir / "blocks_done"

    def process_roi(self, roi: Roi, context: Coordinate | None = None):
        """
        A helper function to process a given roi without needing to start a
        whole blockwise job.
        """
        read_roi = roi if context is None else roi.grow(context, context)
        block = daisy.Block(roi, read_roi, roi)
        with array_scheduler(self.array_scheduler):
            with self.process_block_func() as process_block:
                process_block(block)

    def drop(self, drop_outputs: bool = True) -> None:
        """
        A helper function to drop any artifacts produced by a task
        and return to a state identical to before having executed the
        task.

        Args:
            drop_outputs: whether to also delete this task's outputs via
                :meth:`drop_artifacts`. ``True`` (the default) is the full reset
                described above, and is what ``drop()`` has always done. Pass
                ``False`` to clear only the meta directory -- the worker logs and
                the block-done cache -- which forces every block to be recomputed
                on the next run while leaving the existing outputs (datasets, dbs,
                luts) in place to be overwritten block by block.
        """
        # reset the blocks_done ds so that the task is rerun
        if self.meta_dir.exists():
            rmtree(self.meta_dir)
        if drop_outputs:
            self.drop_artifacts()

    def worker_func(self):
        """
        The function defining how workers are started.
        """
        worker_config = self.worker_config
        if worker_config is not None:
            config_file = self.config_file

            with open(config_file, "w") as f:
                f.write(self.model_dump_json())

            logging.info(f"Running block with config {config_file}...")
            task_name = self.task_name

            # Only these three locals may be captured below. daisy pickles the
            # spawn function into one driver-side helper per worker slot, and a
            # closure over `self` would ship the whole task and import its
            # module graph (torch, gunpowder, ...) into every helper: about
            # 1 GB of driver RAM per slot on a Predict task, versus 32 MB.
            def run_worker():
                cmd = worker_config.get_command(config_file, task_name)
                # daisy v2 cloudpickles this spawn function into a worker
                # subprocess and expects it to BLOCK for the worker's lifetime --
                # a spawn fn that returns early is treated as a dead worker and
                # respawned (up to max_worker_restarts). get_command therefore
                # builds a blocking submission on every backend (local child
                # process, sbatch --wait, bsub -K); a fire-and-forget submit (bare
                # sbatch/bsub) would trip the v2 respawn loop and leak the real
                # cluster job.
                return subprocess.run(cmd)

            return run_worker

        else:
            return self.process_blocks

    def process_blocks(self):
        """
        Start our workers and run through every block until a task
        is complete.
        """
        with ExitStack() as stack:
            stack.enter_context(array_scheduler(self.array_scheduler))
            process_block = stack.enter_context(self.process_block_func())

            def worker_loop():
                client = daisy.Client()
                # TODO: this shouldn't be necessary, daisy should be doing this for us
                try:
                    set_log_basedir(client.context["logdir"])  # type: ignore[non-subscriptable]
                except KeyError as e:
                    raise ValueError(client.context) from e
                # arrays opened while processing blocks (not only in the setup
                # above) get the same scheduler, also in a cache worker process
                with array_scheduler(self.array_scheduler):
                    while True:
                        logger.info("getting block")
                        with ExitStack() as worker_stack:
                            block = worker_stack.enter_context(client.acquire_block())
                            logger.info(f"got block {block}")

                            if block is None:
                                break

                            process_block(block)

            if self.num_cache_workers is not None:
                workers = [
                    multiprocessing.Process(target=worker_loop)
                    for _ in range(self.num_cache_workers)
                ]

                for worker in workers:
                    worker.start()

                for worker in workers:
                    worker.join()

            else:
                worker_loop()

    @contextmanager
    def task(
        self,
        upstream_tasks: daisy.Task | list[daisy.Task] | None = None,
        multiprocessing: bool = True,
    ) -> Generator[daisy.Task, None, None]:
        """
        Builds a `daisy.Task` that puts together everything necessary to run a task
        blockwise.
        """

        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.init()
        self.check_output_block_grids()

        context = self.context_size
        if not isinstance(context, Coordinate):
            assert isinstance(context, tuple)
            context_low, context_high = context[0], context[1]
        else:
            context_low, context_high = context, context

        with ExitStack() as stack:
            if multiprocessing:
                process_func = self.worker_func()
            else:
                stack.enter_context(array_scheduler(self.array_scheduler))
                process_block_func = self.process_block_func()
                process_block = stack.enter_context(process_block_func)

                def process_func(block):
                    process_block(block)

            task = daisy.Task(
                self.task_name,
                total_roi=self.write_roi.grow(context_low, context_high),
                read_roi=self.block_write_roi.grow(context_low, context_high),
                write_roi=self.block_write_roi,
                process_function=process_func,
                read_write_conflict=self.read_write_conflict,
                fit=self.fit,
                max_workers=self.num_workers,
                tracking_path=str(self.tracking_path),
                resource_tracking=self.resource_tracking,
                uses_gpu=self.uses_gpu,
                skip_mask=(
                    self.skip_mask.array("r")[:] if self.skip_mask is not None else None
                ),
                max_retries=2,
                timeout=self.block_timeout,
                upstream_tasks=(
                    (
                        upstream_tasks
                        if isinstance(upstream_tasks, list)
                        else [upstream_tasks]
                    )
                    if upstream_tasks is not None
                    else None
                ),
            )

            yield task

    def run_blockwise(
        self,
        multiprocessing: bool = True,
    ):
        """
        Execute this task blockwise.

        Returns daisy's ``{task_id: TaskState}`` map for BOTH the multiprocessing and serial
        paths. Before volara 2.0 the multiprocessing path returned ``daisy.run_blockwise``'s
        collapsed bool, which under daisy 1.x reported ``True`` even when blocks failed.
        Returning the states lets callers inspect ``failed_count`` / ``orphaned_count`` /
        ``is_done()`` and react to an incomplete run instead of silently accepting a partial
        output. Note that a non-empty dict is always truthy: ``if not task.run_blockwise()``
        no longer detects failure; check ``states[task.task_name].failed_count`` instead.
        """
        with self.task(multiprocessing=multiprocessing) as task:
            tasks = [task]
            if multiprocessing:
                # daisy v2's Server.run_blockwise returns the {task_id: TaskState}
                # map natively, so the old 1.x ThreadPool/IOLooper/progress-monitor
                # states workaround is no longer needed.
                return daisy.Server().run_blockwise(tasks)
            # Serial path: module-level run_blockwise returns a bool unless
            # return_states=True (see daisy._runner), so request the states map to
            # keep the same {task_id: TaskState} contract as the distributed path.
            return daisy.run_blockwise(tasks, multiprocessing=False, return_states=True)

    def __add__(self, other: "BlockwiseTask | Pipeline") -> "Pipeline":
        """
        The task or pipeline (`task`) gets run in series after `self`.

        This means that every node in `self` without outgoing edges
        gets an edge to all nodes in `task` without incoming edges.
        """
        from .pipeline import Pipeline

        if isinstance(other, Pipeline):
            return Pipeline(self) + other
        elif isinstance(other, BlockwiseTask):
            return Pipeline(self) + Pipeline(other)
        else:
            raise NotImplementedError(
                f"We do not support other with type {type(other)}"
            )

    def __or__(self, other: "BlockwiseTask | Pipeline") -> "Pipeline":
        """
        The task or pipeline (`task`) gets run in parallel with `self`.

        Task graphs are merged, but no edges are added.
        """
        from .pipeline import Pipeline

        if isinstance(other, Pipeline):
            return Pipeline(self) | other
        elif isinstance(other, BlockwiseTask):
            return Pipeline(self) | Pipeline(other)
        else:
            raise NotImplementedError(
                f"We do not support other with type {type(other)}"
            )
