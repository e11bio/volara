import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from itertools import chain
from typing import Annotated, Literal

import daisy
import networkx as nx
import numpy as np
from daisy import Block
from funlib.geometry import Coordinate, Roi
from funlib.math import inv_cantor_number
from funlib.persistence.arrays import Array
from pydantic import Field

from ..artifacts import Artifact
from ..datasets import Affs, Labels
from ..dbs import CSR, GraphProvider, PostgreSQL, SQLite
from ..utils import PydanticCoordinate
from .blockwise import BlockwiseTask

logger = logging.getLogger(__file__)


class AffAgglom(BlockwiseTask):
    """
    A blockwise task that computes edges between supervoxels
    sharing affinity edges and stores statistics such as the
    mean affinity value between the supervoxels.
    """

    task_type: Literal["aff-agglom"] = "aff-agglom"
    db: Annotated[
        PostgreSQL | SQLite | CSR,
        Field(discriminator="db_type"),
    ]
    """
    The database containing nodes associated with the fragment supervoxels
    to which we will add the supervoxel edge affinity statistics
    """
    affs_data: Affs
    """
    The affs to read for creating supervoxel affinity statistics
    """
    frags_data: Labels
    """
    The labels array containing the supervoxels for computing affinity statistics
    """
    block_size: PydanticCoordinate
    """
    The blocksize within which to compute supervoxel affinity statistics
    """
    context: PydanticCoordinate
    """
    The amount of context to use when computing supervoxel affinity statistics
    """
    scores: dict[str, list[PydanticCoordinate]]
    """
    A dictionary of score names and their respective neighborhoods.
    This allows us to compute the affinity statistics in subgroups of the
    neighborhood. For example if you wanted to compute the mean affinity
    between fragments in x and y separately from z, you would provide
    a dictionary like so::

        scores = {
            "xy": [(1, 0, 0), (0, 1, 0)],
            "z": [(0, 0, 1)]
        }

    """

    reduction: Literal["mean", "min", "median", "max"] = "mean"
    """
    How each score reduces the affinities between two supervoxels to one
    value: the mean (the default), min, median or max over the boundary voxels
    of all the score's offsets, pooled. The median of an even count is the mean
    of the two middle values, as ``numpy.median`` takes it. A rerun on the same
    ``db`` with a different reduction keeps the stored scores; a new setting
    needs a new output.
    """

    existing_edges: bool = False
    """
    Whether another task creates the edges of ``db`` and this one adds its
    scores to them. It decides what this task owns (:attr:`artifacts`), and so
    what dropping it removes:

    - ``False`` (the default): this task creates the edges. It owns the
      ``edges`` part and every edge attribute ``db`` declares, written here
      or not, except ``other_edge_attrs``. Dropping it removes every edge.
    - ``True``: it owns only the attributes it writes. Dropping it blanks
      those and leaves every edge, the ones only this task added included:
      they are part of the ``edges`` the other task owns, and go when that
      task is dropped.

    Set it on all but one of the tasks that write edges into one graph. A
    task cannot find this out: the stored graph does not say which task
    wrote an edge. It changes nothing about what the task computes or
    writes, and does not invalidate what is stored.
    """
    other_edge_attrs: list[str] = []
    """
    Edge attributes of ``db`` that another task writes and owns, e.g. the
    attributes of a task with ``existing_edges``. The task that creates the
    edges leaves them out of its :attr:`artifacts`, so that no attribute has
    two owners. Not used when ``existing_edges`` is set.
    """

    bulk_write: bool = False
    """
    Whether to bulk-write to database (false by default). This removes/rebuilds
    indexes, and sets other useful flags for writing large amounts of data
    quickly, which can be useful for large runs to prevent database bottlenecks.
    """

    fit: Literal["shrink"] = "shrink"
    """
    The boundary behavior for our daisy task.
    """
    read_write_conflict: Literal[False] = False
    """
    We don't have read write conflicts in this task and can compute
    every block independently in an arbitrary order.
    """

    @property
    def task_name(self) -> str:
        return f"{self.db.id}-{self.task_type}"

    @property
    def write_roi(self) -> Roi:
        total_roi = self.frags_data.array("r").roi
        if self.roi is not None:
            total_roi = total_roi.intersect(self.roi)
        return total_roi

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.frags_data.array("r").voxel_size

    @property
    def context_size(self) -> Coordinate:
        return self.context * self.frags_data.array("r").voxel_size

    @property
    def artifacts(self) -> list[Artifact]:
        """The edges of ``db`` and, each a part of its own, every edge
        attribute ``db`` declares but ``other_edge_attrs``: the scores, and
        the ones no task writes (``distance``), which every edge stores as
        missing. With ``existing_edges``, the score attributes alone."""
        if self.existing_edges:
            return [self.db.edge_attr(name) for name in self.scores]
        return list(
            self.db.edge_parts(
                [a for a in self.db.graph_attrs[1] if a not in self.other_edge_attrs]
            )
        )

    def agglomerate(self, affs: np.ndarray, frags: np.ndarray, rag: nx.Graph):

        # Relabel fragments to a dense 1..k range so the cantor pairings in
        # boundary_affs stay small. np.unique(return_inverse=True) is this
        # relabel, done in C, rather than one full-array scan per fragment
        # (which was O(n_frags * n_voxels)).
        unique_vals, inverse = np.unique(frags, return_inverse=True)

        # 0 sorts first, so when background is present `inverse` already maps
        # 0 -> 0 and fragments -> 1..k. When the block has NO background,
        # `inverse` would map the lowest fragment id to 0 and silently turn it
        # into background, so shift by one in that case.
        has_background = unique_vals.size > 0 and unique_vals[0] == 0
        frags = inverse.reshape(frags.shape)
        if not has_background:
            frags = frags + 1
        frags = frags.astype(np.uint64)

        first_seq = 0 if has_background else 1
        rev_mapping = {
            seq + first_seq: int(orig) for seq, orig in enumerate(unique_vals)
        }
        num_frags = unique_vals.size - (1 if has_background else 0)

        if num_frags == 0:
            return

        # affs_data.neighborhood cannot be None, assert called to make mypy happy
        assert self.affs_data.neighborhood is not None

        def slices(offset: Coordinate):
            base_slice = tuple(
                slice(-m if m < 0 else None, -m if m > 0 else None) for m in offset
            )
            offset_slice = tuple(
                slice(m if m > 0 else None, m if m < 0 else None) for m in offset
            )
            return base_slice, offset_slice

        def boundary_affs(
            fragments: np.ndarray, affinities: np.ndarray, offset: Coordinate
        ) -> tuple[np.ndarray, np.ndarray]:
            """The cantor pairing of the two fragments and the affinity at every
            voxel where ``offset`` crosses from one fragment into another."""
            base_slice, offset_slice = slices(offset)
            base_frags = fragments[base_slice]
            base_affinities = affinities[base_slice]
            offset_frags = fragments[offset_slice]

            mask = (offset_frags != base_frags) & (offset_frags > 0) & (base_frags > 0)

            # Only voxels on a boundary between two distinct fragments carry an
            # edge - typically a few percent of the block. Select them first and
            # do all the arithmetic on that small array, rather than computing
            # full-volume cantor pairings and handing them to
            # scipy.ndimage.mean/sum_labels (which then rescan every voxel
            u_frags = offset_frags[mask].astype(np.uint64)
            v_frags = base_frags[mask].astype(np.uint64)

            # cantor pairing function, in integers:
            # 1/2 (k1 + k2)(k1 + k2 + 1) + k2
            # Kept in uint64 rather than float64 - the ids are exact here,
            # whereas float64 silently collides once the pairing exceeds 2**53.
            k1 = np.minimum(u_frags, v_frags)
            k2 = np.maximum(u_frags, v_frags)
            k_sum = k1 + k2
            return (k_sum * (k_sum + 1)) // 2 + k2, base_affinities[mask]

        def group(cantor_pairings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Each distinct pairing, and where in them each input falls."""
            return np.unique(cantor_pairings, return_inverse=True)

        def extremum(inverse: np.ndarray, size: int, weights: np.ndarray) -> np.ndarray:
            """The min or max, per ``reduction``, of each group's weights."""
            ufunc = np.minimum if self.reduction == "min" else np.maximum
            values = np.empty(size, dtype=weights.dtype)
            values[inverse] = weights  # one member of each group to start from
            ufunc.at(values, inverse, weights)
            return values

        def median(
            cantor_pairings: np.ndarray, weights: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            """Each distinct pairing and the median of its weights: NaN if any of
            them is NaN, as ``numpy.median`` takes it."""
            cantor_ids, inverse = group(cantor_pairings)
            counts = np.bincount(inverse)
            # sorted by affinity, then stably by pairing: each pairing's
            # affinities are a run in ascending order from starts to starts + counts,
            # any NaN last. Only the second sort need be stable, which makes this
            # faster than np.lexsort.
            by_weight = np.argsort(weights)
            ordered = weights[by_weight[np.argsort(inverse[by_weight], kind="stable")]]
            starts = np.cumsum(counts) - counts
            # each halved before adding, so integer affinities cannot overflow
            lower = ordered[starts + (counts - 1) // 2]
            upper = ordered[starts + counts // 2]
            last = ordered[starts + counts - 1]
            return cantor_ids, np.where(np.isnan(last), last, lower / 2 + upper / 2)

        def add_edges(score_name: str, cantor_ids: np.ndarray, values: np.ndarray):
            for cantor_id, value in zip(cantor_ids, values, strict=True):
                u, v = inv_cantor_number(int(cantor_id), dims=2)
                rag.add_edge(
                    rev_mapping[u], rev_mapping[v], **{score_name: float(value)}
                )

        neighborhood = list(self.affs_data.neighborhood)

        def offset_boundary(offset: Coordinate) -> tuple[np.ndarray, np.ndarray]:
            return boundary_affs(frags, affs[neighborhood.index(offset)], offset)

        if self.reduction == "median":
            # Only the median needs every boundary affinity of a score at once.
            for score_name, score_neighborhood in self.scores.items():
                if not score_neighborhood:
                    continue
                pairings, weights = zip(
                    *(offset_boundary(offset) for offset in score_neighborhood),
                    strict=True,
                )
                add_edges(
                    score_name,
                    *median(np.concatenate(pairings), np.concatenate(weights)),
                )
            return

        # The mean, min and max reduce one offset's boundary at a time, keeping
        # only the per-pair results, then combine those across a score's offsets.
        per_offset: dict[Coordinate, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for offset in set(chain(*self.scores.values())):
            pairings, weights = offset_boundary(offset)
            cantor_ids, inverse = group(pairings)
            counts = np.bincount(inverse)
            if self.reduction == "mean":
                values = np.bincount(inverse, weights=weights) / counts
            else:
                values = extremum(inverse, cantor_ids.size, weights)
            per_offset[offset] = (cantor_ids, values, counts)
            del pairings, weights, inverse

        for score_name, score_neighborhood in self.scores.items():
            if not score_neighborhood:
                continue
            offsets = [per_offset[offset] for offset in score_neighborhood]
            cantor_ids, inverse = group(
                np.concatenate([offset[0] for offset in offsets])
            )
            if self.reduction != "mean":
                values = np.concatenate([offset[1] for offset in offsets])
                add_edges(
                    score_name, cantor_ids, extremum(inverse, cantor_ids.size, values)
                )
                continue
            # The count-weighted mean of the offsets' means, summed in the order of
            # the score's offsets as 2.2.0's builtin ``sum`` did on Python 3.12 and
            # later (Neumaier's compensated sum), so the scores there are 2.2.0's.
            # (Python 3.11's ``sum`` is uncompensated: it can differ in the last bit.)
            totals = np.bincount(
                inverse, weights=np.concatenate([offset[2] for offset in offsets])
            )
            total = np.zeros(cantor_ids.size)
            compensation = np.zeros(cantor_ids.size)
            start = 0
            for _, values, counts in offsets:
                at = inverse[start : start + counts.size]
                start += counts.size
                term = values * counts / totals[at]
                partial = total[at] + term
                compensation[at] += np.where(
                    np.abs(total[at]) >= np.abs(term),
                    (total[at] - partial) + term,
                    (term - partial) + total[at],
                )
                total[at] = partial
            compensate = (compensation != 0) & np.isfinite(compensation)
            total[compensate] += compensation[compensate]
            add_edges(score_name, cantor_ids, total)

    def agglomerate_in_block(
        self, block: Block, affs: Array, frags: Array, rag_provider: GraphProvider
    ):

        frags_data = frags.to_ndarray(block.read_roi, fill_value=0)

        if self._bulk:
            rag = nx.Graph()
        else:
            rag = rag_provider[block.read_roi]
            # Note: cannot assert rag.number_of_edges() == 0 — read_roi
            # extends into neighboring blocks' write_rois (non-zero
            # context, read_write_conflict=False), so once any neighbor
            # commits its edges they show up here through the context
            # overlap. The downstream write_graph(write_roi) filter is
            # what keeps each edge attributed to a single block.

        affs_data = affs.to_ndarray(block.read_roi, fill_value=0)

        if affs_data.dtype == np.uint8:
            affs_data = affs_data.astype(np.float32) / 255.0

        self.agglomerate(
            affs_data,
            frags_data,
            rag,
        )

        if self._bulk:
            # In bulk mode the rag's nodes are bare (auto-created by
            # add_edge), so funlib's bulk_write_edges roi/position
            # filter would drop every edge — every node looks like
            # "no position". Filter here by fragment id instead: emit
            # edge (u, v) iff min(u, v) has voxels in block.write_roi.
            # Fragments that straddle block boundaries may be emitted
            # by more than one block; INSERT OR IGNORE in the bulk
            # insert keeps the first writer's row.
            write_frags_data = frags.to_ndarray(block.write_roi, fill_value=0)
            home_ids = {int(i) for i in np.unique(write_frags_data) if i != 0}
            filtered = nx.Graph()
            for u, v, data in rag.edges(data=True):
                if min(int(u), int(v)) in home_ids:
                    filtered.add_edge(u, v, **data)
            rag_provider.bulk_write_edges(filtered.nodes, filtered.edges, roi=None)
        else:
            rag_provider.write_graph(rag, block.write_roi, write_nodes=False)

    @property
    def _bulk(self) -> bool:
        """Whether blocks write through the bulk path: asked for, or the only
        way the database can be written."""
        return self.bulk_write or self.db.bulk_only

    def _task_context(self, worker, provider=None):
        """The bulk-write context of the task. A database that is only
        written in bulk counts the writes of the handle that entered the
        context, so a worker passes the ``provider`` its blocks write with."""
        if self._bulk:
            if provider is None or not self.db.bulk_only:
                provider = self.db.open("r+")
            return provider.bulk_write_mode(
                worker=worker, node_writes=False, edge_writes=True
            )
        return nullcontext()

    def init(self) -> None:
        self.db.init()

    @contextmanager
    def process_block_func(self) -> Generator[Callable, None, None]:
        affs = self.affs_data.array("r")
        frags = self.frags_data.array("r")
        rag_provider = self.db.open("r+")

        def process_block(block) -> None:
            self.agglomerate_in_block(
                block,
                affs,
                frags,
                rag_provider,
            )

        with self._task_context(worker=True, provider=rag_provider):
            yield process_block

    @contextmanager
    def task(
        self,
        upstream_tasks: daisy.Task | list[daisy.Task] | None = None,
        multiprocessing: bool = True,
    ) -> Generator[daisy.Task, None, None]:

        # temporary workaround since bulk_write_mode needs to modify the db
        self.init()

        with self._task_context(worker=False):
            with super().task(upstream_tasks, multiprocessing) as task:
                yield task
