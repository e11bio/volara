"""``BlockwiseTask.resource_tracking`` is handed to daisy, which then writes
per-block resource figures beside the done markers; ``uses_gpu`` asks it to
measure the GPU as well."""

import numpy as np
import pytest
import zarr
from funlib.geometry import Coordinate
from funlib.persistence.arrays import prepare_ds

from volara.blockwise.lambda_task import LambdaTask
from volara.datasets import Labels, Raw


def _array(task, name):
    """One per-block array of the task's tracking group, flattened."""
    return np.asarray(zarr.open_array(task.tracking_path / name, mode="r")[:]).ravel()


def _task(tmp_path, **kwargs):
    data = np.linspace(0, 1, 400, dtype=np.float32).reshape(40, 10)
    in_path = tmp_path / "data.zarr" / "raw"
    prepare_ds(
        in_path,
        shape=data.shape,
        voxel_size=Coordinate(1, 1),
        dtype=data.dtype,
        mode="w",
    )[:] = data
    return LambdaTask(
        in_data=Raw(store=in_path),
        out_data=Labels(store=tmp_path / "data.zarr" / "out"),
        lambda_func=lambda x: (x > 0.5).astype(np.uint8),
        block_size=Coordinate(10, 10),
        **kwargs,
    )


@pytest.mark.parametrize("multiprocessing", [False, True])
def test_every_block_is_measured_by_default(tmp_path, multiprocessing):
    task = _task(tmp_path)
    assert task.resource_tracking

    task.run_blockwise(multiprocessing=multiprocessing)

    assert _array(task, "done").sum() == 4
    assert (_array(task, "wall_seconds") > 0).all()
    assert (_array(task, "peak_rss_bytes") > 0).all()


def test_tracking_off_keeps_only_the_done_markers(tmp_path):
    task = _task(tmp_path, resource_tracking=False)
    task.run_blockwise(multiprocessing=False)

    assert _array(task, "done").sum() == 4
    assert "wall_seconds" not in zarr.open_group(task.tracking_path, mode="r")


@pytest.mark.parametrize("kwargs, expected", [({}, False), ({"uses_gpu": True}, True)])
def test_uses_gpu_is_handed_to_daisy_and_off_by_default(tmp_path, kwargs, expected):
    with _task(tmp_path, **kwargs).task(multiprocessing=False) as task:
        assert task.uses_gpu is expected


def test_changing_uses_gpu_keeps_the_completed_blocks(tmp_path):
    measured = _task(tmp_path, uses_gpu=True)
    measured.run_blockwise(multiprocessing=False)

    task = _task(tmp_path)
    assert task.task_name == measured.task_name
    assert task.tracking_path == measured.tracking_path

    states = task.run_blockwise(multiprocessing=False)
    assert states[task.task_name].skipped_count == 4
