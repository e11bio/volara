from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from funlib.geometry import Coordinate, Roi
from funlib.persistence.arrays import prepare_ds

from volara.blockwise import CLAHE, ApplyShift, ComputeShift, LambdaTask
from volara.blockwise.blockwise import BlockwiseTask
from volara.datasets import Labels, Raw


def _prepare_raw(
    path: Path,
    data: np.ndarray,
    *,
    voxel_size: Coordinate,
    offset: Coordinate,
    chunk_shape: Coordinate,
    sharding: bool,
    inner_chunk_shape: Coordinate | None = None,
    axis_names: list[str] | None = None,
    types: list[str] | None = None,
) -> Raw:
    kwargs: dict = {
        "shape": data.shape,
        "offset": offset,
        "voxel_size": voxel_size,
        "chunk_shape": chunk_shape,
        "dtype": data.dtype,
        "mode": "w",
        "sharding": sharding,
    }
    if axis_names is not None:
        kwargs["axis_names"] = axis_names
    if types is not None:
        kwargs["types"] = types
    if sharding and inner_chunk_shape is not None:
        kwargs["inner_chunk_shape"] = inner_chunk_shape
    prepare_ds(path, **kwargs)[:] = data
    return Raw(store=path, sharding=sharding, inner_chunk_shape=inner_chunk_shape)


@pytest.mark.parametrize("sharding", [True, False])
def test_offset_off_chunk_grid_is_refused(tmp_path: Path, sharding: bool):
    data = np.linspace(0, 255, 256 * 256, dtype=np.uint8).reshape(256, 256)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(0, 0),
        chunk_shape=Coordinate(64, 64),
        sharding=sharding,
    )
    out_ds = Raw(store=tmp_path / "data.zarr" / "clahe", sharding=sharding)
    task = CLAHE(
        in_arr=in_ds,
        out_arr=out_ds,
        block_size=Coordinate(64, 64),
        kernel=Coordinate(16, 16),
        roi=Roi((32, 32), (128, 128)),
        num_workers=2,
    )

    with pytest.raises(ValueError, match="grid"):
        task.run_blockwise(multiprocessing=False)
    assert not task.tracking_path.exists()


def test_offset_on_inner_chunk_but_off_shard_is_refused(tmp_path: Path):
    data = np.linspace(0, 255, 256 * 256, dtype=np.uint8).reshape(256, 256)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(0, 0),
        chunk_shape=Coordinate(64, 64),
        sharding=True,
        inner_chunk_shape=Coordinate(16, 16),
    )
    out_ds = Raw(
        store=tmp_path / "data.zarr" / "clahe",
        sharding=True,
        inner_chunk_shape=Coordinate(16, 16),
    )
    task = CLAHE(
        in_arr=in_ds,
        out_arr=out_ds,
        block_size=Coordinate(64, 64),
        kernel=Coordinate(16, 16),
        roi=Roi((16, 16), (128, 128)),
        num_workers=2,
    )

    with pytest.raises(ValueError, match="shards"):
        task.run_blockwise(multiprocessing=False)
    assert not task.tracking_path.exists()


@pytest.mark.parametrize("sharding", [True, False])
def test_block_smaller_than_unit_is_refused(tmp_path: Path, sharding: bool):
    data = np.ones((128, 128), dtype=np.float32)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(0, 0),
        chunk_shape=Coordinate(64, 64),
        sharding=sharding,
    )
    out_path = tmp_path / "data.zarr" / "out"
    prepare_ds(
        out_path,
        shape=(128, 128),
        offset=Coordinate(0, 0),
        voxel_size=Coordinate(1, 1),
        chunk_shape=Coordinate(64, 64),
        dtype=np.uint8,
        mode="w",
        sharding=sharding,
    )
    out_ds = Labels(store=out_path, sharding=sharding)
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        init_out=False,
        lambda_func=lambda x: x.astype(np.uint8),
        block_size=Coordinate(32, 32),
        num_workers=2,
    )

    with pytest.raises(ValueError, match="block"):
        task.run_blockwise(multiprocessing=False)
    assert not task.tracking_path.exists()


@pytest.mark.parametrize("sharding", [True, False])
def test_lambda_patch_window_off_grid_is_refused(tmp_path: Path, sharding: bool):
    data = np.ones((128, 128), dtype=np.float32)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(0, 0),
        chunk_shape=Coordinate(64, 64),
        sharding=sharding,
    )
    out_path = tmp_path / "data.zarr" / "out"
    prepare_ds(
        out_path,
        shape=(160, 160),
        offset=Coordinate(-16, -16),
        voxel_size=Coordinate(1, 1),
        chunk_shape=Coordinate(64, 64),
        dtype=np.uint8,
        mode="w",
        sharding=sharding,
    )
    out_ds = Labels(store=out_path, sharding=sharding)
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        init_out=False,
        roi=Roi((0, 0), (128, 128)),
        lambda_func=lambda x: x.astype(np.uint8),
        block_size=Coordinate(64, 64),
        num_workers=2,
    )

    with pytest.raises(ValueError, match="grid"):
        task.run_blockwise(multiprocessing=False)
    assert not task.tracking_path.exists()


@pytest.mark.parametrize("sharding", [True, False])
def test_single_worker_with_cache_workers_is_still_checked(
    tmp_path: Path, sharding: bool
):
    data = np.linspace(0, 255, 256 * 256, dtype=np.uint8).reshape(256, 256)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(0, 0),
        chunk_shape=Coordinate(64, 64),
        sharding=sharding,
    )
    out_ds = Raw(store=tmp_path / "data.zarr" / "clahe", sharding=sharding)
    task = CLAHE(
        in_arr=in_ds,
        out_arr=out_ds,
        block_size=Coordinate(64, 64),
        kernel=Coordinate(16, 16),
        roi=Roi((32, 32), (128, 128)),
        num_workers=1,
        num_cache_workers=2,
    )

    with pytest.raises(ValueError, match="grid"):
        with task.task(multiprocessing=True):
            pass
    assert not task.tracking_path.exists()


@pytest.mark.parametrize("sharding", [True, False])
def test_offset_not_multiple_of_voxel_size_is_refused(tmp_path: Path, sharding: bool):
    data = np.ones((4, 8, 8), dtype=np.float32)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(40, 10, 10),
        offset=Coordinate(0, 0, 0),
        chunk_shape=Coordinate(2, 4, 4),
        sharding=sharding,
    )
    out_path = tmp_path / "data.zarr" / "out"
    prepare_ds(
        out_path,
        shape=(4, 8, 8),
        offset=Coordinate(0, 0, 0),
        voxel_size=Coordinate(40, 10, 10),
        chunk_shape=Coordinate(2, 4, 4),
        dtype=np.uint8,
        mode="w",
        sharding=sharding,
    )
    out_ds = Labels(store=out_path, sharding=sharding)
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        init_out=False,
        roi=Roi((20, 0, 0), (80, 40, 40)),
        lambda_func=lambda x: x.astype(np.uint8),
        block_size=Coordinate(2, 4, 4),
        num_workers=1,
    )

    with pytest.raises(ValueError, match="voxel_size"):
        task.run_blockwise(multiprocessing=False)
    assert not task.tracking_path.exists()


def test_stored_chunks_none_is_skipped(tmp_path: Path, monkeypatch):
    data = np.ones((16, 16), dtype=np.float32)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(0, 0),
        chunk_shape=Coordinate(8, 8),
        sharding=False,
    )
    out_ds = Raw(store=tmp_path / "data.zarr" / "out", sharding=False)
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        roi=Roi((3, 3), (8, 8)),
        lambda_func=lambda x: x,
        block_size=Coordinate(8, 8),
    )
    task.init()
    monkeypatch.setattr("volara.blockwise.blockwise.stored_chunks", lambda _d: None)
    task.check_output_block_grids()


@pytest.mark.parametrize("sharding", [True, False])
def test_aligned_relative_offset_runs(tmp_path: Path, sharding: bool):
    data = np.arange(192 * 192, dtype=np.float32).reshape(192, 192)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(16, 16),
        chunk_shape=Coordinate(64, 64),
        sharding=sharding,
    )
    out_path = tmp_path / "data.zarr" / "out"
    prepare_ds(
        out_path,
        shape=(192, 192),
        offset=Coordinate(16, 16),
        voxel_size=Coordinate(1, 1),
        chunk_shape=Coordinate(64, 64),
        dtype=np.float32,
        mode="w",
        sharding=sharding,
    )
    out_ds = Raw(store=out_path, sharding=sharding)
    roi = Roi((80, 80), (128, 128))
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        init_out=False,
        roi=roi,
        lambda_func=lambda x: x * 2,
        block_size=Coordinate(64, 64),
        num_workers=2,
    )

    states = task.run_blockwise(multiprocessing=False)
    assert states[task.task_name].failed_count == 0
    np.testing.assert_array_equal(out_ds.array("r")[roi], in_ds.array("r")[roi] * 2)


@pytest.mark.parametrize("sharding", [True, False])
def test_anisotropic_aligned_runs(tmp_path: Path, sharding: bool):
    data = np.arange(6 * 12 * 12, dtype=np.float32).reshape(6, 12, 12)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(40, 10, 10),
        offset=Coordinate(40, 30, 50),
        chunk_shape=Coordinate(2, 4, 4),
        sharding=sharding,
    )
    out_ds = Raw(store=tmp_path / "data.zarr" / "out", sharding=sharding)
    roi = Roi((120, 70, 90), (160, 80, 80))
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        roi=roi,
        lambda_func=lambda x: x + 1,
        block_size=Coordinate(2, 4, 4),
        num_workers=1,
    )

    states = task.run_blockwise(multiprocessing=False)
    assert states[task.task_name].failed_count == 0
    np.testing.assert_array_equal(out_ds.array("r")[roi], in_ds.array("r")[roi] + 1)


def test_unprepared_output_is_skipped(tmp_path: Path):
    unprepared = Raw(store=tmp_path / "missing.zarr" / "out")

    class UnpreparedTask(BlockwiseTask):
        task_type: Literal["unprepared"] = "unprepared"
        out_ds: Raw
        fit: Literal["shrink"] = "shrink"
        read_write_conflict: Literal[False] = False

        @property
        def task_name(self) -> str:
            return "unprepared-task"

        @property
        def write_roi(self) -> Roi:
            return Roi((0, 0), (16, 16))

        @property
        def write_size(self) -> Coordinate:
            return Coordinate(8, 8)

        @property
        def context_size(self) -> Coordinate:
            return Coordinate(0, 0)

        @property
        def output_datasets(self):
            return [self.out_ds]

        @contextmanager
        def process_block_func(self):
            def process_block(block):
                pass

            yield process_block

    task = UnpreparedTask(out_ds=unprepared)
    task.check_output_block_grids()
    with task.task(multiprocessing=False) as daisy_task:
        assert daisy_task.task_id == "unprepared-task"


@pytest.mark.parametrize("sharding", [True, False])
def test_compute_shift_and_apply_shift_pass(tmp_path: Path, sharding: bool):
    base = np.zeros((9, 9, 9), dtype=np.float32)
    base[2:7, 2:7, 2:7] = 1.0
    img = np.stack([base, base], axis=0)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        img,
        voxel_size=Coordinate(1, 1, 1),
        offset=Coordinate(0, 0, 0),
        chunk_shape=Coordinate(2, 3, 3, 3),
        sharding=sharding,
        axis_names=["c^", "z", "y", "x"],
        types=["channel", "space", "space", "space"],
    )
    shifts_ds = Raw(store=tmp_path / "data.zarr" / "shifts", sharding=sharding)
    aligned_ds = Raw(store=tmp_path / "data.zarr" / "aligned", sharding=sharding)
    interp_ds = Raw(store=tmp_path / "data.zarr" / "interp", sharding=sharding)

    compute = ComputeShift(
        intensities=in_ds,
        shifts=shifts_ds,
        block_size=Coordinate(3, 3, 3),
        context=Coordinate(3, 3, 3),
    )
    compute_states = compute.run_blockwise(multiprocessing=False)
    assert compute_states[compute.task_name].failed_count == 0

    apply = ApplyShift(
        intensities=in_ds,
        shifts=shifts_ds,
        aligned=aligned_ds,
        interp_shifts=interp_ds,
    )
    apply_states = apply.run_blockwise(multiprocessing=False)
    assert apply_states[apply.task_name].failed_count == 0
    assert aligned_ds.array("r").shape == (2, 9, 9, 9)
    assert interp_ds.array("r").shape == (2, 3, 9, 9, 9)


@pytest.mark.parametrize("sharding", [True, False])
def test_error_message_suggests_aligned_rois(tmp_path: Path, sharding: bool):
    data = np.ones((192, 192), dtype=np.float32)
    in_ds = _prepare_raw(
        tmp_path / "data.zarr" / "raw",
        data,
        voxel_size=Coordinate(1, 1),
        offset=Coordinate(16, 16),
        chunk_shape=Coordinate(64, 64),
        sharding=sharding,
    )
    out_path = tmp_path / "data.zarr" / "out"
    prepare_ds(
        out_path,
        shape=(192, 192),
        offset=Coordinate(16, 16),
        voxel_size=Coordinate(1, 1),
        chunk_shape=Coordinate(64, 64),
        dtype=np.uint8,
        mode="w",
        sharding=sharding,
    )
    out_ds = Labels(store=out_path, sharding=sharding)
    task = LambdaTask(
        in_data=in_ds,
        out_data=out_ds,
        init_out=False,
        roi=Roi((32, 32), (128, 128)),
        lambda_func=lambda x: x.astype(np.uint8),
        block_size=Coordinate(64, 64),
    )

    with pytest.raises(ValueError) as exc_info:
        task.run_blockwise(multiprocessing=False)

    msg = str(exc_info.value)
    what = "shards" if sharding else "chunks"
    assert task.task_name in msg
    assert str(out_ds.store) in msg
    assert what in msg
    assert "(64, 64)" in msg
    assert "(16, 16)" in msg
    assert "[80:144, 80:144]" in msg  # shrink in array frame (offset=(16, 16))
    assert "[16:208, 16:208]" in msg  # grow in array frame (offset=(16, 16))
