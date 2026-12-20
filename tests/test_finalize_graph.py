"""Tests for CSR.defer_finalize and FinalizeGraph."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr
from funlib.geometry import Coordinate, Roi
from funlib.persistence.graphs import CSRGraphDataBase
from funlib.persistence.graphs.csr_graph_database import UnfinalizedWrites

from volara.blockwise import (
    AffAgglom,
    EdgeSimilarity,
    ExtractFrags,
    FinalizeGraph,
    get_blockwise_tasks_type,
)
from volara.datasets import Affs, Labels
from volara.dbs import CSR
from volara.workers import LocalWorker


def _read_csr_arrays(path: Path) -> dict[str, np.ndarray]:
    """Read every .npy array from the active CSR generation on disk."""
    import json

    meta = json.loads((path / "meta.json").read_text())
    gen = meta["generation"]
    assert gen is not None
    folder = path / gen
    return {p.stem: np.load(p) for p in sorted(folder.glob("*.npy"))}


def _assert_csr_arrays_equal(actual: Path, expected: Path) -> None:
    got = _read_csr_arrays(actual)
    want = _read_csr_arrays(expected)
    assert set(got) == set(want)
    for name in want:
        np.testing.assert_array_equal(
            got[name], want[name], err_msg=f"mismatch in {name}"
        )


def _run_ok(task, multiprocessing: bool = False):
    state = task.run_blockwise(multiprocessing=multiprocessing)[task.task_name]
    assert state.failed_count == 0
    assert state.orphaned_count == 0
    assert state.completed_count > 0
    return state


def _extract_and_agglom(
    affs_path: Path,
    frags_path: Path,
    db: CSR,
    block_size: Coordinate | None = None,
    context: Coordinate | None = None,
    multiprocessing: bool = False,
):
    if block_size is None:
        block_size = Coordinate(10, 10)
    if context is None:
        context = Coordinate(2, 2)
    extract = ExtractFrags(
        db=db,
        affs_data=Affs(store=affs_path),
        frags_data=Labels(store=frags_path),
        block_size=block_size,
        context=context,
        bias=[-0.5, -0.5],
    )
    agglom = AffAgglom(
        db=db,
        frags_data=Labels(store=frags_path),
        affs_data=Affs(store=affs_path),
        block_size=block_size,
        context=context,
        scores={"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
    )
    _run_ok(extract, multiprocessing=multiprocessing)
    _run_ok(agglom, multiprocessing=multiprocessing)
    return extract, agglom


@pytest.mark.parametrize("memory_budget", [None, 64 * 1024])
def test_deferred_extract_agglom_finalize_matches_standard(
    tmp_path, blocky_affs, memory_budget
):
    """(a) ExtractFrags + AffAgglom + FinalizeGraph matches non-deferred CSR bit-for-bit."""
    std_db = CSR(
        path=tmp_path / "standard.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "std_frags", std_db)

    def_db = CSR(
        path=tmp_path / "deferred.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=True,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "def_frags", def_db)

    finalize = FinalizeGraph(db=def_db, memory_budget=memory_budget)
    _run_ok(finalize, multiprocessing=False)

    assert def_db.pending_paths == []
    _assert_csr_arrays_equal(def_db.local, std_db.local)


def test_finalize_graph_with_extra_fields_configured_finalizes_main_graph(
    tmp_path, blocky_affs
):
    """(a) Extra fields on db must not cause FinalizeGraph to skip main-graph finalize."""
    std_db = CSR(
        path=tmp_path / "standard.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "std_frags", std_db)

    # Case 1: unfinalized from scratch (generation is None) with extra_fields configured on FinalizeGraph.
    def_db = CSR(
        path=tmp_path / "deferred.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=True,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "def_frags", def_db)
    extra_dir = tmp_path / "extra_attrs"
    db_with_extra = def_db.model_copy(update={"extra_fields": [extra_dir]})
    _run_ok(FinalizeGraph(db=db_with_extra), multiprocessing=False)
    assert def_db.pending_paths == []
    _assert_csr_arrays_equal(def_db.local, std_db.local)

    # Case 2: existing finalized generation + populated extra_fields dir + deferred edge writes.
    def_db2 = CSR(
        path=tmp_path / "deferred2.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=False,
    )
    frags2 = tmp_path / "z.zarr" / "def_frags2"
    extract2 = ExtractFrags(
        db=def_db2,
        affs_data=Affs(store=blocky_affs),
        frags_data=Labels(store=frags2),
        block_size=Coordinate(10, 10),
        context=Coordinate(2, 2),
        bias=[-0.5, -0.5],
    )
    _run_ok(extract2, multiprocessing=False)

    extra_dir2 = tmp_path / "extra_attrs2"
    extra_handle = CSR(
        path=def_db2.path, extra_fields=[extra_dir2], ndim=2, cell_size=4.0
    ).open("r+")
    nodes_data, _ = extra_handle.read_arrays(node_attrs=[])
    extra_handle.write_node_arrays(
        nodes_data["id"], emb=np.ones((len(nodes_data["id"]), 2), dtype=np.float32)
    )
    extra_handle.close()

    agglom_db2 = def_db2.model_copy(update={"defer_finalize": True})
    agglom2 = AffAgglom(
        db=agglom_db2,
        frags_data=Labels(store=frags2),
        affs_data=Affs(store=blocky_affs),
        block_size=Coordinate(10, 10),
        context=Coordinate(2, 2),
        scores={"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
    )
    _run_ok(agglom2, multiprocessing=False)
    assert len(def_db2.pending_paths) > 0

    _run_ok(
        FinalizeGraph(db=agglom_db2.model_copy(update={"extra_fields": [extra_dir2]})),
        multiprocessing=False,
    )
    assert def_db2.pending_paths == []
    _assert_csr_arrays_equal(def_db2.local, std_db.local)


def test_edge_similarity_honors_defer_finalize(tmp_path):
    """EdgeSimilarity defers finalize when out_db.defer_finalize=True."""
    in_path = tmp_path / "in.csr"
    ids = np.array([1, 2, 3], dtype=np.uint64)
    CSRGraphDataBase.from_arrays(
        in_path,
        ids,
        {
            "position": np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
            "size": np.array([10, 20, 30]),
            "embedding": np.array(
                [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            ),
        },
        np.array([1, 2], dtype=np.uint64),
        np.array([2, 3], dtype=np.uint64),
        {"w": np.array([1.0, 1.0], dtype=np.float32)},
        cell_size=5.0,
    ).close()

    std_out = CSR(
        path=tmp_path / "std_out.csr",
        edge_attrs={"sim": "float"},
        ndim=2,
        cell_size=5.0,
    )
    def_out = CSR(
        path=tmp_path / "def_out.csr",
        edge_attrs={"sim": "float"},
        ndim=2,
        cell_size=5.0,
        defer_finalize=True,
    )
    in_db = CSR(path=in_path, ndim=2, cell_size=5.0)
    roi = Roi((0, 0), (10, 10))

    _run_ok(
        EdgeSimilarity(
            db=in_db,
            out_db=std_out,
            scores={"sim": "w"},
            block_size=Coordinate(5, 5),
            roi=roi,
        )
    )
    _run_ok(
        EdgeSimilarity(
            db=in_db,
            out_db=def_out,
            scores={"sim": "w"},
            block_size=Coordinate(5, 5),
            roi=roi,
        )
    )

    with pytest.raises(UnfinalizedWrites):
        def_out.open("r").read_arrays()

    _run_ok(FinalizeGraph(db=def_out))
    _assert_csr_arrays_equal(def_out.local, std_out.local)


def test_reading_before_finalize_graph_raises_unfinalized_writes(tmp_path, blocky_affs):
    """(b) Reading a deferred CSR graph before FinalizeGraph raises UnfinalizedWrites."""
    db = CSR(
        path=tmp_path / "deferred.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=True,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "frags", db)

    assert len(db.pending_paths) > 0
    with pytest.raises(UnfinalizedWrites):
        db.open("r").read_graph()
    with pytest.raises(UnfinalizedWrites):
        db.open("r").read_arrays()

    _run_ok(FinalizeGraph(db=db))
    assert db.open("r").read_graph().number_of_nodes() > 0


def test_rerunning_finalize_graph_skips_completed_block(tmp_path, blocky_affs):
    """(c) Re-running FinalizeGraph skips the completed block via daisy tracking."""
    db = CSR(
        path=tmp_path / "deferred.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=True,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "frags", db)

    task = FinalizeGraph(db=db)
    first = _run_ok(task)
    assert first.skipped_count == 0
    assert first.completed_count == 1

    calls = []
    orig_finalize = CSRGraphDataBase.finalize

    def spy_finalize(self, *args, **kwargs):
        calls.append(self.path)
        return orig_finalize(self, *args, **kwargs)

    # Even if new segments were placed after completion, the done block is skipped.
    second_task = FinalizeGraph(db=db)
    orig = CSRGraphDataBase.finalize
    try:
        CSRGraphDataBase.finalize = spy_finalize  # type: ignore[method-assign]
        second = _run_ok(second_task)
    finally:
        CSRGraphDataBase.finalize = orig  # type: ignore[method-assign]

    assert second.skipped_count == 1
    assert second.completed_count == 1
    assert calls == []


def test_finalize_graph_resource_tracking_records_peak_memory(tmp_path, blocky_affs):
    """(d) resource_tracking=True records block peak memory in daisy's tracking store."""
    db = CSR(
        path=tmp_path / "deferred.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=True,
    )
    _extract_and_agglom(blocky_affs, tmp_path / "z.zarr" / "frags", db)

    task = FinalizeGraph(db=db, resource_tracking=True)
    _run_ok(task, multiprocessing=True)

    done = np.asarray(zarr.open_array(task.tracking_path / "done", mode="r")[:]).ravel()
    peak_rss = np.asarray(
        zarr.open_array(task.tracking_path / "peak_rss_bytes", mode="r")[:]
    ).ravel()
    wall = np.asarray(
        zarr.open_array(task.tracking_path / "wall_seconds", mode="r")[:]
    ).ravel()
    assert done.tolist() == [1]
    assert (peak_rss > 0).all()
    assert (wall > 0).all()


def test_deferred_pipeline_with_local_worker_never_loads_graph_in_driver(
    tmp_path, blocky_affs, monkeypatch
):
    """(e, part 1) With defer_finalize=True + LocalWorker, driver never finalizes or opens arrays."""
    db = CSR(
        path=tmp_path / "deferred.csr",
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=2,
        cell_size=4.0,
        defer_finalize=True,
    )
    frags = tmp_path / "z.zarr" / "frags"

    extract = ExtractFrags(
        db=db,
        affs_data=Affs(store=blocky_affs),
        frags_data=Labels(store=frags),
        block_size=Coordinate(10, 10),
        context=Coordinate(2, 2),
        bias=[-0.5, -0.5],
        worker_config=LocalWorker(),
    )
    agglom = AffAgglom(
        db=db,
        frags_data=Labels(store=frags),
        affs_data=Affs(store=blocky_affs),
        block_size=Coordinate(10, 10),
        context=Coordinate(2, 2),
        scores={"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
        worker_config=LocalWorker(),
    )
    finalize = FinalizeGraph(db=db, worker_config=LocalWorker())

    def forbid_in_driver(self, *args, **kwargs):
        raise AssertionError("driver must not finalize or load CSR arrays")

    monkeypatch.setattr(CSRGraphDataBase, "finalize", forbid_in_driver)
    monkeypatch.setattr(CSRGraphDataBase, "_open_arrays", forbid_in_driver)

    pipeline = extract + agglom
    states = pipeline.run_blockwise(multiprocessing=True)
    for t in (extract, agglom):
        assert states[t.task_name].failed_count == 0
        assert states[t.task_name].completed_count > 0

    fin_states = finalize.run_blockwise(multiprocessing=True)
    assert fin_states[finalize.task_name].failed_count == 0
    assert fin_states[finalize.task_name].completed_count == 1

    # Monkeypatch is only in the driver; the LocalWorker subprocess finalized on disk.
    monkeypatch.undo()
    assert db.pending_paths == []
    assert db.open("r").read_graph().number_of_edges() > 0


def _measure_driver_vmhwm_kb(tmp_path: Path, num_nodes: int) -> int:
    """Write synthetic segments on disk, then run FinalizeGraph(LocalWorker) in a clean
    driver subprocess and return its VmHWM in KiB."""
    db_path = tmp_path / f"graph_{num_nodes}.csr"
    db_cfg = CSR(
        path=db_path,
        node_attrs={"size": "int"},
        edge_attrs={"aff": "float"},
        ndim=3,
        cell_size=100.0,
        defer_finalize=True,
    )
    provider = db_cfg.open("w")
    rng = np.random.default_rng(num_nodes)
    ids = np.arange(1, num_nodes + 1, dtype=np.uint64)
    pos = rng.uniform(0, 1000, size=(num_nodes, 3))
    sizes = rng.integers(1, 100, size=num_nodes)
    u = np.arange(1, num_nodes, dtype=np.uint64)
    v = u + 1
    aff = rng.random(len(u)).astype(np.float64)
    with provider.bulk_write_mode(worker=True, node_writes=True, edge_writes=True):
        provider.write_node_arrays(ids, position=pos, size=sizes)
        provider.write_edge_arrays(u, v, aff=aff)
    provider.close()

    script = (
        "import os\n"
        "from pathlib import Path\n"
        "from volara.blockwise import FinalizeGraph\n"
        "from volara.dbs import CSR\n"
        "from volara.logging import set_log_basedir\n"
        "from volara.workers import LocalWorker\n"
        f"set_log_basedir(Path({str(tmp_path / f'logs_{num_nodes}')!r}))\n"
        f"db = CSR(path=Path({str(db_path)!r}), node_attrs={{'size': 'int'}}, edge_attrs={{'aff': 'float'}}, ndim=3, cell_size=100.0, defer_finalize=True)\n"
        "task = FinalizeGraph(db=db, worker_config=LocalWorker())\n"
        "state = task.run_blockwise(multiprocessing=True)[task.task_name]\n"
        "assert state.failed_count == 0 and state.completed_count == 1\n"
        "status = Path('/proc/self/status').read_text()\n"
        "hwm = int(next(l for l in status.splitlines() if l.startswith('VmHWM:')).split()[1])\n"
        "print(f'VMHWM_KB={hwm}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    line = next(row for row in proc.stdout.splitlines() if row.startswith("VMHWM_KB="))
    return int(line.split("=", 1)[1])


@pytest.mark.skipif(
    not Path("/proc/self/status").exists(),
    reason="/proc/self/status required to read VmHWM",
)
def test_finalize_graph_local_worker_driver_vmhwm_is_bounded(tmp_path):
    """(e, part 2) Driver VmHWM stays bounded and flat when graph grows 500x."""
    hwm_small_kb = _measure_driver_vmhwm_kb(tmp_path, 200)
    hwm_large_kb = _measure_driver_vmhwm_kb(tmp_path, 100_000)
    # 100k nodes + 100k edges would add ~15-25 MB if loaded in-driver; driver stays flat.
    assert hwm_large_kb - hwm_small_kb < 10_000


def test_finalize_graph_missing_or_uninitialized_db_raises_runtime_error(tmp_path):
    """process_block_func raises RuntimeError when the CSR database is missing."""
    task = FinalizeGraph(db=CSR(path=tmp_path / "missing.csr"))
    with pytest.raises(RuntimeError, match="does not exist or is uninitialized"):
        with task.process_block_func():
            pass


def test_finalize_graph_round_trips_through_blockwise_task_registry(tmp_path):
    """FinalizeGraph is registered under volara.blockwise_tasks and deserializes."""
    task = FinalizeGraph(
        db=CSR(path=tmp_path / "graph.csr", defer_finalize=True),
        memory_budget=128 * 1024 * 1024,
        block_timeout=120.0,
    )
    assert task.task_name == "graph-finalize_graph"
    assert task.write_roi == Roi((0,), (1,))
    assert task.write_size == Coordinate(1)
    assert task.context_size == Coordinate(0)
    assert task.artifacts == []
    assert task.output_datasets == []
    assert FinalizeGraph(db=task.db).block_timeout == 24 * 60 * 60

    adapter = get_blockwise_tasks_type()
    loaded = adapter.validate_json(task.model_dump_json())
    assert isinstance(loaded, FinalizeGraph)
    assert loaded.memory_budget == 128 * 1024 * 1024
    assert loaded.block_timeout == 120.0
    assert loaded.db.defer_finalize is True
