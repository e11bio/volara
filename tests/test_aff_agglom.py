"""Tests for AffAgglom.

`AffAgglom.agglomerate` speedups - relabels fragments to a dense 1..k range with
a single `np.unique(return_inverse=True)` rather than one full-array scan per
fragment, and accumulates per-pair affinity statistics over only the boundary
voxels using an integer cantor pairing and `np.bincount` rather than full-volume
pairings handed to `scipy.ndimage.mean` / `sum_labels`. `reference_edges` below
is a brute force test that walks every neighbour voxel pair and accumulates into
a plain dict, using neither the relabel nor the cantor pairing, so agreement
with it is should provide evidence that the optimization gives the same output.
"""

import sqlite3
import tracemalloc

import networkx as nx
import numpy as np
import pytest
from funlib.geometry import Coordinate
from funlib.persistence.arrays import prepare_ds

from volara.blockwise import AffAgglom
from volara.datasets import Affs, Labels

NEIGHBORHOOD_2D = [[1, 0], [0, 1]]


def write_affs(path, data, neighborhood=NEIGHBORHOOD_2D):
    arr = prepare_ds(
        path,
        shape=data.shape,
        voxel_size=Coordinate(1, 1),
        dtype=data.dtype,
        mode="w",
    )
    arr[:] = data
    arr._source_data.attrs["neighborhood"] = neighborhood
    return path


def make_task(db, frags_path, affs_path, scores, reduction="mean") -> AffAgglom:
    return AffAgglom(
        reduction=reduction,
        db=db,
        frags_data=Labels(store=frags_path),
        affs_data=Affs(store=affs_path),
        block_size=Coordinate(10, 10),
        context=Coordinate(0, 0),
        scores=scores,
    )


def agglomerate(task, affs, frags) -> dict:
    """Run `agglomerate` on a fresh graph and return {(u, v): attrs}, with the
    endpoints sorted so comparisons don't depend on edge orientation."""
    rag = nx.Graph()
    task.agglomerate(affs, frags, rag)
    return {(min(u, v), max(u, v)): data for u, v, data in rag.edges(data=True)}


def slices(offset):
    base = tuple(slice(-m if m < 0 else None, -m if m > 0 else None) for m in offset)
    shifted = tuple(slice(m if m > 0 else None, m if m < 0 else None) for m in offset)
    return base, shifted


REDUCE = {"mean": np.mean, "min": np.min, "median": np.median, "max": np.max}


def reference_edges(neighborhood, scores, affs, frags, reduction="mean") -> dict:
    """Brute-force per-pair affinity statistics.

    Walks every voxel pair in the neighborhood one at a time and collects the
    affinities into a dict keyed by the original fragment ids. A score's weight
    is the `reduction` of the affinities over all boundary voxels of all its
    offsets, pooled.
    """
    totals = {name: {} for name in scores}
    for score_name, offsets in scores.items():
        for offset in offsets:
            channel = list(neighborhood).index(offset)
            base_slice, offset_slice = slices(offset)
            base_frags = frags[base_slice]
            offset_frags = frags[offset_slice]
            base_affs = affs[channel][base_slice]
            for idx in np.ndindex(base_frags.shape):
                u, v = int(offset_frags[idx]), int(base_frags[idx])
                if u == v or u == 0 or v == 0:
                    continue
                pair = (min(u, v), max(u, v))
                totals[score_name].setdefault(pair, []).append(float(base_affs[idx]))
    return {
        name: {pair: float(REDUCE[reduction](vals)) for pair, vals in pairs.items()}
        for name, pairs in totals.items()
    }


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_aff_agglom_drop_edges(frags_2d, sqlite_db_2d, block_2d, tmp_path):
    """drop_artifacts() removes edges but preserves nodes."""
    frags_path, _ = frags_2d

    # Create 1-channel affs (needed for the task config, not for the drop test)
    affs_path = write_affs(
        tmp_path / "test.zarr" / "affs",
        np.zeros((1, 10, 10), dtype=np.float32),
        neighborhood=[[1, 0]],
    )

    # Seed the DB with nodes and an edge
    db = sqlite_db_2d.open("r+")
    g = db.read_graph()
    g.add_node(1, position=(1, 5), size=1, raw_intensity=(1,))
    g.add_node(2, position=(2, 5), size=1, raw_intensity=(2,))
    g.add_edge(1, 2, y_aff=0.5)
    db.write_graph(g)

    # Verify edges exist before drop
    g = sqlite_db_2d.open("r").read_graph()
    assert g.number_of_nodes() == 2
    assert g.number_of_edges() == 1

    task = make_task(sqlite_db_2d, frags_path, affs_path, {"y_aff": [Coordinate(1, 0)]})
    edge_attrs = list(sqlite_db_2d.graph_attrs[1])
    assert "y_aff" in edge_attrs and "distance" in edge_attrs
    # the edges of a graph whose nodes another task wrote, and every edge
    # attribute as a part of its own: none is part of the edges
    assert task.artifacts == [
        sqlite_db_2d.edges(),
        *(sqlite_db_2d.edge_attr(name) for name in edge_attrs),
    ]
    # attributes another task owns are left to it
    others = [name for name in edge_attrs if name != "y_aff"]
    assert task.model_copy(update={"other_edge_attrs": others}).artifacts == [
        sqlite_db_2d.edges(),
        sqlite_db_2d.edge_attr("y_aff"),
    ]

    # told that another task created the edges, it owns its scores alone:
    # dropping it leaves the edge, the nodes and their attributes
    scores_only = task.model_copy(update={"existing_edges": True})
    assert scores_only.artifacts == [sqlite_db_2d.edge_attr("y_aff")]
    scores_only.drop_artifacts()
    g = sqlite_db_2d.open("r").read_graph()
    assert g.number_of_nodes() == 2 and g.nodes[1]["size"] == 1
    assert list(g.edges(data="y_aff")) == [(1, 2, None)]

    task.drop_artifacts()

    # Edges should be gone, nodes should remain
    g = sqlite_db_2d.open("r").read_graph()
    assert g.number_of_nodes() == 2 and g.nodes[2]["raw_intensity"] == (2,)
    assert g.number_of_edges() == 0


def test_aff_agglom_basic(frags_2d, sqlite_db_2d, block_2d, tmp_path):
    """10 horizontal stripe fragments, alternating affinities -> 9 edges with correct scores."""
    frags_path, _ = frags_2d

    # Seed DB with 10 fragment nodes matching the stripe labels (1..10)
    db = sqlite_db_2d.open("r+")
    g = db.read_graph()
    for i in range(1, 11):
        g.add_node(i, position=(i, 5), size=1, raw_intensity=(i,))
    db.write_graph(g)

    # Create 1-channel affs with offset [1,0]: 1 in every other row, 0 elsewhere
    affs_data = np.zeros((1, 10, 10), dtype=np.uint32)
    affs_data[0, ::2, :] = 1
    affs_path = write_affs(
        tmp_path / "test.zarr" / "affs", affs_data, neighborhood=[[1, 0]]
    )

    task = make_task(sqlite_db_2d, frags_path, affs_path, {"y_aff": [Coordinate(1, 0)]})

    with task.process_block_func() as process_block:
        process_block(block_2d)

    g = sqlite_db_2d.open("r").read_graph(block_2d.write_roi)
    assert g.number_of_nodes() == 10
    assert g.number_of_edges() == 9
    for u, _v, data in g.edges(data=True):
        if u % 2 == 0:
            assert data["y_aff"] == 0.0
        else:
            assert data["y_aff"] == 1.0


# ---------------------------------------------------------------------------
# bulk_write
#
# bulk_write=True changes three things about the block, not just the INSERT:
#   - it skips the `rag_provider[read_roi]` read and starts from a bare
#     `nx.Graph()`, so the graph has no node attributes at all;
#   - because of that, edges cannot be filtered on node position the way
#     `write_graph` does, so it substitutes its own filter: emit edge (u, v) if
#     min(u, v) has voxels in block.write_roi;
#   - writes go through `bulk_write_edges` inside a `bulk_write_mode` context.
#
# The tests run extract-frags first, both because aff-agglom needs the nodes it
# writes and because on SQLite its bulk context is what switches the file to WAL.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "block_size, context",
    [
        (Coordinate(20, 20), Coordinate(0, 0)),
        (Coordinate(10, 10), Coordinate(2, 2)),
        (Coordinate(5, 20), Coordinate(2, 0)),
    ],
    ids=["single_block", "four_blocks_with_context", "row_blocks"],
)
def test_aff_agglom_bulk_matches_nonbulk(bulk, block_size, context):
    """Same edges and the same weights either way.

    `ExtractFrags` relabels each block independently and bumps ids by block id, so
    every fragment lives in exactly one write_roi: the `min(u, v) in home_ids`
    filter is an exact partition and each edge is emitted by exactly one block.
    Weights must therefore match exactly, not just the edge set.
    """
    plain_db, _ = bulk.pipeline("plain", False, block_size, context)
    bulk_db, _ = bulk.pipeline("bulk", True, block_size, context)

    plain_edges, bulk_edges = bulk.edges(plain_db), bulk.edges(bulk_db)

    assert len(plain_edges) > 0, "no edges written - comparison would be empty"
    assert set(bulk_edges) == set(plain_edges)
    for pair, data in plain_edges.items():
        assert bulk_edges[pair]["aff"] == pytest.approx(data["aff"]), pair


@pytest.mark.parametrize(
    "extract_block, agglom_block",
    [(Coordinate(10, 10), Coordinate(5, 5)), (Coordinate(5, 5), Coordinate(10, 10))],
    ids=["agglom_blocks_smaller", "agglom_blocks_larger"],
)
def test_aff_agglom_bulk_matches_nonbulk_with_mismatched_block_sizes(
    bulk, extract_block, agglom_block
):
    """AffAgglom tiled differently from ExtractFrags.

    This is the one configuration where a fragment really can have voxels in
    several agglom blocks, so the same edge is emitted more than once and
    INSERT OR IGNORE picks whichever block committed first. The result still has
    to match the non-bulk run.
    """
    results = {}
    for tag, use_bulk in (("plain", False), ("bulk", True)):
        db = bulk.db(tag)
        bulk.extract_frags(db, tag, use_bulk, extract_block, Coordinate(2, 2))
        bulk.aff_agglom(db, tag, use_bulk, agglom_block, Coordinate(2, 2))
        results[tag] = bulk.edges(db)

    assert len(results["plain"]) > 0
    assert set(results["bulk"]) == set(results["plain"])
    for pair, data in results["plain"].items():
        assert results["bulk"][pair]["aff"] == pytest.approx(data["aff"]), pair


def test_aff_agglom_bulk_finds_every_adjacency(bulk):
    """The bulk filter keys on fragment id rather than node position. Check that
    nothing is dropped: every adjacent pair of fragments in the volume gets an
    edge."""
    db, frags = bulk.pipeline("adjacency", True, Coordinate(10, 10), Coordinate(2, 2))

    expected = set()
    for axis in (0, 1):
        base = np.take(frags, range(frags.shape[axis] - 1), axis=axis)
        shifted = np.take(frags, range(1, frags.shape[axis]), axis=axis)
        mask = (base != shifted) & (base > 0) & (shifted > 0)
        for u, v in zip(base[mask], shifted[mask], strict=False):
            expected.add((min(int(u), int(v)), max(int(u), int(v))))

    assert set(bulk.edges(db)) == expected


def test_aff_agglom_bulk_preserves_node_rows(bulk):
    """AffAgglom writes edges only - it enters `bulk_write_mode` with
    node_writes=False, so the node rows ExtractFrags wrote must survive intact."""
    db = bulk.db("nodes")
    bulk.extract_frags(db, "nodes", True, Coordinate(10, 10), Coordinate(2, 2))
    before = bulk.nodes(db)

    bulk.aff_agglom(db, "nodes", True, Coordinate(10, 10), Coordinate(2, 2))

    assert bulk.nodes(db) == before


@pytest.mark.xfail(
    strict=True,
    raises=sqlite3.OperationalError,
    reason=(
        "bulk_write on SQLite needs the file already in WAL mode. Running "
        "aff-agglom with bulk_write=True as the first bulk task against a DB that "
        "already holds rows fails: bulk_write_mode's rollback -> WAL "
        "switch cannot take its exclusive lock while another connection is open, "
        "and SQLite.open() never closes one. The normal pipeline is fine because a "
        "bulk extract-frags switches the file first, while it is still empty."
    ),
)
def test_aff_agglom_bulk_alone_on_a_non_wal_db(bulk):
    """Re-running only aff-agglom in bulk mode over a DB from a non-bulk run.

    Expected to fail today. Written strict so it turns into a failure the day it
    is fixed, rather than being rediscovered.
    """
    db = bulk.db("nonwal")
    bulk.extract_frags(db, "nonwal", False, Coordinate(10, 10), Coordinate(2, 2))
    assert (
        sqlite3.connect(db.path).execute("PRAGMA journal_mode").fetchone()[0]
        == "delete"
    )

    bulk.aff_agglom(db, "nonwal", True, Coordinate(10, 10), Coordinate(2, 2))


# ---------------------------------------------------------------------------
# edge weights
# ---------------------------------------------------------------------------


def test_agglomerate_weight_is_mean_over_all_boundary_voxels(
    frags_2d, sqlite_db_2d, tmp_path
):
    """When one score groups several offsets, its weight is the mean affinity over
    the boundary voxels of all of them pooled, not a mean of per-offset means.

    Fragment 1 fills the top-left 5x5 corner of a block that is otherwise
    fragment 2, so each offset contributes 5 boundary voxels: 5 at 0.2 along
    (1, 0) and 5 at 0.6 along (0, 1). The pooled mean is 4.0 / 10 = 0.4, whereas
    averaging the two per-offset means would also give 0.4 only because the counts
    happen to match, so the asymmetric case is covered by the reference tests
    below.
    """
    frags_path, _ = frags_2d

    affs = np.zeros((2, 10, 10), dtype=np.float32)
    affs[0, 4, 0:5] = 0.2  # (1, 0) boundary voxels
    affs[1, 0:5, 4] = 0.6  # (0, 1) boundary voxels
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.full((10, 10), 2, dtype=np.uint64)
    frags[:5, :5] = 1

    task = make_task(
        sqlite_db_2d,
        frags_path,
        affs_path,
        {"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
    )

    edges = agglomerate(task, affs, frags)

    assert set(edges) == {(1, 2)}
    assert edges[(1, 2)]["aff"] == pytest.approx(0.4)


def test_agglomerate_median_pools_offsets(frags_2d, sqlite_db_2d, tmp_path):
    """The median runs over the boundary voxels of all a score's offsets pooled;
    with an even count it is the mean of the two middle values.

    Fragment 1 is the top-left 2x2 corner of fragment 2: the two (1, 0) boundary
    voxels hold 0.1 and 0.4, the two (0, 1) ones 0.6 and 0.7. Pooled, the median
    is (0.4 + 0.6) / 2 = 0.5, where a median of the per-offset medians would be
    (0.25 + 0.65) / 2 = 0.45.
    """
    frags_path, _ = frags_2d

    affs = np.zeros((2, 10, 10), dtype=np.float32)
    affs[0, 1, 0:2] = [0.1, 0.4]  # (1, 0) boundary voxels
    affs[1, 0:2, 1] = [0.6, 0.7]  # (0, 1) boundary voxels
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.full((10, 10), 2, dtype=np.uint64)
    frags[:2, :2] = 1

    task = make_task(
        sqlite_db_2d,
        frags_path,
        affs_path,
        {"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
        "median",
    )

    edges = agglomerate(task, affs, frags)

    assert set(edges) == {(1, 2)}
    assert edges[(1, 2)]["aff"] == pytest.approx(0.5)


@pytest.mark.parametrize("reduction", list(REDUCE))
def test_agglomerate_nan_affinity_propagates(
    frags_2d, sqlite_db_2d, tmp_path, reduction
):
    """A NaN boundary affinity makes the pair's score NaN under every reduction,
    as numpy's own reductions take it, and leaves the other pairs alone.

    Pair (1, 2) holds 0.2, NaN and 0.4 across (0, 1) and two zeros across
    (1, 0); sorted with NaN last, its middle value would be 0.2. Pair (2, 3)
    holds only 0.5.
    """
    frags_path, _ = frags_2d

    affs = np.zeros((2, 10, 10), dtype=np.float32)
    affs[1, 0:3, 1] = [0.2, np.nan, 0.4]  # (0, 1) boundary of (1, 2)
    affs[0, 4, :] = 0.5  # (1, 0) boundary of (2, 3)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.full((10, 10), 2, dtype=np.uint64)
    frags[:3, :2] = 1
    frags[5:, :] = 3

    task = make_task(
        sqlite_db_2d,
        frags_path,
        affs_path,
        {"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
        reduction,
    )

    edges = agglomerate(task, affs, frags)

    assert set(edges) == {(1, 2), (2, 3)}
    assert np.isnan(edges[(1, 2)]["aff"])
    assert edges[(2, 3)]["aff"] == pytest.approx(0.5)


@pytest.mark.parametrize("reduction", ["mean", "min", "max"])
def test_agglomerate_memory_does_not_grow_with_offsets(
    frags_2d, sqlite_db_2d, tmp_path, reduction
):
    """The mean, min and max hold one offset's boundary voxels at a time, so a
    score over eight offsets peaks at about the memory of a score over one.
    Pooling every offset's boundary before reducing (as only the median must)
    would peak several times higher.

    On a checkerboard every offset with an odd coordinate sum crosses a boundary
    at every voxel, so the boundary arrays dominate the peak."""
    frags_path, _ = frags_2d

    offsets = [[1, 0], [0, 1], [1, 2], [2, 1], [3, 0], [0, 3], [1, 4], [4, 1]]
    affs = np.random.default_rng(5).random((len(offsets), 512, 512))
    affs = affs.astype(np.float32)
    # Only the neighborhood is read from the stored affs; the arrays are passed in.
    affs_path = write_affs(
        tmp_path / "test.zarr" / "affs", affs[:, :10, :10], neighborhood=offsets
    )
    frags = (np.indices((512, 512)).sum(axis=0) % 2 + 1).astype(np.uint64)

    def peak_bytes(score_offsets) -> int:
        task = make_task(
            sqlite_db_2d,
            frags_path,
            affs_path,
            {"aff": [Coordinate(offset) for offset in score_offsets]},
            reduction,
        )
        tracemalloc.start()
        try:
            edges = agglomerate(task, affs, frags)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert set(edges) == {(1, 2)}
        return peak

    assert peak_bytes(offsets) < 1.5 * peak_bytes(offsets[:1])


def test_agglomerate_median_of_integer_affs_does_not_overflow(
    frags_2d, sqlite_db_2d, tmp_path
):
    """The two middle values are halved before they are added, so a median of
    uint16 affinities at the top of their range does not wrap around."""
    frags_path, _ = frags_2d

    affs = np.zeros((2, 10, 10), dtype=np.uint16)
    affs[1, 0:2, 1] = 65535  # (0, 1) boundary voxels
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.full((10, 10), 2, dtype=np.uint64)
    frags[:2, :2] = 1

    task = make_task(
        sqlite_db_2d, frags_path, affs_path, {"aff": [Coordinate(0, 1)]}, "median"
    )

    assert agglomerate(task, affs, frags)[(1, 2)]["aff"] == 65535


def test_agglomerate_separate_scores_stay_separate(frags_2d, sqlite_db_2d, tmp_path):
    """Each score name aggregates only its own offsets."""
    frags_path, _ = frags_2d

    affs = np.zeros((2, 10, 10), dtype=np.float32)
    affs[0, 4, 0:5] = 0.2
    affs[1, 0:5, 4] = 0.6
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.full((10, 10), 2, dtype=np.uint64)
    frags[:5, :5] = 1

    task = make_task(
        sqlite_db_2d,
        frags_path,
        affs_path,
        {"z_aff": [Coordinate(1, 0)], "y_aff": [Coordinate(0, 1)]},
    )

    edges = agglomerate(task, affs, frags)

    assert edges[(1, 2)]["z_aff"] == pytest.approx(0.2)
    assert edges[(1, 2)]["y_aff"] == pytest.approx(0.6)


def test_agglomerate_ignores_background(frags_2d, sqlite_db_2d, tmp_path):
    """Two fragments separated by a row of background share no edge, even though
    both touch the background."""
    frags_path, _ = frags_2d

    affs = np.ones((2, 10, 10), dtype=np.float32)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.zeros((10, 10), dtype=np.uint64)
    frags[0:4] = 1
    frags[5:10] = 2  # row 4 is background

    task = make_task(
        sqlite_db_2d,
        frags_path,
        affs_path,
        {"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
    )

    assert agglomerate(task, affs, frags) == {}


def test_agglomerate_empty_block(frags_2d, sqlite_db_2d, tmp_path):
    """An all-background block adds no edges and does not raise."""
    frags_path, _ = frags_2d

    affs = np.ones((2, 10, 10), dtype=np.float32)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    task = make_task(sqlite_db_2d, frags_path, affs_path, {"aff": [Coordinate(1, 0)]})

    assert agglomerate(task, affs, np.zeros((10, 10), dtype=np.uint64)) == {}


# ---------------------------------------------------------------------------
# dense relabel: edges must come back keyed by the original fragment ids
# ---------------------------------------------------------------------------


def test_agglomerate_reports_original_ids_without_background(
    frags_2d, sqlite_db_2d, tmp_path
):
    """A block with no background at all.

    `np.unique(return_inverse=True)` maps the lowest value to 0, so on a block
    where nothing is background the relabel has to shift by one or the lowest
    fragment is silently swallowed as background and loses all its edges.
    """
    frags_path, _ = frags_2d

    affs = np.full((2, 10, 10), 0.5, dtype=np.float32)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = np.full((10, 10), 7, dtype=np.uint64)
    frags[:5] = 5  # ids 5 and 7, no zeros anywhere

    task = make_task(sqlite_db_2d, frags_path, affs_path, {"aff": [Coordinate(1, 0)]})

    edges = agglomerate(task, affs, frags)

    assert set(edges) == {(5, 7)}
    assert edges[(5, 7)]["aff"] == pytest.approx(0.5)


def test_agglomerate_reports_original_ids_for_large_labels(
    frags_2d, sqlite_db_2d, tmp_path
):
    """Real fragment ids are block-bumped into the billions. The relabel exists so
    the cantor pairing stays small; the edges still have to come back keyed by the
    original ids."""
    frags_path, _ = frags_2d

    affs = np.full((2, 10, 10), 0.25, dtype=np.float32)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    big = np.uint64(4_000_000_000)
    frags = np.zeros((10, 10), dtype=np.uint64)
    frags[0:5] = big
    frags[5:10] = big + np.uint64(1)

    task = make_task(sqlite_db_2d, frags_path, affs_path, {"aff": [Coordinate(1, 0)]})

    edges = agglomerate(task, affs, frags)

    assert set(edges) == {(int(big), int(big) + 1)}


# ---------------------------------------------------------------------------
# equivalence against the brute-force reference
# ---------------------------------------------------------------------------


def make_frags(layout) -> np.ndarray:
    frags = np.zeros((10, 10), dtype=np.uint64)
    if layout == "quadrants":
        frags[:5, :5], frags[:5, 5:] = 1, 2
        frags[5:, :5], frags[5:, 5:] = 3, 4
    elif layout == "stripes":
        frags[:] = np.arange(1, 11, dtype=np.uint64)[:, None]
    elif layout == "no_background":
        frags[:] = np.arange(11, 21, dtype=np.uint64)[None, :]
    elif layout == "with_background_holes":
        frags[:] = 1
        frags[5:, :] = 2
        frags[3:6, 3:6] = 0
    elif layout == "random":
        frags[:] = np.random.default_rng(2).integers(0, 5, size=(10, 10))
    elif layout == "random_dense":
        # No zeros, and many distinct pairs - the worst case for the relabel.
        frags[:] = np.random.default_rng(3).integers(1, 8, size=(10, 10))
    elif layout == "single":
        frags[2:8, 2:8] = 42
    elif layout == "large_ids":
        frags[:5] = 4_000_000_000
        frags[5:] = 4_000_000_017
    else:
        raise ValueError(layout)
    return frags


@pytest.mark.parametrize(
    "layout",
    [
        "quadrants",
        "stripes",
        "no_background",
        "with_background_holes",
        "random",
        "random_dense",
        "single",
        "large_ids",
    ],
)
@pytest.mark.parametrize(
    "scores",
    [
        {"aff": [Coordinate(1, 0)]},
        {"aff": [Coordinate(1, 0), Coordinate(0, 1)]},
        {"z_aff": [Coordinate(1, 0)], "y_aff": [Coordinate(0, 1)]},
    ],
    ids=["one_offset", "pooled_offsets", "split_scores"],
)
@pytest.mark.parametrize("reduction", list(REDUCE))
def test_agglomerate_matches_bruteforce(
    frags_2d, sqlite_db_2d, tmp_path, layout, scores, reduction
):
    """The cantor-paired, boundary-only accumulation agrees with a per-voxel dict
    walk, across fragment layouts, score groupings and reductions."""
    frags_path, _ = frags_2d

    # Random affinities so the per-pair means are all distinct -constant affs
    # would let a mis-assigned pair pass unnoticed.
    affs = np.random.default_rng(4).random((2, 10, 10)).astype(np.float32)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = make_frags(layout)
    task = make_task(sqlite_db_2d, frags_path, affs_path, scores, reduction)

    edges = agglomerate(task, affs, frags)
    expected = reference_edges(
        task.affs_data.neighborhood, scores, affs, frags, reduction
    )

    # An edge exists iff some score found boundary voxels for it
    assert set(edges) == {pair for pairs in expected.values() for pair in pairs}

    for pair, data in edges.items():
        # ...and carries exactly the scores that did, with their weights. A score
        # whose offsets never straddle this pair is absent, not zero.
        assert set(data) == {
            score_name for score_name, pairs in expected.items() if pair in pairs
        }, pair
        for score_name, value in data.items():
            assert value == pytest.approx(expected[score_name][pair]), (
                f"{score_name} on {pair}"
            )


def test_agglomerate_does_not_mutate_fragments(frags_2d, sqlite_db_2d, tmp_path):
    """The relabel rebinds rather than writing into the caller's block, which
    `agglomerate_in_block` hands straight from `to_ndarray`."""
    frags_path, _ = frags_2d

    affs = np.full((2, 10, 10), 0.5, dtype=np.float32)
    affs_path = write_affs(tmp_path / "test.zarr" / "affs", affs)

    frags = make_frags("large_ids")
    original = frags.copy()

    task = make_task(sqlite_db_2d, frags_path, affs_path, {"aff": [Coordinate(1, 0)]})
    agglomerate(task, affs, frags)

    np.testing.assert_array_equal(frags, original)
