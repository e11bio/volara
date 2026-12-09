import daisy
import numpy as np
import pytest
from funlib.geometry import Roi

from volara.blockwise import GraphMWS
from volara.lut import LUT


def test_graph_mws_drop(sqlite_db_2d, tmp_path):
    """drop_artifacts() removes the saved LUT file."""
    lut = LUT(path=tmp_path / "lut.npz")
    lut.save(np.array([[1], [2]]))
    assert lut.file.exists()

    config = GraphMWS(
        roi=Roi((0, 0), (10, 10)),
        db=sqlite_db_2d,
        lut=lut,
        weights={"y_aff": (1, 0)},
    )
    assert config.artifacts == [lut]
    config.drop_artifacts()
    assert not lut.file.exists()

    # with an out_db, the segments' nodes are written too: dropping removes it
    out_db = sqlite_db_2d.model_copy(update={"path": tmp_path / "segments.sqlite"})
    out_db.init()
    config = config.model_copy(update={"out_db": out_db})
    assert config.artifacts == [lut, *out_db.node_parts()]
    assert out_db.edges() not in config.artifacts  # it writes no edges
    config.drop_artifacts()
    assert not out_db.local.exists()


@pytest.mark.parametrize("y_bias", [0.5, -0.5])
def test_graph_mws_merge_split(sqlite_db_2d, block_2d, tmp_path, y_bias):
    """Positive bias merges 2 nodes into 1 segment; negative bias keeps them separate."""
    # Seed DB with 2 nodes connected by an edge with y_aff=0
    db = sqlite_db_2d.open("r+")
    graph = db.read_graph()
    graph.add_node(1, position=(4, 2), size=600, raw_intensity=(0.1,))
    graph.add_node(2, position=(4, 7), size=400, raw_intensity=(0.1,))
    graph.add_edge(1, 2, y_aff=0)
    db.write_graph(graph)

    config = GraphMWS(
        roi=block_2d.read_roi,
        db=sqlite_db_2d,
        lut=LUT(path=tmp_path / "fragment_segment_lut.npz"),
        weights={"y_aff": (1, y_bias)},
    )

    with config.process_block_func() as process_block:
        process_block(block_2d)

    lut = config.lut.load()
    assert lut is not None
    fragments, segments = lut
    assert len(np.unique(fragments)) == 2
    # score = 1*0 + bias. Positive bias -> positive edge -> merge (1 seg).
    # Negative bias -> negative edge -> split (2 segs).
    assert len(np.unique(segments)) == 1 + (y_bias < 0)


# ---------------------------------------------------------------------------
# A database that reads as arrays (CSR) is clustered as arrays. It has to
# give the partition the networkx path gives on the same graph in SQLite.
# ---------------------------------------------------------------------------

MWS_ROI = Roi((0, 0, 0), (100, 100, 100))


def random_graph(seed=0, n=300, m=1500):
    """Nodes 1..n at random positions; m edges with two scores, each present
    on about two thirds of the edges. Every score is distinct in magnitude,
    so the order of the edges is the same whatever order they are read in."""
    import networkx as nx

    rng = np.random.default_rng(seed)
    graph = nx.Graph()
    for node in range(1, n + 1):
        position = tuple(float(p) for p in rng.uniform(0, 100, size=3))
        graph.add_node(node, position=position, size=int(rng.integers(1, 50)))
    magnitudes = iter(rng.permutation(np.linspace(0.01, 1.0, 2 * m)))
    while graph.number_of_edges() < m:
        u, v = (int(x) for x in rng.integers(1, n + 1, size=2))
        if u == v or graph.has_edge(u, v):
            continue
        attrs = {}
        for name in ("adj", "lr"):
            if rng.random() < 0.67:
                attrs[name] = float(next(magnitudes) * rng.choice([-1, 1]))
        graph.add_edge(u, v, **attrs)
    return graph


def both_dbs(tmp_path, graph):
    from volara.dbs import CSR, SQLite

    attrs = {"adj": "float", "lr": "float"}
    sqlite = SQLite(path=tmp_path / "rag.sqlite", edge_attrs=attrs)
    sqlite.init()
    sqlite.open("r+").write_graph(graph)
    csr = CSR(path=tmp_path / "rag.csr", edge_attrs=attrs, cell_size=20.0)
    csr.open("w").write_graph(graph)
    return sqlite, csr


def partition(task) -> set[frozenset[int]]:
    with task.process_block_func() as process_block:
        process_block(daisy.Block(task.roi, task.roi, task.roi))
    lut = task.lut.load()
    assert lut is not None
    groups: dict[int, set[int]] = {}
    for fragment, segment in zip(*lut.tolist(), strict=True):
        groups.setdefault(segment, set()).add(fragment)
    return {frozenset(group) for group in groups.values()}


@pytest.mark.parametrize("edge_per_attr", [True, False])
@pytest.mark.parametrize("bounded_read", [True, False])
def test_graph_mws_arrays_match_networkx(tmp_path, edge_per_attr, bounded_read):
    graph = random_graph()
    sqlite, csr = both_dbs(tmp_path, graph)
    partitions = [
        partition(
            GraphMWS(
                roi=MWS_ROI,
                db=db,
                lut=LUT(path=tmp_path / f"{db.db_type}.npz"),
                weights={"adj": (1.0, -0.3), "lr": (2.0, -0.9)},
                edge_per_attr=edge_per_attr,
                bounded_read=bounded_read,
            )
        )
        for db in (sqlite, csr)
    ]
    assert partitions[0] == partitions[1]
    # a real clustering: neither one segment nor every fragment alone
    assert 1 < len(partitions[1]) < graph.number_of_nodes()
    # the array path ran on CSR and not on SQLite: it saves no list of edges
    with np.load(tmp_path / "csr.npz") as saved:
        assert "edges" not in saved
    with np.load(tmp_path / "sqlite.npz") as saved:
        assert "edges" in saved


HALF_ROI = Roi((0, 0, 0), (50, 100, 100))


@pytest.mark.parametrize("starting", [False, True])
def test_graph_mws_arrays_match_networkx_when_edges_cross_the_roi(tmp_path, starting):
    """Half of the nodes are outside ``roi``. Both paths cluster the nodes
    inside and every edge whose smaller-id end is one of them."""
    graph = random_graph(seed=3)
    sqlite, csr = both_dbs(tmp_path, graph)
    starting_lut = None
    if starting:
        nodes = np.arange(1, graph.number_of_nodes() + 1)
        starting_lut = LUT(path=tmp_path / "starting.npz")
        starting_lut.save(np.array([nodes, (nodes - 1) // 3 + 1]))
    partitions = [
        partition(
            GraphMWS(
                roi=HALF_ROI,
                db=db,
                lut=LUT(path=tmp_path / f"{db.db_type}.npz"),
                starting_lut=starting_lut,
                weights={"adj": (1.0, -0.3), "lr": (2.0, -0.9)},
            )
        )
        for db in (sqlite, csr)
    ]
    assert partitions[0] == partitions[1]
    inside = {n for n, d in graph.nodes(data=True) if d["position"][0] < 50}
    clustered = set().union(*partitions[1])
    # edges leave the roi, and their far ends are clustered with them
    assert clustered - inside
    assert len(inside) < graph.number_of_nodes()


def test_graph_mws_arrays_keep_the_edges_that_leave_the_roi(tmp_path):
    """Nodes 1 and 2 are in ``roi``, node 3 is not, and both are tied to it."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_node(1, position=(10.0, 10.0, 10.0), size=1)
    graph.add_node(2, position=(30.0, 30.0, 30.0), size=1)
    graph.add_node(3, position=(90.0, 90.0, 90.0), size=1)
    graph.add_edge(1, 3, adj=0.9)
    graph.add_edge(2, 3, adj=0.8)
    for db in both_dbs(tmp_path, graph):
        task = GraphMWS(
            roi=Roi((0, 0, 0), (50, 50, 50)),
            db=db,
            lut=LUT(path=tmp_path / f"{db.db_type}.npz"),
            weights={"adj": (1.0, 0.0)},
        )
        assert partition(task) == {frozenset({1, 2, 3})}, db.db_type


def test_graph_mws_arrays_look_up_ids_above_2_53_exactly(tmp_path):
    """Ids that are the same float64 are told apart in the starting LUT."""
    import networkx as nx

    a, b, c = 2**60, 2**60 + 1, 2**60 + 2
    assert float(a) == float(b) == float(c)
    graph = nx.Graph()
    for i, node in enumerate((a, b, c)):
        graph.add_node(node, position=(10.0 * i + 5, 5.0, 5.0), size=1)
    graph.add_edge(a, b, adj=-1.0)
    graph.add_edge(b, c, adj=-1.0)
    _, csr = both_dbs(tmp_path, graph)
    starting = LUT(path=tmp_path / "starting.npz")
    starting.save(np.array([[c, a, b], [c, a, a]]))
    task = GraphMWS(
        roi=MWS_ROI,
        db=csr,
        lut=LUT(path=tmp_path / "lut.npz"),
        starting_lut=starting,
        weights={"adj": (1.0, 0.0)},
    )
    assert partition(task) == {frozenset({a, b}), frozenset({c})}


def test_graph_mws_arrays_keep_a_starting_lut(tmp_path):
    graph = random_graph(seed=1)
    sqlite, csr = both_dbs(tmp_path, graph)
    nodes = np.arange(1, graph.number_of_nodes() + 1)
    starting = LUT(path=tmp_path / "starting.npz")
    # shuffled, so the LUT is not in id order; groups of three are pre-merged
    order = np.random.default_rng(0).permutation(len(nodes))
    starting.save(np.array([nodes[order], ((nodes - 1) // 3 + 1)[order]]))
    partitions = [
        partition(
            GraphMWS(
                roi=MWS_ROI,
                db=db,
                lut=LUT(path=tmp_path / f"{db.db_type}.npz"),
                starting_lut=starting,
                weights={"adj": (1.0, -0.3), "lr": (2.0, -0.9)},
            )
        )
        for db in (sqlite, csr)
    ]
    assert partitions[0] == partitions[1]
    for group in partitions[1]:
        for node in group:
            triple = {3 * ((node - 1) // 3) + k for k in (1, 2, 3)}
            assert triple <= group


def test_graph_mws_arrays_need_every_node_in_the_starting_lut(tmp_path):
    graph = random_graph(seed=2, n=30, m=60)
    _, csr = both_dbs(tmp_path, graph)
    starting = LUT(path=tmp_path / "starting.npz")
    starting.save(np.array([[1, 2], [1, 1]]))
    task = GraphMWS(
        roi=MWS_ROI,
        db=csr,
        lut=LUT(path=tmp_path / "lut.npz"),
        starting_lut=starting,
        weights={"adj": (1.0, 0.0)},
    )
    with pytest.raises(KeyError, match="starting LUT"):
        partition(task)


def test_graph_mws_arrays_on_a_graph_without_edges(tmp_path):
    import networkx as nx

    graph = nx.Graph()
    graph.add_node(1, position=(1.0, 1.0, 1.0), size=1)
    _, csr = both_dbs(tmp_path, graph)
    task = GraphMWS(
        roi=MWS_ROI,
        db=csr,
        lut=LUT(path=tmp_path / "lut.npz"),
        weights={"adj": (1.0, 0.0)},
    )
    assert partition(task) == set()
