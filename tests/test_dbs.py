import pytest

from volara.artifacts import total_bytes
from volara.dbs import DB, PostgreSQL, SQLite


def psql_is_available():
    try:
        import psycopg2

        conn = psycopg2.connect(
            dbname="pytest",
        )
        conn.close()
        return True
    except psycopg2.OperationalError:
        return False
    except ImportError:
        return False


@pytest.mark.parametrize(
    "db_type",
    [
        "sqlite",
        pytest.param(
            "postgresql",
            marks=pytest.mark.skipif(
                not psql_is_available(),
                reason="PostgreSQL is not available",
            ),
        ),
    ],
)
def test_dbs(db_type: str, tmp_path):
    db: DB
    if db_type == "sqlite":
        db = SQLite(
            node_attrs={"color": 3},
            edge_attrs={
                "y_aff": "float",
            },
            ndim=2,
            path=tmp_path / "db.sqlite",
        )
    else:
        db = PostgreSQL(
            node_attrs={"color": 3},
            edge_attrs={
                "y_aff": "float",
            },
            ndim=2,
        )

    with pytest.raises(RuntimeError):
        db.open("r")

    db.init()
    graph_provider = db.open("r+")

    g = graph_provider.read_graph()
    assert g.number_of_nodes() == 0
    assert g.number_of_edges() == 0

    g.add_node(
        0,
        position=(0, 0),
        color=[155, 100, 0],
    )
    g.add_node(
        1,
        position=(1, 1),
        color=[55, 100, 155],
    )
    g.add_edge(0, 1, y_aff=0.5)
    graph_provider.write_graph(g)

    graph_provider = db.open("r")
    g2 = graph_provider.read_graph()
    assert g2.number_of_nodes() == 2
    assert g2.number_of_edges() == 1

    assert g2.nodes[0]["color"] == (155, 100, 0)
    assert g2.nodes[1]["color"] == (55, 100, 155)
    assert g2.edges[0, 1]["y_aff"] == 0.5
    assert g2.nodes[0]["position"] == (0, 0)
    assert g2.nodes[1]["position"] == (1, 1)

    # a part is a table or a column here: it has no file and no size of its own
    for part in (db.nodes(), db.edges(), db.node_attr("color"), db.edge_attr("y_aff")):
        assert part.paths is None and part.bytes is None
    # ...so the bytes of a task that writes parts of it cannot be measured:
    # None, not a sum over whatever else the task wrote
    assert total_bytes(db.node_parts()) is None
    assert total_bytes([]) == 0
    if isinstance(db, SQLite):
        # the whole database is every file it keeps: the database and its metadata
        files = [f for f in tmp_path.iterdir() if f.is_file()]
        assert sorted(db.paths) == sorted(files) and len(files) == 2
        assert db.bytes == total_bytes([db]) == sum(f.stat().st_size for f in files)
    else:
        assert db.paths is None and db.bytes is None

    # an attribute part drops that attribute and leaves everything else
    db.edge_attr("y_aff").drop()
    g3 = db.open("r").read_graph()
    assert g3.edges[0, 1]["y_aff"] is None
    assert g3.nodes[0]["color"] == (155, 100, 0)
    db.node_attr("color").drop()
    g3 = db.open("r").read_graph()
    assert g3.number_of_nodes() == 2 and g3.number_of_edges() == 1
    # SQLite keeps a vector as one column per element, PostgreSQL as one array
    assert g3.nodes[0]["color"] in (None, (None, None, None))
    assert g3.nodes[1]["position"] == (1, 1)

    # an attribute the graph does not declare holds nothing: no error, as on CSR
    db.edge_attr("never_written").drop()
    db.node_attr("never_written").drop()
    assert db.open("r").read_graph().number_of_nodes() == 2

    # the edges part drops the edges and keeps the nodes
    db.edges().drop()
    graph_provider = db.open("r")
    g3 = graph_provider.read_graph()

    assert g3.number_of_nodes() == 2
    assert g3.number_of_edges() == 0

    # the nodes part is the graph: without nodes nothing else means anything
    db.nodes().drop()
    if isinstance(db, SQLite):
        assert db.paths == [] and db.bytes == 0
        with pytest.raises(RuntimeError):
            db.open("r")
    else:
        # emptied, as opening it with "w" does: it is still a database
        assert db.open("r").read_graph().number_of_nodes() == 0

    graph_provider = db.open("w")


@pytest.mark.parametrize(
    "db_type",
    [
        "sqlite",
        pytest.param(
            "postgresql",
            marks=pytest.mark.skipif(
                not psql_is_available(),
                reason="PostgreSQL is not available",
            ),
        ),
    ],
)
def test_drop_does_not_create(db_type: str, tmp_path):
    """drop()/drop_edges() on a database that was never created must be a no-op and
    must NOT bring the database into existence (regression for PR#33 review: a fresh
    Postgres DB used to be created by drop() via open('w'))."""
    db: DB
    if db_type == "sqlite":
        db = SQLite(
            node_attrs={"color": 3},
            edge_attrs={"y_aff": "float"},
            ndim=2,
            path=tmp_path / "never_created.sqlite",
        )
    else:
        db = PostgreSQL(
            node_attrs={"color": 3},
            edge_attrs={"y_aff": "float"},
            ndim=2,
            name="volara_pytest_never_created",
        )

    # Sanity: the DB does not exist yet.
    with pytest.raises(RuntimeError):
        db.open("r")

    # Dropping a non-existent DB is a successful no-op...
    db.drop_edges()
    db.drop()

    # ...and must not have created it.
    with pytest.raises(RuntimeError):
        db.open("r")


def test_sqlite_is_measured_and_dropped_whatever_attributes_the_descriptor_has(
    tmp_path,
):
    """A configuration that changed after the database was written must still
    be able to measure it and to drop it: the descriptor's attributes are not
    compared with the stored ones for either."""
    path = tmp_path / "graph.sqlite"
    SQLite(path=path, edge_attrs={"y_aff": "float"}, ndim=2).open("w").close()
    files = sorted(f for f in tmp_path.iterdir() if f.is_file())
    assert len(files) == 2

    changed = SQLite(path=path, edge_attrs={"y_aff": "float", "x_aff": "float"}, ndim=2)
    with pytest.raises(AssertionError):
        changed.open("r")  # reading does compare them
    assert sorted(changed.paths) == files
    assert changed.bytes == sum(f.stat().st_size for f in files)
    changed.nodes().drop()
    assert list(tmp_path.iterdir()) == [] and changed.bytes == 0


def test_drop_reraises_real_failures(monkeypatch):
    """A real connection failure must NOT be swallowed by drop()/drop_edges().

    Needs no live Postgres: the change is in the ``except`` clause, so we make
    ``open()`` raise. Before the fix both methods caught every ``RuntimeError``,
    so a refused connection was indistinguishable from a fresh database and the
    drop silently "succeeded".

    pytest tests/test_dbs.py::test_drop_reraises_real_failures
    """
    db = PostgreSQL(
        node_attrs={"color": 3},
        edge_attrs={"y_aff": "float"},
        ndim=2,
        name="volara_pytest_never_created",
    )

    def refused(*args, **kwargs):
        raise RuntimeError("could not connect to server: Connection refused")

    monkeypatch.setattr(PostgreSQL, "open", refused)
    with pytest.raises(RuntimeError, match="Connection refused"):
        db.drop()
    with pytest.raises(RuntimeError, match="Connection refused"):
        db.drop_edges()

    # ...while a genuinely fresh database stays a silent no-op: it is never
    # opened with "w", which would create it.
    modes = []

    def fresh(self, mode="r"):
        modes.append(mode)
        raise RuntimeError("metadata does not exist")

    monkeypatch.setattr(PostgreSQL, "open", fresh)
    db.drop()
    db.drop_edges()
    db.edge_attr("y_aff").drop()
    assert modes == ["r+"] * 3

    # a database that exists is emptied by opening it with "w"
    modes.clear()
    monkeypatch.setattr(
        PostgreSQL, "open", lambda self, mode="r": modes.append(mode) or object()
    )
    db.drop()
    assert modes == ["r+", "w"]


@pytest.mark.parametrize("port", [None, 5433])
def test_postgresql_port_is_passed_to_provider(port, monkeypatch):
    """``PostgreSQL.port`` reaches funlib's provider; ``None`` (the default) leaves
    the choice to libpq, i.e. ``PGPORT`` or 5432. Needs no live Postgres."""
    captured = {}

    def provider(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("volara.dbs.PgSQLGraphDatabase", provider)
    kwargs = {} if port is None else {"port": port}
    db = PostgreSQL(node_attrs={"color": 3}, ndim=2, **kwargs)
    db.open("r")
    assert captured["db_port"] == port
    assert PostgreSQL.model_validate_json(db.model_dump_json()).port == port


def test_postgresql_has_no_size_on_a_filesystem():
    """Needs no server: a PostgreSQL database and its parts have no paths, so
    no bytes. Every part is one owner: an attribute is never in the nodes or
    the edges."""
    db = PostgreSQL(edge_attrs={"y_aff": "float"}, name="volara_pytest_no_server")
    parts = [*db.node_parts(), *db.edge_parts()]
    assert parts == [
        db.nodes(),
        db.node_attr("size"),
        db.node_attr("filtered"),
        db.edges(),
        db.edge_attr("distance"),
        db.edge_attr("y_aff"),
    ]
    for artifact in (db, *parts):
        assert artifact.paths is None and artifact.bytes is None
    assert len({part.key for part in parts} | {db.key}) == len(parts) + 1
    with pytest.raises(ValueError, match="part of the nodes"):
        db.node_attr("position")


def test_a_sqlite_url_path_is_cast_to_a_local_file(tmp_path):
    """SQLite needs a real file, so a URL `path` maps to a local file under the
    remote root with a warning -- never the relative directory `memory:/...`."""
    from volara.paths import get_remote_root, set_remote_root

    before = get_remote_root()
    set_remote_root(tmp_path / "remote")
    try:
        with pytest.warns(UserWarning, match="SQLite databases live on the local"):
            db = SQLite(
                path="memory://bucket/graph.db",
                node_attrs={"color": 3},
                edge_attrs={"aff": "float"},
            )
            local = db.local
        assert (
            local == (tmp_path / "remote" / "memory" / "bucket" / "graph.db").resolve()
        )
        assert db.id == "graph"
        assert db.model_dump()["path"] == "memory://bucket/graph.db"
        db.open("w")
        assert local.exists()
        db.drop()
        assert not local.exists()
    finally:
        set_remote_root(before)


def test_csr_pipeline_matches_sqlite(bulk):
    """Extract frags and aff agglom into a CSR database give the nodes and
    edges they give in SQLite, although neither task asks for bulk writes."""
    from funlib.geometry import Coordinate

    block, context = Coordinate(10, 10), Coordinate(2, 2)
    sqlite_db, _ = bulk.pipeline("plain", False, block, context)
    csr_db = bulk.db("csr", csr=True)
    bulk.extract_frags(csr_db, "csr", False, block, context)
    bulk.aff_agglom(csr_db, "csr", False, block, context)

    assert bulk.nodes(csr_db) == bulk.nodes(sqlite_db)
    want, got = bulk.edges(sqlite_db), bulk.edges(csr_db)
    assert len(want) > 0 and set(got) == set(want)
    for pair, data in want.items():
        assert got[pair]["aff"] == pytest.approx(data["aff"]), pair


def test_csr_drop_edges_and_drop(bulk):
    from funlib.geometry import Coordinate

    db = bulk.db("csr", csr=True)
    bulk.extract_frags(db, "csr", False, Coordinate(10, 10), Coordinate(2, 2))
    bulk.aff_agglom(db, "csr", False, Coordinate(10, 10), Coordinate(2, 2))
    nodes = bulk.nodes(db)
    db.drop_edges()
    assert bulk.nodes(db) == nodes and not bulk.edges(db)
    db.drop()
    db.drop()  # nothing there: no error, and nothing created
    assert not db.local.exists()
    with pytest.raises(RuntimeError):
        db.open("r")


def _file_bytes(path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _paths(*parts) -> list:
    """The paths of parts that have files of their own."""
    return [path for part in parts for path in part.paths]


def _bytes(*parts) -> int:
    return sum(part.bytes for part in parts)


def _graph_files(*artifacts) -> list:
    """The files of the parts of graphs among ``artifacts``."""
    from volara.dbs import GraphPart

    return sorted(_paths(*(a for a in artifacts if isinstance(a, GraphPart))))


def test_the_bytes_of_two_tasks_on_one_csr_graph_sum_to_its_directory(bulk):
    """ExtractFrags writes the nodes and AffAgglom the edges of one graph. Each
    task's bytes are those of its own artifacts, measured after the fact. No
    part has two owners and every file of the graph has one, so together they
    are what is on disk: nothing twice, nothing left out. A rerun over the
    existing output changes neither. Dropping a task removes its parts alone."""
    from funlib.geometry import Coordinate

    from volara.blockwise import DistanceAgglom

    db = bulk.db("csr", csr=True)
    args = (db, "csr", False, Coordinate(10, 10), Coordinate(2, 2))
    extract, agglom = bulk.extract_frags_task(*args), bulk.aff_agglom_task(*args)
    assert extract.artifacts == [
        extract.frags_data,
        db.nodes(),
        db.node_attr("size"),
        db.node_attr("filtered"),  # declared, never written: the creator's
    ]
    assert agglom.artifacts == [
        db.edges(),
        db.edge_attr("distance"),  # declared, never written
        db.edge_attr("aff"),
    ]
    pipeline = extract + agglom
    assert pipeline.artifacts == extract.artifacts + agglom.artifacts
    assert len({a.key for a in pipeline.artifacts}) == len(pipeline.artifacts)
    assert [a.bytes for a in pipeline.artifacts] == [0] * 7

    def written(task) -> int:
        return _bytes(*task.artifacts)

    def files() -> list:
        return sorted(f for f in db.local.rglob("*") if f.is_file())

    bulk._run(extract)
    bulk._run(agglom)
    frags = _file_bytes(bulk.frags_path("csr"))
    sizes = written(extract), written(agglom)
    assert sizes[0] > frags > 0 and sizes[1] > 0
    # every file of the graph belongs to one part of one task; none is pending
    assert _graph_files(*pipeline.artifacts) == files() and db.pending_paths == []
    assert sum(sizes) == frags + _file_bytes(db.local) == frags + db.bytes
    assert total_bytes(pipeline.artifacts) == sum(sizes)

    # a rerun over what is there: every block again, the same output
    for task in (extract, agglom):
        task.drop(drop_outputs=False)
        bulk._run(task)
    assert (written(extract), written(agglom)) == sizes
    assert _graph_files(*pipeline.artifacts) == files()

    # one task is assumed to write the edges of a graph. A second one claims
    # the same parts: a known limit. The pipeline lists each part once, so its
    # total stays what is on disk
    second = DistanceAgglom(
        storage=db, frags_data=extract.frags_data, block_size=args[3], context=args[4]
    )
    assert second.artifacts == agglom.artifacts
    assert (pipeline + second).artifacts == pipeline.artifacts
    assert _bytes(*(pipeline + second).artifacts) == frags + db.bytes

    # an attribute part drops alone: the nodes, the edges and the other
    # attributes stay, and its blanked array keeps its size
    nodes, edges = bulk.nodes(db), bulk.edges(db)
    db.edge_attr("aff").drop()
    assert bulk.nodes(db) == nodes and set(bulk.edges(db)) == set(edges)
    assert all(data.get("aff") is None for data in bulk.edges(db).values())
    assert (written(extract), written(agglom)) == sizes
    assert _graph_files(*pipeline.artifacts) == files()

    # dropping the task that created the edges leaves the nodes as they were
    agglom.drop()
    assert bulk.nodes(db) == nodes and not bulk.edges(db)
    assert 0 < written(agglom) < sizes[1]
    assert written(extract) + written(agglom) == frags + db.bytes
    assert _graph_files(*pipeline.artifacts) == files()
    # dropping the task that created the nodes removes the graph and the array
    extract.drop()
    assert not db.local.exists() and not bulk.frags_path("csr").exists()
    assert written(extract) == written(agglom) == db.bytes == 0


def test_csr_parts_are_files_and_an_attribute_is_dropped_alone(tmp_path):
    """Every file of a CSR graph belongs to one part: the nodes, the edges,
    or one attribute, in the graph or in a directory of `extra_fields`.
    Dropping an attribute leaves everything else: one the graph stores is
    blanked and keeps its array, one of `extra_fields` is removed."""
    import numpy as np
    from funlib.persistence.graphs import CSRGraphDataBase
    from funlib.persistence.graphs.csr_graph_database import GraphIsReadOnly

    from volara.dbs import CSR

    path = tmp_path / "rag.csr"
    ids = np.array([3, 1, 2], dtype=np.uint64)
    CSRGraphDataBase.from_arrays(
        path,
        ids,
        {"position": np.arange(9.0).reshape(3, 3), "size": np.array([4, 5, 6])},
        np.array([1, 2], dtype=np.uint64),
        np.array([2, 3], dtype=np.uint64),
        {
            "adj_weight": np.array([0.5, 0.25]),
            "lr_weight": np.array([1.0, 2.0]),
        },
        cell_size=10.0,
    ).close()
    extra = [tmp_path / "model-a", tmp_path / "model-b"]
    graph = CSR(
        path=path,
        node_attrs={"size": "int"},
        edge_attrs={"adj_weight": "float", "lr_weight": "float"},
    )
    db = graph.model_copy(update={"extra_fields": extra})

    def files(*folders) -> list:
        return sorted(f for d in folders for f in d.rglob("*") if f.is_file())

    # the nodes, the edges and each attribute this graph holds: every file once
    structure = [db.nodes(), db.edges()]
    stored = [
        db.node_attr("size"),
        db.edge_attr("adj_weight"),
        db.edge_attr("lr_weight"),
    ]
    assert all(len(_paths(part)) == 1 for part in stored)
    assert sorted(_paths(*structure, *stored)) == files(path)
    assert _bytes(*structure, *stored) == _file_bytes(path) == db.bytes
    # the defaults this graph was not created with, and an unknown attribute
    for part in (*db.node_parts(), *db.edge_parts(), db.edge_attr("never_written")):
        if part not in (*structure, *stored):
            assert part.paths == [] and part.bytes == 0

    # node attributes in directories of extra fields are parts too, alone in
    # a directory or sharing one
    embedding = np.arange(12, dtype=np.float32).reshape(3, 4)
    CSR(path=path, extra_fields=extra[0]).open("r+").write_node_arrays(
        ids, embedding=embedding
    )
    CSR(path=path, extra_fields=extra[1]).open("r+").write_node_arrays(
        ids, label=np.array([7, 8, 9]), score=np.array([0.1, 0.2, 0.3])
    )
    held = [db.node_attr(name) for name in ("embedding", "label", "score")]
    assert sorted(_paths(*held)) == files(*extra) and db.pending_paths == []
    assert db.node_attr("embedding").bytes == _file_bytes(extra[0]) > 0
    assert _bytes(*held[1:]) == _file_bytes(extra[1])
    assert db.bytes == _file_bytes(path)  # extra fields are not part of the graph

    # dropping an extra attribute removes it and leaves the graph and the others
    before = {f: f.read_bytes() for f in files(path)}
    db.node_attr("embedding").drop()
    db.node_attr("label").drop()
    assert files(extra[0]) == [] and db.node_attr("embedding").bytes == 0
    assert sorted(_paths(db.node_attr("score"))) == files(extra[1])
    assert {f: f.read_bytes() for f in files(path)} == before
    assert sorted(CSR(path=path, extra_fields=extra[1]).open("r").node_attrs) == [
        "position",
        "score",
        "size",
    ]
    db.node_attr("embedding").drop()  # nothing stored: no error
    # the graph is read-only through a descriptor with extra fields
    for part in (db.node_attr("size"), db.edge_attr("lr_weight"), db.edges()):
        with pytest.raises(GraphIsReadOnly):
            part.drop()
    assert {f: f.read_bytes() for f in files(path)} == before

    # an attribute the graph stores is blanked: it keeps its array and its bytes
    size, weight = graph.node_attr("size"), graph.edge_attr("lr_weight")
    sizes = size.bytes, weight.bytes
    size.drop()
    weight.drop()
    graph.edge_attr("never_written").drop()  # nothing stored: no error
    nodes, edges = graph.open("r").read_arrays()
    assert not nodes["size"].any() and np.isnan(edges["lr_weight"]).all()
    assert sorted(edges["adj_weight"]) == [0.25, 0.5] and len(nodes["id"]) == 3
    assert (size.bytes, weight.bytes) == sizes
    assert sorted(_paths(*structure, *stored)) == files(path)
    # the edges go with every edge attribute; the nodes are the graph
    graph.edges().drop()
    assert graph.open("r").num_edges == 0 and graph.open("r").num_nodes == 3
    graph.nodes().drop()
    assert not path.exists() and files(extra[1]) != []


def test_csr_arrays_are_rebuilt_once_per_task(bulk, monkeypatch):
    """Blocks only append: the arrays are rebuilt when a task ends, not after
    every block, which a worker's blocks would otherwise each trigger."""
    from funlib.geometry import Coordinate
    from funlib.persistence.graphs import CSRGraphDataBase

    builds = []
    build = CSRGraphDataBase._build
    monkeypatch.setattr(
        CSRGraphDataBase,
        "_build",
        lambda self, *a, **k: builds.append(1) or build(self, *a, **k),
    )
    db = bulk.db("csr", csr=True)
    bulk.extract_frags(db, "csr", False, Coordinate(5, 5), Coordinate(2, 2))
    assert len(builds) == 1
    bulk.aff_agglom(db, "csr", False, Coordinate(5, 5), Coordinate(2, 2))
    assert len(builds) == 2


def test_csr_opens_a_store_without_the_default_attributes(tmp_path):
    """A store that volara did not write has no `filtered` and no `distance`.
    It opens for reading; an attribute that was asked for by name still has to
    be there; creating a store still gives it the defaults."""
    import numpy as np
    from funlib.persistence.graphs import CSRGraphDataBase

    from volara.dbs import CSR

    path = tmp_path / "bare.csr"
    CSRGraphDataBase.from_arrays(
        path,
        np.array([1, 2], dtype=np.uint64),
        {"position": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
        np.array([1], dtype=np.uint64),
        np.array([2], dtype=np.uint64),
        {"adj_weight": np.array([0.5], dtype=np.float32)},
        cell_size=10.0,
    ).close()

    for mode in ("r", "r+"):
        provider = CSR(path=path).open(mode)
        assert sorted(provider.node_attrs) == ["position"]
        assert sorted(provider.edge_attrs) == ["adj_weight"]
        assert provider.num_edges == 1
    assert CSR(path=path, edge_attrs={"adj_weight": "float"}).open("r").num_nodes == 2
    with pytest.raises(ValueError, match="'lr_weight' is not in"):
        CSR(path=path, edge_attrs={"lr_weight": "float"}).open("r")
    with pytest.raises(ValueError, match="'size' is not in"):
        CSR(path=path, node_attrs={"size": "int"}).open("r")

    created = CSR(path=tmp_path / "new.csr").open("w")
    assert sorted(created.node_attrs) == ["filtered", "position", "size"]
    assert sorted(created.edge_attrs) == ["distance"]


def test_csr_extra_fields_are_written_and_read_beside_the_graph(tmp_path):
    """`extra_fields` names directories of node attributes outside the graph.
    The first write creates an attribute from the array; the graph itself is
    read-only through such a handle and its directory is not changed."""
    import numpy as np
    from funlib.persistence.graphs import CSRGraphDataBase
    from funlib.persistence.graphs.csr_graph_database import GraphIsReadOnly

    from volara.dbs import CSR

    path = tmp_path / "rag.csr"
    ids = np.array([3, 1, 2], dtype=np.uint64)
    CSRGraphDataBase.from_arrays(
        path,
        ids,
        {"position": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])},
        np.array([1], dtype=np.uint64),
        np.array([2], dtype=np.uint64),
        {"adj_weight": np.array([0.5], dtype=np.float32)},
        cell_size=10.0,
    ).close()
    before = sorted(p.name for p in path.rglob("*"))

    db = CSR(path=path, extra_fields=tmp_path / "model-a")
    assert CSR.model_validate_json(db.model_dump_json()) == db
    with pytest.raises(ValueError, match="holds no extra node attributes"):
        db.open("r")
    embedding = np.arange(12, dtype=np.float32).reshape(3, 4)
    provider = db.open("r+")
    provider.write_node_arrays(ids, embedding=embedding)
    with pytest.raises(GraphIsReadOnly):
        provider.write_edge_arrays(np.array([1]), np.array([3]))
    assert sorted(p.name for p in path.rglob("*")) == before

    nodes, _ = db.open("r").read_arrays(node_attrs=["embedding"], edge_attrs=[])
    assert nodes["embedding"].dtype == np.float32
    np.testing.assert_array_equal(
        nodes["embedding"][np.argsort(nodes["id"])], embedding[np.argsort(ids)]
    )
    # the defaults the graph lacks are not created as extra attributes
    assert sorted(db.open("r+").node_attrs) == ["embedding", "position"]

    # several directories; each attribute is read from the one that holds it
    second = CSR(path=path, extra_fields=tmp_path / "model-b")
    second.open("r+").write_node_arrays(ids, label=np.array([7, 8, 9]))
    both = CSR(path=path, extra_fields=[tmp_path / "model-a", tmp_path / "model-b"])
    assert sorted(both.open("r").node_attrs) == ["embedding", "label", "position"]

    # extra fields belong to a graph that exists
    with pytest.raises(ValueError, match="extra_fields belong to a graph that exists"):
        db.open("w")
    # dropping the graph leaves them alone
    db.drop()
    assert not path.exists() and (tmp_path / "model-a" / "meta.json").exists()


def test_csr_extra_edge_fields_report_paths_and_bytes(tmp_path):
    """REGRESSION (#124): an edge attribute in an ``extra_fields`` directory must
    report its stored files and non-zero bytes through ``edge_attr(name)``."""
    import numpy as np
    from funlib.persistence.graphs import CSRGraphDataBase

    from volara.dbs import CSR

    path = tmp_path / "rag.csr"
    extra_dir = tmp_path / "extra"
    ids = np.array([1, 2], dtype=np.uint64)
    CSRGraphDataBase.from_arrays(
        path,
        ids,
        {"position": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
        np.array([1], dtype=np.uint64),
        np.array([2], dtype=np.uint64),
        {"adj_weight": np.array([0.5], dtype=np.float32)},
        cell_size=10.0,
    ).close()

    db = CSR(path=path, edge_attrs={"new_score": "float"}, extra_fields=extra_dir)
    g = db.open("r+")
    g.write_edge_arrays(
        np.array([1], dtype=np.uint64),
        np.array([2], dtype=np.uint64),
        new_score=np.array([0.75], dtype=np.float64),
    )
    g.close()

    part = db.edge_attr("new_score")
    assert part.paths is not None and len(part.paths) > 0
    assert (part.bytes or 0) > 0

    part.drop()
    assert part.paths == []
    assert part.bytes == 0
