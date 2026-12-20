from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

from funlib.persistence.graphs import PgSQLGraphDatabase, SQLiteGraphDataBase
from funlib.persistence.graphs.csr_graph_database import CSRGraphDataBase
from funlib.persistence.graphs.sql_graph_database import SQLGraphDataBase
from funlib.persistence.types import Vec
from pydantic import field_validator
from upath import UPath

from .artifacts import bytes_of
from .paths import PydanticUPath, local_path, rm, to_upath
from .utils import StrictBaseModel

AttrsDict = dict[str, Any]
GraphProvider = SQLGraphDataBase | CSRGraphDataBase
PartName = Literal["nodes", "edges", "node_attr", "edge_attr"]


class DB(StrictBaseModel, ABC):
    """
    A base class for defining the common attributes and methods for all
    database types.
    """

    node_attrs: dict[str, str | int] | None = None
    """
    node_attrs defines the custom node attributes you may want to save for
    your super voxels. An example of some custom node attrs is provided here:

        `node_attrs={"raw_intensity": "float"}`

    This adds a float column with name "raw_intensity" to the nodes table
    in your graph db. You can later use this attribute by name to use this
    value in a blockwise task.
    """
    edge_attrs: dict[str, str | int] | None = None
    """
    edge_attrs defines the custom edge attributes you may want to save between
    your super voxels. An example of some custom edge attrs is provided here:

        `edge_attrs={"z_aff": "float", "y_aff": "float", "x_aff": "float"}`

    This adds a float columns with names ["{zyx}_affinity"] to the edges table
    in your graph db. You can later use these attributes by name to use these
    values in a blockwise task.
    """

    ndim: int = 3
    """
    The dimensionality of your spatial data. This is used to define the number
    of coordinates used to index your node locations.
    """

    bulk_only: ClassVar[bool] = False
    """
    True for a database whose writes only become readable when a task ends.
    Tasks write to it through their bulk path whatever their ``bulk_write``.
    """

    @property
    def default_node_attrs(self) -> AttrsDict:
        """
        The type definitions for the default node attributes stored in our database.

        Our DBs will always store supervoxels with the following attributes:

        position: `(float, float, float)`:

            The center of mass of the supervoxel

        size: `int`:

            the number of voxels in this supervoxel

        filtered: `bool`:

            whether or not this fragment has been filtered out

        """
        return {"position": Vec(float, self.ndim), "size": int, "filtered": bool}

    @property
    def default_edge_attrs(self) -> AttrsDict:
        """
        The type definitions for the default edge attributes stored in our database.

        Our DBs will always store edges between supervoxels with the following attributes:

        distance: `float`:

            The distance between center of masses of our super voxels

        """
        return {"distance": float}

    @property
    def graph_attrs(self) -> tuple[AttrsDict, AttrsDict]:
        """
        Get all node and edge attributes including default and user provided attributes
        """
        node_attrs = self.node_attrs if self.node_attrs is not None else {}
        parsed_node_attrs = {
            k: (Vec(float, v) if isinstance(v, int) else eval(v))
            for k, v in node_attrs.items()
        }
        parsed_node_attrs = {**self.default_node_attrs, **parsed_node_attrs}
        edge_attrs = self.edge_attrs if self.edge_attrs is not None else {}
        parsed_edge_attrs = {
            k: (Vec(float, v) if isinstance(v, int) else eval(v))
            for k, v in edge_attrs.items()
        }
        parsed_edge_attrs = {**self.default_edge_attrs, **parsed_edge_attrs}
        return parsed_node_attrs, parsed_edge_attrs

    @abstractmethod
    def open(self, mode: str = "r") -> GraphProvider:
        """
        Return a `funlib.persistence.graphs.GraphDB` instance.
        """
        pass

    def init(self) -> None:
        """
        Create database if it doesn't exist yet.
        """
        try:
            self.open("r")
        except RuntimeError:
            self.open("w")

    def _stored(self) -> GraphProvider | None:
        """
        The database opened for writing (``"r+"``), or ``None`` when it was
        never created. Never creates it.
        """
        try:
            return self.open("r+")
        except RuntimeError:
            return None

    @abstractmethod
    def drop(self) -> None:
        """
        Drop all nodes (supervoxels), edges, and metadata
        """
        pass

    def drop_edges(self) -> None:
        """
        Drop all edges between nodes (supervoxels), and with them the values
        of every edge attribute, leaving the nodes, their attributes and the
        metadata intact. Nothing stored is a no-op.
        """
        stored = self._stored()
        if stored is not None:
            stored.drop_edges()

    def drop_node_attr(self, name: str) -> None:
        """
        Drop one node attribute, leaving the nodes, the edges and every other
        attribute: the graph then reads as if the attribute had never been
        written. Nothing stored is a no-op, and so is an attribute the stored
        graph does not declare: it holds no value of it, in every kind of
        database. See :class:`GraphPart` for what each kind of database keeps
        on disk.
        """
        stored = self._stored()
        if stored is not None and name in stored.node_attrs:
            stored.drop_node_attr(name)

    def drop_edge_attr(self, name: str) -> None:
        """
        Drop one edge attribute, leaving the nodes, the edges and every other
        attribute. Nothing stored is a no-op, and so is an attribute the
        stored graph does not declare.
        """
        stored = self._stored()
        if stored is not None and name in stored.edge_attrs:
            stored.drop_edge_attr(name)

    @property
    @abstractmethod
    def id(self) -> str:
        """
        A unique identifier for this databse.
        """
        pass

    @property
    def key(self) -> tuple[str, ...]:
        """
        Identifies this database among artifacts: its kind and location.
        """
        return (type(self).__name__, self.id)

    @property
    def paths(self) -> list[UPath] | None:
        """
        The files and directories the whole database is stored in now, or
        ``None`` (the default) for a database that is not stored on a
        filesystem.
        """
        return None

    @property
    def bytes(self) -> int | None:
        """
        The bytes stored under `paths` now; ``0`` when nothing is stored,
        ``None`` when `paths` is ``None``.
        """
        return bytes_of(self.paths)

    def nodes(self) -> "GraphPart":
        """
        The nodes of this graph: their ids and positions, and what it takes
        to have nodes at all. No other attribute is part of it: each is a
        part of its own (`node_attr`).
        """
        return GraphPart(db=self, part="nodes")

    def edges(self) -> "GraphPart":
        """
        The edges of this graph: which node is joined to which. No edge
        attribute is part of it: each is a part of its own (`edge_attr`).
        """
        return GraphPart(db=self, part="edges")

    def node_attr(self, name: str) -> "GraphPart":
        """
        One node attribute of this graph. The position is not one: it is part
        of `nodes`.
        """
        if name == "position":
            raise ValueError(
                "'position' is part of the nodes, not a node attribute of its own"
            )
        return GraphPart(db=self, part="node_attr", name=name)

    def edge_attr(self, name: str) -> "GraphPart":
        """
        One edge attribute of this graph.
        """
        return GraphPart(db=self, part="edge_attr", name=name)

    def node_parts(self, attrs: Sequence[str] | None = None) -> list["GraphPart"]:
        """
        What a task that creates the nodes of this graph writes, as a list of
        parts: `nodes`, then `node_attr` for each of ``attrs``. ``None`` names
        every node attribute this descriptor declares (`graph_attrs`): a
        graph stores a value, or a missing one, for each of them with every
        node, whether the task writes the attribute or not.
        """
        if attrs is None:
            attrs = [name for name in self.graph_attrs[0] if name != "position"]
        return [self.nodes(), *(self.node_attr(name) for name in attrs)]

    def edge_parts(self, attrs: Sequence[str] | None = None) -> list["GraphPart"]:
        """
        What a task that creates the edges of this graph writes, as a list of
        parts: `edges`, then `edge_attr` for each of ``attrs``. ``None`` names
        every edge attribute this descriptor declares (`graph_attrs`).
        """
        if attrs is None:
            attrs = list(self.graph_attrs[1])
        return [self.edges(), *(self.edge_attr(name) for name in attrs)]

    def part_paths(self, part: PartName, name: str | None = None) -> list[UPath] | None:
        """
        The files one part is stored in now. ``None`` here: in an SQL database
        a part is a table or a column and has no file of its own.
        """
        return None


class GraphPart(StrictBaseModel):
    """
    A part of a graph database: its nodes, its edges, one node attribute or
    one edge attribute. Made by :meth:`DB.nodes`, :meth:`DB.edges`,
    :meth:`DB.node_attr` and :meth:`DB.edge_attr`.

    Everything a graph stores belongs to exactly one part. ``nodes`` is the
    ids and the positions; ``edges`` is which node is joined to which. Every
    other attribute is a part of its own, by name, so "the nodes with their
    size" are two parts. The parts are those of funlib.persistence (see "The
    parts of a stored graph" in its documentation), which also says which
    file belongs to which.

    Several tasks write into one graph: one creates the nodes, another adds
    edges, a third may add a single attribute. Each names the parts it writes
    as artifacts (see :mod:`volara.artifacts`), so that dropping the task
    removes those parts alone and `bytes` measures them alone. No two tasks
    name the same part.

    Parts of a :class:`CSR` graph are files and have `paths` and `bytes`.
    Parts of an SQL database are tables and columns: `paths` and `bytes` are
    ``None``.
    """

    db: DB
    """
    The graph this is a part of.
    """
    part: PartName
    name: str | None = None
    """
    The attribute, for ``"node_attr"`` and ``"edge_attr"``.
    """

    @property
    def key(self) -> tuple[str, ...]:
        """The key of `db`, the part and, for an attribute, its name."""
        return (*self.db.key, self.part, *([] if self.name is None else [self.name]))

    @property
    def paths(self) -> list[UPath] | None:
        """
        The files of this part that exist now, or ``None`` in a database
        where a part has no file of its own.
        """
        return self.db.part_paths(self.part, self.name)

    @property
    def bytes(self) -> int | None:
        """
        The bytes stored under `paths` now; ``0`` when nothing is stored.
        ``None`` when `paths` is ``None``: no estimate is made for a table or
        a column of an SQL database.
        """
        return bytes_of(self.paths)

    def drop(self) -> None:
        """
        Remove this part and nothing that can be stored without it. Nothing
        stored is a no-op.

        - ``"node_attr"``, ``"edge_attr"``: the values of that attribute. The
          nodes, the edges and every other attribute stay, and the graph
          reads as if the attribute had never been written. An attribute the
          graph itself stores stays declared: an SQL column is set to NULL on
          every row, and the array of a :class:`CSR` graph is written again
          with every value missing and **keeps its size**, so its `bytes` do
          not go to zero. A node attribute kept in a directory of
          ``extra_fields`` is removed with its file and its declaration: its
          `bytes` are ``0`` afterwards.
        - ``"edges"``: every edge, and with the edges the values of every
          edge attribute, whichever task wrote them: an edge attribute cannot
          be stored without its edge. The nodes and the node attributes stay.
        - ``"nodes"``: the whole database, as :meth:`DB.drop`. Edges and
          attributes are stored against the nodes (by row in :class:`CSR`, by
          id in SQL) and mean nothing without them. Node attributes kept in
          ``extra_fields`` directories are outside the database and are left,
          as :meth:`CSR.drop` leaves them.
        """
        if self.part == "nodes":
            self.db.drop()
        elif self.part == "edges":
            self.db.drop_edges()
        elif self.part == "node_attr":
            assert self.name is not None
            self.db.drop_node_attr(self.name)
        else:
            assert self.name is not None
            self.db.drop_edge_attr(self.name)


class SQLite(DB):
    """
    An SQLite database for storing and retrieving graph data.
    """

    db_type: Literal["sqlite"] = "sqlite"
    """
    A literal used for pydantic serialization and deserialization of
    DB Union types.
    """
    path: PydanticUPath
    """
    The path to the SQLite db file to use. SQLite needs a real file with
    locking, so a URL here is cast to a local path under
    :func:`volara.paths.get_remote_root` with a warning (see
    :func:`volara.paths.local_path`); use :class:`PostgreSQL` for a shared
    remote database.
    """

    @property
    def local(self) -> Path:
        """The local file behind `path`."""
        return local_path(self.path, what="SQLite databases")

    @property
    def id(self) -> str:
        return self.local.stem

    @property
    def key(self) -> tuple[str, ...]:
        return (self.db_type, str(self.local))

    @property
    def paths(self) -> list[UPath]:
        """
        The files that hold the database now, as
        :meth:`funlib.persistence.graphs.SQLiteGraphDataBase.paths` lists
        them: the database file, the side files SQLite keeps beside it while
        it uses them, and the file of the graph's metadata.
        `bytes` is their total size; a part of the database has none (see
        :class:`GraphPart`). Empty when nothing is stored.
        """
        if not self.local.exists():
            return []
        return [to_upath(file) for file in self._files()]

    def _files(self) -> list[Path]:
        """
        The files of the database as it is stored, whatever attributes this
        descriptor configures: listing or removing them must not depend on
        the descriptor agreeing with the store, so the database is opened
        without attributes rather than through `open`. A file that is not a
        graph database (yet) is itself what is stored.
        """
        try:
            stored = SQLiteGraphDataBase(
                self.local, position_attribute="position", mode="r"
            )
        except RuntimeError:
            # no graph database here; connecting may have left an empty file
            return [self.local]
        try:
            return stored.paths()
        finally:
            stored.close()

    def open(self, mode="r") -> SQLiteGraphDataBase:
        node_attrs, edge_attrs = self.graph_attrs

        if not self.local.parent.exists():
            self.local.parent.mkdir(parents=True)

        return SQLiteGraphDataBase(
            self.local,
            position_attribute="position",
            node_attrs=node_attrs,
            edge_attrs=edge_attrs,
            mode=mode,
        )

    def drop(self) -> None:
        """Remove every file of the database (`paths`)."""
        if not self.local.parent.exists():
            return
        for path in self._files():
            rm(path, recursive=False)


class PostgreSQL(DB):
    """
    A PostgreSQL database for storing and retrieving graph data.
    """

    db_type: Literal["postgresql"] = "postgresql"
    host: str = "localhost"
    port: int | None = None
    name: str = "volara"
    user: str | None = None
    password: str | None = None

    @property
    def id(self) -> str:
        return self.name

    @property
    def key(self) -> tuple[str, ...]:
        return (self.db_type, self.host, str(self.port), self.name)

    @property
    def paths(self) -> None:
        """
        ``None``: the database lives in a PostgreSQL server, not on a
        filesystem volara can list, so `bytes` is ``None`` too.
        """
        return None

    def open(self, mode="r") -> PgSQLGraphDatabase:
        node_attrs, edge_attrs = self.graph_attrs

        return PgSQLGraphDatabase(
            db_host=self.host,
            db_port=self.port,
            db_name=self.name,
            db_user=self.user,
            db_password=self.password,
            position_attribute="position",
            node_attrs=node_attrs,
            edge_attrs=edge_attrs,
            mode=mode,
        )

    def _stored(self) -> PgSQLGraphDatabase | None:
        try:
            return self.open("r+")
        except RuntimeError as e:
            # A fresh database has no schema/metadata yet, so open('r+') (a read mode)
            # raises "metadata does not exist". There is nothing to drop, so this is a
            # successful no-op -- a drop must NEVER bring a database into existence
            # (DB.init() is the only creator). Re-raise anything else so real failures
            # (e.g. a broken connection) aren't silently swallowed.
            if "metadata does not exist" in str(e):
                return None
            raise

    def drop(self) -> None:
        """Empty the database: every table is dropped and created again, which
        opening it with mode ``"w"`` does. A database that was never created is
        left alone."""
        if self._stored() is not None:
            self.open("w")


class CSR(DB):
    """
    A graph in memory-mapped CSR arrays under a directory
    (:class:`funlib.persistence.graphs.CSRGraphDataBase`).

    Workers append what they write to their own files and never contend. The
    arrays readers use are rebuilt when a task ends, so a task always writes
    through its bulk path, and what a task wrote cannot be read back until
    that task has finished. Reads cost the same whatever the size of the
    graph. Existing nodes and edges take new attribute values; rows are not
    updated one at a time.

    **Parts and their files.** A CSR graph is files, and every file belongs
    to exactly one part (:class:`GraphPart`), so each part has `paths` and
    `bytes`. funlib.persistence says which file belongs to which part
    (:meth:`funlib.persistence.graphs.CSRGraphDataBase.part_paths`); volara
    asks it and keeps no copy of the layout. In short: ``nodes`` holds the
    ids, the positions and the graph's own metadata; ``edges`` holds the
    adjacency; each attribute is one array of its own, in the graph or, for a
    node attribute of `extra_fields`, in its directory.

    Once a task has finished writing, the parts are every file of the graph:
    ``nodes()``, ``edges()``, ``node_attr(a)`` for every node attribute and
    ``edge_attr(a)`` for every edge attribute sum to `bytes` of the whole
    database, each file once. The graph stores an array for every attribute
    it declares, written or not, and empty edge arrays before any edge is
    written. Writes that are not merged yet (while a task runs, or after one
    was killed) belong to no part: `pending_paths` lists them, and `bytes` of
    the whole database counts those in the graph's directory.

    `paths` and `bytes` of the whole database are the directory `path`. The
    directories of `extra_fields` are not included, as `drop` leaves them
    alone: each attribute they hold is a ``node_attr`` part.

    **Dropping one attribute** (``node_attr(a).drop()``,
    ``edge_attr(a).drop()``) leaves the nodes, the edges and every other
    attribute. An attribute the graph stores is blanked, not removed: its
    array is written again with every value missing (NaN, or 0 for an integer
    or a bool) and keeps its size, so its `bytes` stay what they were. That
    rewrite is a rebuild of the graph's arrays, with the cost of the one that
    ends a task. A node attribute in a directory of `extra_fields` is really
    removed, array and declaration; the last attribute of a directory leaves
    it empty. Its `bytes` are then ``0``.
    """

    db_type: Literal["csr"] = "csr"
    """
    A literal used for pydantic serialization and deserialization of
    DB Union types.
    """
    path: PydanticUPath
    """
    The directory of the database. The arrays are memory-mapped, so a URL
    here is cast to a local path under :func:`volara.paths.get_remote_root`
    with a warning (see :func:`volara.paths.local_path`).
    """
    cell_size: float | list[float] = 3000.0
    """
    Edge length of the grid cells nodes are sorted by, in world units. Pick
    it a few times smaller than the blocks that will be read.
    """

    extra_fields: list[PydanticUPath] | None = None
    """
    One directory, or a list of several, of node attributes kept outside the graph's
    own directory (the ``extra_fields`` of
    :class:`funlib.persistence.graphs.CSRGraphDataBase`): where a model's
    per-node output, such as an embedding, is written without changing the
    graph. Every attribute the directories hold is read like a stored one,
    with the type its directory records. Opened with ``"r+"``, the first write
    of a new name creates the attribute from the array written, and the graph
    itself is read-only: only extra attributes are written through such a
    handle. The directories belong to a graph that exists, so ``"w"`` is
    refused. Local paths only, as for `path`.
    """

    bulk_only: ClassVar[bool] = True

    defer_finalize: bool = False
    """
    When ``True``, blockwise tasks that write to this database leave their
    unmerged segments on disk instead of calling ``finalize()`` when the
    driver-side task context exits. Run :class:`~volara.blockwise.FinalizeGraph`
    afterward to merge all pending segments (optionally bounded by a
    ``memory_budget`` in a worker process).
    """

    @field_validator("extra_fields", mode="before")
    @classmethod
    def _one_directory_or_several(cls, value: Any) -> Any:
        if value is None or isinstance(value, list | tuple):
            return value
        return [value]

    @property
    def local(self) -> Path:
        """The local directory behind `path`."""
        return local_path(self.path, what="CSR graph databases")

    @property
    def local_extra_fields(self) -> list[Path]:
        """The local directories behind `extra_fields`."""
        return [
            local_path(folder, what="CSR extra fields")
            for folder in self.extra_fields or []
        ]

    @property
    def id(self) -> str:
        return self.local.stem

    def _provider(
        self, mode: str = "r", extra_fields: bool = False
    ) -> CSRGraphDataBase | None:
        """The store as it is on disk, with whatever attributes it holds, or
        ``None`` when there is none. With ``extra_fields``, opened with the
        directories of `extra_fields`: to read, those that hold an attribute."""
        if not CSRGraphDataBase.is_database(self.local):
            return None
        extra = self.local_extra_fields if extra_fields else []
        if mode == "r":
            extra = [
                folder
                for folder in extra
                if CSRGraphDataBase.stored_extra_fields(folder)
            ]
        return CSRGraphDataBase(self.local, mode=mode, extra_fields=extra or None)

    def _stored(self) -> CSRGraphDataBase | None:
        """The graph is read-only through a descriptor with `extra_fields`,
        as through funlib.persistence's handle: dropping its edges or an
        attribute it stores raises ``GraphIsReadOnly`` and removes nothing."""
        return self._provider("r+", extra_fields=True)

    def open(self, mode="r") -> CSRGraphDataBase:
        """
        Open the database. ``"w"`` creates it with volara's default attributes
        and the ones configured here. A read mode opens whatever is stored:
        the attributes configured here must be in the store, the default ones
        (``size``, ``filtered``, ``distance``) need not be, so a store that
        volara did not write opens too. With `extra_fields`, a configured
        node attribute the graph does not store names an extra attribute.
        """
        node_attrs, edge_attrs = self.graph_attrs
        stored = self._provider() if mode != "w" else None
        if stored is not None:
            asked_nodes = self.node_attrs or {}
            asked_edges = self.edge_attrs or {}
            node_attrs = {
                name: attr_type
                for name, attr_type in node_attrs.items()
                if name in asked_nodes or name in stored.node_attrs
            }
            edge_attrs = {
                name: attr_type
                for name, attr_type in edge_attrs.items()
                if name in asked_edges or name in stored.edge_attrs
            }
        if mode == "w" and not self.local.parent.exists():
            self.local.parent.mkdir(parents=True)
        return CSRGraphDataBase(
            self.local,
            position_attribute="position",
            node_attrs=node_attrs,
            edge_attrs=edge_attrs,
            mode=mode,
            cell_size=self.cell_size,
            extra_fields=self.local_extra_fields or None,
        )

    @property
    def key(self) -> tuple[str, ...]:
        return (self.db_type, str(self.local))

    @property
    def paths(self) -> list[UPath]:
        """The directory `path`. Directories of `extra_fields` are not included."""
        return [to_upath(self.local)]

    def part_paths(self, part: PartName, name: str | None = None) -> list[UPath]:
        """
        The files of one part that exist now, as
        :meth:`funlib.persistence.graphs.CSRGraphDataBase.part_paths` names
        them. Empty when nothing is stored for it: no graph, an attribute the
        graph does not hold, an attribute of `extra_fields` that was not
        written.
        """
        stored = self._provider(extra_fields=True)
        if stored is None or (part, name) not in stored.parts():
            return []
        return [to_upath(file) for file in stored.part_paths(part, name)]

    @property
    def pending_paths(self) -> list[UPath]:
        """
        The writes no task end has merged into the arrays yet, in the graph's
        directory and in the directories of `extra_fields`
        (:meth:`funlib.persistence.graphs.CSRGraphDataBase.pending_paths`).
        They hold nodes or edges with several attributes together, so they
        belong to no part. Empty once the task that wrote them has finished.
        """
        stored = self._provider(extra_fields=True)
        if stored is None:
            return []
        return [to_upath(file) for file in stored.pending_paths()]

    def drop(self) -> None:
        """Remove the graph. Directories of `extra_fields` are left alone."""
        rm(to_upath(self.local))
