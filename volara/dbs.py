import json
import re
import shutil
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
from .paths import PydanticUPath, local_path, to_upath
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

    @abstractmethod
    def drop(self) -> None:
        """
        Drop all nodes (supervoxels), edges, and metadata
        """
        pass

    @abstractmethod
    def drop_edges(self) -> None:
        """
        Drop all edges between nodes (supervoxels) leaving the nodes and metadata
        in tact.
        """
        pass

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
        The files and directories the whole database is stored in, existing or
        not, or ``None`` (the default) for a database that is not stored on a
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

    def nodes(self, attrs: Sequence[str] | None = None) -> "GraphPart":
        """
        The nodes of this graph, together with the node attributes ``attrs``:
        what a task that creates nodes writes. ``None`` names every node
        attribute this descriptor declares (`graph_attrs`), which is what
        creating a node stores: a value, or a missing one, for each.
        """
        if attrs is None:
            attrs = list(self.graph_attrs[0])
        return GraphPart(db=self, part="nodes", attrs=tuple(attrs))

    def edges(self, attrs: Sequence[str] | None = None) -> "GraphPart":
        """
        The edges of this graph, together with the edge attributes ``attrs``:
        what a task that creates edges writes. ``None`` names every edge
        attribute this descriptor declares (`graph_attrs`).
        """
        if attrs is None:
            attrs = list(self.graph_attrs[1])
        return GraphPart(db=self, part="edges", attrs=tuple(attrs))

    def node_attr(self, name: str) -> "GraphPart":
        """
        One node attribute of this graph: what a task writes that adds an
        attribute to nodes another task created.
        """
        return GraphPart(db=self, part="node_attr", attrs=(name,))

    def edge_attr(self, name: str) -> "GraphPart":
        """
        One edge attribute of this graph: what a task writes that adds an
        attribute to edges another task created.
        """
        return GraphPart(db=self, part="edge_attr", attrs=(name,))

    def _part_paths(self, part: PartName, attrs: tuple[str, ...]) -> list[UPath] | None:
        """
        The paths of one part. ``None`` here: in an SQL database a part is a
        table or a column and has no file of its own.
        """
        return None

    def _drop_attr(self, part: PartName, name: str) -> None:
        """
        Remove one node or edge attribute, leaving the nodes, the edges and
        every other attribute. In an SQL database that is clearing the
        attribute's column(s) of the nodes or edges table.
        funlib.persistence offers no call that does it, so this raises rather
        than remove more or less than was asked.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot drop the {part.replace('_', ' ')} "
            f"{name!r} alone: funlib.persistence has no call that removes one "
            "attribute of a graph"
        )


class GraphPart(StrictBaseModel):
    """
    A part of a graph database: its nodes, its edges, one node attribute or
    one edge attribute. Made by :meth:`DB.nodes`, :meth:`DB.edges`,
    :meth:`DB.node_attr` and :meth:`DB.edge_attr`.

    Several tasks write into one graph: one creates the nodes, another adds
    edges, a third may add a single attribute. Each names the part it writes
    as an artifact (see :mod:`volara.artifacts`), so that dropping the task
    removes that part alone and `bytes` measures that part alone.

    Parts of a :class:`CSR` graph are arrays on disk and have `paths` and
    `bytes`. Parts of an SQL database are tables and columns: `paths` and
    `bytes` are ``None``.
    """

    db: DB
    """
    The graph this is a part of.
    """
    part: PartName
    attrs: tuple[str, ...] = ()
    """
    For ``"nodes"`` and ``"edges"``, the attributes written together with
    them. For ``"node_attr"`` and ``"edge_attr"``, the one attribute.
    """

    @property
    def key(self) -> tuple[str, ...]:
        """The key of `db`, the part and its attributes."""
        return (*self.db.key, self.part, *sorted(self.attrs))

    @property
    def paths(self) -> list[UPath] | None:
        """
        The files of this part, or ``None`` in a database where a part has no
        file of its own. See :class:`CSR` for which files belong to which part.
        """
        return self.db._part_paths(self.part, self.attrs)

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
        Remove this part and nothing else.

        - ``"edges"``: every edge and edge attribute; the nodes stay.
        - ``"node_attr"``, ``"edge_attr"``: that attribute; nodes, edges and
          the other attributes stay. Today this removes a node attribute that
          is alone in a directory of ``extra_fields`` of a :class:`CSR` graph,
          and raises ``NotImplementedError`` for an attribute stored anywhere
          else, without removing anything: funlib.persistence has no call
          that removes one attribute of a graph.
        - ``"nodes"``: the whole database, as :meth:`DB.drop`. Edges and
          attributes are stored against the nodes (by row in :class:`CSR`, by
          id in SQL) and mean nothing without them.
        """
        if self.part == "nodes":
            self.db.drop()
        elif self.part == "edges":
            self.db.drop_edges()
        else:
            self.db._drop_attr(self.part, self.attrs[0])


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
        The database file, the ``-wal`` and ``-shm`` files SQLite keeps beside
        it, and the ``<name>-meta.json`` file of its metadata. `bytes` is
        their total size; a part of the database has none (see
        :class:`GraphPart`).
        """
        local = self.local
        return [
            to_upath(local),
            to_upath(local.with_name(f"{local.name}-wal")),
            to_upath(local.with_name(f"{local.name}-shm")),
            to_upath(local.parent / f"{self.id}-meta.json"),
        ]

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
        if self.local.exists():
            self.local.unlink()
        meta_path = self.local.parent / f"{self.id}-meta.json"
        if meta_path.exists():
            meta_path.unlink()

    def drop_edges(self) -> None:
        try:
            db = self.open("r+")
            db._drop_edges()
            db._create_tables()
        except RuntimeError:
            pass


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

    def drop(self) -> None:
        try:
            db = self.open("r+")
        except RuntimeError as e:
            # A fresh database has no schema/metadata yet, so open('r+') (a read mode)
            # raises "metadata does not exist". There is nothing to drop, so this is a
            # successful no-op -- drop() must NEVER bring a database into existence
            # (DB.init() is the only creator). Re-raise anything else so real failures
            # (e.g. a broken connection) aren't silently swallowed.
            if "metadata does not exist" in str(e):
                return
            raise
        db._drop_tables()
        db._create_tables()

    def drop_edges(self) -> None:
        try:
            db = self.open("r+")
        except RuntimeError as e:
            # Fresh DB (no schema): nothing to drop, no-op. See drop() -- must not create.
            if "metadata does not exist" in str(e):
                return
            raise
        db._drop_edges()
        db._create_tables()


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

    **Parts and their files.** Nodes, edges and every attribute are separate
    arrays in the ``arrays-*`` directory of `path`, so each part
    (:class:`GraphPart`) has `paths` and `bytes`:

    - ``nodes(attrs)``: ``meta.json``, ``finalize.lock``, the arrays ``ids``,
      ``cell_keys`` and ``cell_start``, and ``node_<a>`` for each of ``attrs``.
    - ``edges(attrs)``: the arrays ``indptr`` and ``nbr``, and ``edge_<a>``
      for each of ``attrs``.
    - ``node_attr(a)``: the array ``node_<a>`` when the graph stores the
      attribute. When a directory of `extra_fields` holds it: that whole
      directory if the attribute is the only one in it, else the attribute's
      array in it (the directory's own ``meta.json`` then belongs to no part).
    - ``edge_attr(a)``: the array ``edge_<a>``.

    The nodes with every node attribute and the edges with every edge
    attribute are all the files of a graph once a task has finished writing.
    The graph stores an array for every attribute it declares, written or
    not, and an empty set of edge arrays before any edge is written. Writes
    that are not merged yet (``segments/``, while a task runs) belong to no
    part; `bytes` of the whole database counts them.

    `paths` and `bytes` of the whole database are the directory `path`. The
    directories of `extra_fields` are not included, as `drop` leaves them
    alone: each attribute they hold is a ``node_attr`` part.

    Dropping a ``node_attr`` part that is alone in its `extra_fields`
    directory removes that directory and leaves the graph untouched. An
    attribute the graph itself stores, or one that shares its directory with
    others, cannot be removed alone yet: that means rewriting metadata that
    funlib.persistence owns, and it has no call for it. Dropping such a part
    raises ``NotImplementedError`` and removes nothing.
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

    def _stored(self) -> dict | None:
        """The metadata of the store on disk, or None if there is none."""
        meta = self.local / "meta.json"
        return json.loads(meta.read_text()) if meta.exists() else None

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
        stored = self._stored() if mode != "w" else None
        if stored is not None:
            asked_nodes = self.node_attrs or {}
            asked_edges = self.edge_attrs or {}
            node_attrs = {
                name: attr_type
                for name, attr_type in node_attrs.items()
                if name in asked_nodes or name in stored["node_attrs"]
            }
            edge_attrs = {
                name: attr_type
                for name, attr_type in edge_attrs.items()
                if name in asked_edges or name in stored["edge_attrs"]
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

    def _arrays(self, names: Sequence[str]) -> list[Path]:
        """The files of the named arrays. funlib.persistence writes the
        arrays of a graph as ``<path>/arrays-<x>/<name>.npy`` and has no call
        that says so; this is the one place volara repeats that layout."""
        return [
            file
            for folder in sorted(self.local.glob("arrays-*"))
            for file in (folder / f"{name}.npy" for name in names)
            if file.exists()
        ]

    def _extra_attr(self, name: str) -> list[tuple[Path, bool]]:
        """Each directory of `extra_fields` that holds the node attribute
        ``name``, and whether it is the only attribute there."""
        return [
            (folder, len(held) == 1)
            for folder in self.local_extra_fields
            if name in (held := CSRGraphDataBase.stored_extra_fields(folder))
        ]

    def _part_paths(self, part: PartName, attrs: tuple[str, ...]) -> list[UPath]:
        if part == "nodes":
            files = [
                file
                for file in (self.local / "meta.json", self.local / "finalize.lock")
                if file.exists()
            ]
            files += self._arrays(
                ["ids", "cell_keys", "cell_start", *(f"node_{a}" for a in attrs)]
            )
        elif part == "edges":
            files = self._arrays(["indptr", "nbr", *(f"edge_{a}" for a in attrs)])
        elif part == "edge_attr":
            files = self._arrays([f"edge_{attrs[0]}"])
        else:
            (name,) = attrs
            files = self._arrays([f"node_{name}"])
            # the array of an extra attribute is node_<name>-<12 hex digits>.npy
            array = re.compile(rf"node_{re.escape(name)}-[0-9a-f]{{12}}\.npy")
            for folder, alone in self._extra_attr(name):
                if alone:
                    files.append(folder)
                else:
                    files += sorted(
                        f for f in folder.iterdir() if array.fullmatch(f.name)
                    )
        return [to_upath(file) for file in files]

    def _drop_attr(self, part: PartName, name: str) -> None:
        """Remove one attribute where that is removing a directory of
        `extra_fields`; nothing stored is a no-op; see the class for the rest."""
        if part == "node_attr":
            extra = self._extra_attr(name)
            stored = self._stored()
            in_graph = stored is not None and name in stored["node_attrs"]
            if not in_graph and all(alone for _, alone in extra):
                for folder, _ in extra:
                    shutil.rmtree(folder)
                return
        else:
            stored = self._stored()
            if stored is None or name not in stored["edge_attrs"]:
                return
        super()._drop_attr(part, name)

    def drop(self) -> None:
        """Remove the graph. Directories of `extra_fields` are left alone."""
        if self.local.exists():
            shutil.rmtree(self.local)

    def drop_edges(self) -> None:
        try:
            db = self.open("r+")
        except RuntimeError:
            return
        db.drop_edges()
