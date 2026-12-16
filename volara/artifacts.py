"""What a task writes, and how many bytes of it are stored.

An *artifact* is a descriptor of something stored: a whole array
(:class:`~volara.datasets.Dataset`), a look up table (:class:`~volara.lut.LUT`),
a graph database (:class:`~volara.dbs.DB`), or a part of a graph
(:class:`~volara.dbs.GraphPart`: its nodes, its edges, one node attribute, one
edge attribute). Several tasks write into one graph, so a task names the parts
it writes rather than the graph.

:attr:`BlockwiseTask.artifacts <volara.blockwise.BlockwiseTask.artifacts>` is
the list of what a task writes. Its ``drop`` removes exactly those, and the
bytes it wrote are the sum of ``bytes`` over them (:func:`total_bytes`),
measured at any time after it ran: nothing is recorded between tasks.

**An artifact that cannot be measured has** ``bytes`` **of** ``None``, never
an estimate and never ``0``: a PostgreSQL database, an array served by
cloud-volume, and a part of an SQL graph, which is a table or a column and not
a file. ``sum(a.bytes for a in task.artifacts)`` therefore raises
``TypeError`` for a task that writes into an SQL graph; :func:`total_bytes`
returns ``None`` for it. For an SQLite graph the one size there is belongs to
the whole database, ``part.db.bytes``, shared by every task that writes into
it.

**Who owns which part of a graph.** Everything a graph stores belongs to
exactly one part, and every part to one task, so the bytes of the tasks of a
pipeline add up to what is stored with nothing counted twice:

- The task that creates the nodes owns ``nodes`` and every node attribute the
  graph declares, written or not: the graph stores a value, or a missing one,
  for each of them with every node. ``filtered``, which no task writes, is
  owned this way.
- The task that creates the edges owns ``edges`` and every edge attribute the
  graph declares, in the same way. ``distance`` is owned this way when the
  task does not write it. Dropping that task drops the edges, and with them
  every edge attribute.

This assumes one task writes the edges of a graph. Two edge-writing tasks on
one graph both report its edges, so their bytes overlap and dropping either
drops the edges of both: a known limit, to be lifted later.
``Pipeline.artifacts`` lists each part once, so the total of a pipeline
stays exact even then.

A part can also be one attribute alone (:meth:`~volara.dbs.DB.node_attr`,
:meth:`~volara.dbs.DB.edge_attr`): what a task owns that adds an attribute to
nodes or edges another task created. Dropping it leaves the graph. Until a
task creates edges, the edges of a graph have no owner; in a
:class:`~volara.dbs.CSR` graph they are empty arrays by then.

Not artifacts: temporary files a task removes before it ends, worker logs and
block tracking.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from upath import UPath

from .paths import stored_bytes


@runtime_checkable
class Artifact(Protocol):
    """Something stored that a task can name as written."""

    @property
    def key(self) -> tuple[str, ...]:
        """The location, and for a part of a graph the part. Two descriptors
        with the same key name the same stored thing."""
        ...

    @property
    def paths(self) -> list[UPath] | None:
        """The files and directories this artifact is stored in: the location
        of an array or a look up table, existing or not, and for a graph or a
        part of one the files that exist now. ``None`` when it has no path of
        its own: a PostgreSQL database, a part of an SQL database (a table or
        a column, not a file), an array served by cloud-volume."""
        ...

    @property
    def bytes(self) -> int | None:
        """The bytes stored under :attr:`paths` now, through the fsspec
        filesystem of each path. ``0`` when nothing is stored. ``None`` when
        :attr:`paths` is ``None``: the size is not available, and no estimate
        is given in its place."""
        ...

    def drop(self) -> None:
        """Remove what is stored. Nothing stored is a no-op."""
        ...


def bytes_of(paths: Iterable[UPath] | None) -> int | None:
    """The bytes stored under ``paths`` now; ``None`` for ``None``."""
    if paths is None:
        return None
    return sum(stored_bytes(path) for path in paths)


def total_bytes(artifacts: Iterable[Artifact]) -> int | None:
    """The bytes stored by ``artifacts`` now: the sum of their
    :attr:`~Artifact.bytes`. ``None`` when any of them cannot be measured
    (its ``bytes`` is ``None``): a sum over the others would pass for the
    total and is not given in its place."""
    total = 0
    for artifact in artifacts:
        size = artifact.bytes
        if size is None:
            return None
        total += size
    return total


def unique(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """``artifacts`` in order, each :attr:`~Artifact.key` once. A key names
    one stored thing and no two parts of a graph share a file, so the bytes
    of the result count nothing twice."""
    seen: dict[tuple[str, ...], Artifact] = {}
    for artifact in artifacts:
        seen.setdefault(artifact.key, artifact)
    return list(seen.values())


def drop_all(artifacts: Iterable[Artifact]) -> None:
    """Drop every artifact, and nothing else.

    A part that goes with another one in the list is not dropped on its own
    first (see :meth:`volara.dbs.GraphPart.drop`): dropping the nodes of a
    graph removes the graph, so no other part of that graph is dropped
    separately, and dropping the edges removes the values of every edge
    attribute, so no edge attribute of that graph is."""
    from .dbs import GraphPart

    artifacts = list(artifacts)

    def graphs(part: str) -> set[tuple[str, ...]]:
        return {
            artifact.db.key
            for artifact in artifacts
            if isinstance(artifact, GraphPart) and artifact.part == part
        }

    whole, without_edges = graphs("nodes"), graphs("edges")
    for artifact in artifacts:
        if isinstance(artifact, GraphPart) and artifact.part != "nodes":
            if artifact.db.key in whole:
                continue
            if artifact.part == "edge_attr" and artifact.db.key in without_edges:
                continue
        artifact.drop()
