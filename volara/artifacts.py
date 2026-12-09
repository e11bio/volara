"""What a task writes, and how many bytes of it are stored.

An *artifact* is a descriptor of something stored: a whole array
(:class:`~volara.datasets.Dataset`), a look up table (:class:`~volara.lut.LUT`),
a graph database (:class:`~volara.dbs.DB`), or a part of a graph
(:class:`~volara.dbs.GraphPart`: its nodes, its edges, one node attribute, one
edge attribute). Several tasks write into one graph, so a task names the parts
it writes rather than the graph.

:attr:`BlockwiseTask.artifacts <volara.blockwise.BlockwiseTask.artifacts>` is
the list of what a task writes. Its ``drop`` removes exactly those, and the
bytes it wrote are the sum of ``bytes`` over them, measured at any time after
it ran: nothing is recorded between tasks.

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
        """The files and directories this artifact is stored in, existing or
        not. ``None`` when it has no path of its own: a PostgreSQL database, a
        part of an SQL database (a table or a column, not a file), an array
        served by cloud-volume."""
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


def unique(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """``artifacts`` in order, each :attr:`~Artifact.key` once."""
    seen: dict[tuple[str, ...], Artifact] = {}
    for artifact in artifacts:
        seen.setdefault(artifact.key, artifact)
    return list(seen.values())


def drop_all(artifacts: Iterable[Artifact]) -> None:
    """Drop every artifact. Dropping the nodes of a graph removes the graph
    (see :meth:`volara.dbs.GraphPart.drop`), so another part of a graph whose
    nodes are in the list is not dropped on its own first."""
    from .dbs import GraphPart

    artifacts = list(artifacts)
    whole = {
        artifact.db.key
        for artifact in artifacts
        if isinstance(artifact, GraphPart) and artifact.part == "nodes"
    }
    for artifact in artifacts:
        if (
            isinstance(artifact, GraphPart)
            and artifact.part != "nodes"
            and artifact.db.key in whole
        ):
            continue
        artifact.drop()
