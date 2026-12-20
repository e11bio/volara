from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Literal

import daisy
from funlib.geometry import Coordinate, Roi

from ..dbs import CSR
from .blockwise import BlockwiseTask


class FinalizeGraph(BlockwiseTask):
    """
    Merge all unfinalized CSR segments on disk into finalized CSR arrays.

    Intended to run after tasks writing to a :class:`~volara.dbs.CSR` graph
    configured with ``defer_finalize=True``, optionally executing in a worker
    with an explicit ``memory_budget`` so the driver never loads the graph.
    """

    task_type: Literal["finalize_graph"] = "finalize_graph"

    db: CSR
    """
    The CSR database whose pending segments will be finalized.
    """
    memory_budget: int | None = None
    """
    Optional memory budget in bytes passed to
    :meth:`funlib.persistence.graphs.CSRGraphDataBase.finalize`. ``None`` uses
    the in-memory finalize path; a positive integer runs the out-of-core merge.
    """

    fit: Literal["shrink"] = "shrink"
    read_write_conflict: Literal[False] = False
    block_timeout: float = 24 * 60 * 60
    """
    Single-block finalization on large graphs can run for hours, exceeding
    daisy's 600s default per-block timeout. Override with a smaller value for
    small graphs if faster reclaim of a stuck worker is desired.
    """

    @property
    def task_name(self) -> str:
        return f"{self.db.id}-{self.task_type}"

    @property
    def write_roi(self) -> Roi:
        return Roi((0,), (1,))

    @property
    def write_size(self) -> Coordinate:
        return Coordinate(1)

    @property
    def context_size(self) -> Coordinate:
        return Coordinate(0)

    @contextmanager
    def process_block_func(
        self,
    ) -> Generator[Callable[[daisy.Block], None], None, None]:
        provider = self.db._provider("r+", extra_fields=False)
        if provider is None:
            raise RuntimeError(
                f"CSR database does not exist or is uninitialized at {self.db.local}"
            )

        def process_block(block: daisy.Block) -> None:
            provider.finalize(memory_budget=self.memory_budget)

        try:
            yield process_block
        finally:
            provider.close()
