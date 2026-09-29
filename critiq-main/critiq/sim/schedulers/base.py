"""Scheduler interface used by :class:`critiq.sim.engine.Engine`.

A scheduler holds arrived-but-not-dispatched request ids. The engine calls
:meth:`add` on arrival and :meth:`pop` whenever a device server is idle. The
request columns and per-actor priorities are read from the bound engine
(``self.e.ts``, ``self.e.actor``, ``self.e.actor_prio`` ...).
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from critiq.sim.engine import Engine


class Scheduler(ABC):
    """Abstract I/O scheduler."""

    name: str = "base"

    def __init__(self) -> None:
        self.e: Engine | None = None

    def bind(self, engine: Engine) -> None:
        """Attach to an engine (called by the engine, also after restore)."""
        self.e = engine

    @abstractmethod
    def add(self, rid: int, now: float) -> None:
        """Enqueue request ``rid`` that arrived at ``now``."""

    @abstractmethod
    def pop(self, now: float) -> int:
        """Return the next request id to dispatch, or -1 if none is ready."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of queued requests."""

    def on_complete(self, rid: int, now: float) -> None:
        """Hook: request ``rid`` finished at ``now`` (default: nothing to do)."""
        return None

    def on_priority_change(self, actor: int, old: int, new: int, now: float) -> None:
        """Hook: an actor's priority changed (default: nothing to do)."""
        return None

    def clone(self) -> Scheduler:
        """Deep copy of the queue state, detached from the engine."""
        e, self.e = self.e, None
        try:
            return copy.deepcopy(self)
        finally:
            self.e = e
