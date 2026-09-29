"""Discrete-event disk simulator with a pluggable I/O scheduler (spec Section 11).

The engine replays a request stream (arrays sorted by ``ts_us``) against a
:class:`~critiq.sim.device.DeviceModel` with ``n_servers`` parallel servers.
Requests wait in a scheduler; whenever a server is idle the scheduler picks
the next request.

The engine can be stepped (:meth:`Engine.advance_to`) so the CritiQ pipeline
can change per-actor priorities every 500 ms cycle, and it supports
:meth:`Engine.snapshot` / :meth:`Engine.restore` for what-if simulation
(priority labelling).

Per-request records: ``start_us``, ``finish_us`` (NaN until dispatched),
``prio`` (actor priority at dispatch), ``cls`` (actor class tag at arrival,
-1 unknown) and ``qd`` (requests outstanding in the system at arrival).
"""

from __future__ import annotations

import copy
import heapq
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from critiq.sim.device import DeviceModel
from critiq.sim.schedulers.base import Scheduler

logger = logging.getLogger(__name__)

INF = float("inf")
DEFAULT_PRIORITY = 2


@dataclass
class RequestArrays:
    """Column arrays of a request stream, sorted by ``ts_us``."""

    ts: np.ndarray        # int64 µs
    actor: np.ndarray     # int32
    op: np.ndarray        # int8
    offset: np.ndarray    # int64
    size: np.ndarray      # int64

    def __len__(self) -> int:
        return len(self.ts)

    @classmethod
    def from_frame(cls, df: Any) -> RequestArrays:
        """Build from a DataFrame/Table with the unified event columns."""
        def col(name: str, dtype: Any) -> np.ndarray:
            return np.ascontiguousarray(np.asarray(df[name]), dtype=dtype)

        return cls(
            ts=col("ts_us", np.int64), actor=col("actor_id", np.int32), op=col("op", np.int8),
            offset=col("offset_bytes", np.int64), size=col("size_bytes", np.int64),
        )

    def slice(self, lo: int, hi: int) -> RequestArrays:
        return RequestArrays(self.ts[lo:hi], self.actor[lo:hi], self.op[lo:hi], self.offset[lo:hi], self.size[lo:hi])


@dataclass
class EngineSnapshot:
    """Opaque engine state captured by :meth:`Engine.snapshot`."""

    i: int
    now: float
    busy: list[tuple[float, int, int]]
    seq: int
    outstanding: int
    outstanding_actor: np.ndarray
    actor_prio: np.ndarray
    actor_class: np.ndarray
    scheduler: Scheduler
    device_state: Any
    pending: np.ndarray
    first_pending: int


class Engine:
    """Stepable discrete-event simulation of one device."""

    def __init__(
        self,
        req: RequestArrays,
        device: DeviceModel,
        scheduler: Scheduler,
        n_actors: int | None = None,
        default_priority: int = DEFAULT_PRIORITY,
    ) -> None:
        self.req = req
        self.ts = req.ts
        self.actor = req.actor
        self.op = req.op
        self.offset = req.offset
        self.size = req.size
        n = len(req)
        if n > 1 and (np.diff(req.ts) < 0).any():
            raise ValueError("requests must be sorted by ts_us")
        self.n = n
        self.n_actors = int(n_actors if n_actors is not None else (int(req.actor.max()) + 1 if n else 0))
        self.device = device
        self.scheduler = scheduler

        self.start_us = np.full(n, np.nan)
        self.finish_us = np.full(n, np.nan)
        self.prio = np.full(n, -1, dtype=np.int8)
        self.cls = np.full(n, -1, dtype=np.int8)
        self.qd = np.zeros(n, dtype=np.int32)

        self.actor_prio = np.full(self.n_actors, default_priority, dtype=np.int8)
        self.actor_class = np.full(self.n_actors, -1, dtype=np.int8)
        self.outstanding_actor = np.zeros(self.n_actors, dtype=np.int32)
        self.outstanding = 0

        self.i = 0
        self.max_i = 0
        self.first_pending = 0
        self.now = 0.0
        self.busy: list[tuple[float, int, int]] = []  # (finish_us, seq, rid)
        self.seq = 0
        scheduler.bind(self)

    # ----------------------------------------------------------- priorities
    def set_priority(self, actor: int, prio: int) -> None:
        """Change an actor's priority (0 = most urgent .. 3 = idle)."""
        old = int(self.actor_prio[actor])
        if old != prio:
            self.actor_prio[actor] = prio
            self.scheduler.on_priority_change(actor, old, prio, self.now)

    def set_class(self, actor: int, cls: int) -> None:
        """Set the class tag given to the actor's future arrivals."""
        self.actor_class[actor] = cls

    # ----------------------------------------------------------- main loop
    def _dispatch(self) -> None:
        while len(self.busy) < self.device.n_servers and len(self.scheduler):
            rid = self.scheduler.pop(self.now)
            if rid < 0:
                return
            svc = self.device.service_us(int(self.op[rid]), int(self.offset[rid]), int(self.size[rid]))
            self.start_us[rid] = self.now
            fin = self.now + svc
            self.finish_us[rid] = fin
            self.prio[rid] = self.actor_prio[self.actor[rid]]
            heapq.heappush(self.busy, (fin, self.seq, rid))
            self.seq += 1

    def advance_to(self, t_end: float) -> None:
        """Process all arrivals with ``ts < t_end`` and completions with ``finish < t_end``."""
        ts = self.ts
        while True:
            self._dispatch()
            t_arr = float(ts[self.i]) if self.i < self.n else INF
            t_done = self.busy[0][0] if self.busy else INF
            t = t_done if t_done <= t_arr else t_arr
            if t >= t_end:
                break
            self.now = t
            if t_done <= t_arr:
                _, _, rid = heapq.heappop(self.busy)
                a = self.actor[rid]
                self.outstanding -= 1
                self.outstanding_actor[a] -= 1
                self.scheduler.on_complete(rid, t)
            else:
                rid = self.i
                self.i += 1
                a = self.actor[rid]
                self.qd[rid] = self.outstanding
                self.cls[rid] = self.actor_class[a]
                self.outstanding += 1
                self.outstanding_actor[a] += 1
                self.scheduler.add(rid, t)
        if t_end != INF:
            self.now = max(self.now, t_end)
        self.max_i = max(self.max_i, self.i)

    def run(self) -> None:
        """Run until every request has completed."""
        self.advance_to(INF)

    @property
    def done(self) -> bool:
        return self.i >= self.n and not self.busy and not len(self.scheduler)

    def queue_depth(self) -> int:
        """Requests waiting in the scheduler (not yet dispatched)."""
        return len(self.scheduler)

    def waiting_rids(self) -> np.ndarray:
        """Ids of arrived requests that have not been dispatched yet."""
        while self.first_pending < self.i and not np.isnan(self.start_us[self.first_pending]):
            self.first_pending += 1
        lo = self.first_pending
        return lo + np.flatnonzero(np.isnan(self.start_us[lo:self.i]))

    # ------------------------------------------------------ snapshot/restore
    def snapshot(self) -> EngineSnapshot:
        """Capture enough state to replay the future differently."""
        return EngineSnapshot(
            i=self.i, now=self.now, busy=list(self.busy), seq=self.seq,
            outstanding=self.outstanding, outstanding_actor=self.outstanding_actor.copy(),
            actor_prio=self.actor_prio.copy(), actor_class=self.actor_class.copy(),
            scheduler=self.scheduler.clone(), device_state=copy.deepcopy(self.device.get_state()),
            pending=self.waiting_rids(), first_pending=self.first_pending,
        )

    def restore(self, snap: EngineSnapshot) -> None:
        """Return to ``snap``; records of requests not dispatched at the snapshot are cleared."""
        for arr in (self.start_us, self.finish_us):
            arr[snap.pending] = np.nan
            arr[snap.i:self.max_i] = np.nan
        self.prio[snap.pending] = -1
        self.prio[snap.i:self.max_i] = -1
        self.cls[snap.i:self.max_i] = -1
        self.qd[snap.i:self.max_i] = 0
        self.i = snap.i
        self.now = snap.now
        self.busy = list(snap.busy)
        self.seq = snap.seq
        self.outstanding = snap.outstanding
        self.outstanding_actor = snap.outstanding_actor.copy()
        self.actor_prio = snap.actor_prio.copy()
        self.actor_class = snap.actor_class.copy()
        self.scheduler = snap.scheduler.clone()
        self.scheduler.bind(self)
        self.device.set_state(copy.deepcopy(snap.device_state))
        self.first_pending = snap.first_pending

    # --------------------------------------------------------------- output
    def latency_us(self) -> np.ndarray:
        """Total latency (finish - arrival) per request; NaN if not finished."""
        return self.finish_us - self.ts

    def records(self) -> dict[str, np.ndarray]:
        """Per-request result columns (for request-level Parquet output)."""
        return {
            "ts_us": self.ts,
            "actor_id": self.actor,
            "op": self.op,
            "size_bytes": self.size,
            "start_us": self.start_us,
            "finish_us": self.finish_us,
            "wait_us": self.start_us - self.ts,
            "service_us": self.finish_us - self.start_us,
            "total_us": self.finish_us - self.ts,
            "priority": self.prio,
            "cls": self.cls,
            "qd_at_arrival": self.qd,
        }
