"""``kyber``: approximation of Linux Kyber (token-based latency targeting).

Requests go to one of three domains: ``read``, ``sync_write`` and ``other``.
Block traces do not record the sync flag, so writes of at most
``sync_write_max_bytes`` (default 16 KiB) are treated as sync writes and larger
writes as ``other`` — an approximation, documented as such.

Each domain has a token depth. Dispatch is deficit round-robin across
domains with the depths as quanta (FIFO inside a domain), so a domain's depth
sets its share of dispatches. Every ``window_ms`` the P90 of *total* latency
(queue wait + service; the simulated device has no internal queue, so device
latency alone would not react to throttling) is compared with the targets:

* read P90 above ``read_target_ms``  → halve the sync_write and other depths;
* sync_write P90 above ``write_target_ms`` → halve the other depth;
* otherwise every depth grows by one step back towards its initial value.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from critiq.sim.schedulers.base import Scheduler

READ, SYNC_WRITE, OTHER = 0, 1, 2
N_DOMAINS = 3


class KyberScheduler(Scheduler):
    """Token-throttled, latency-targeting multi-domain scheduler."""

    name = "kyber"

    def __init__(
        self,
        read_target_ms: float = 2.0,
        write_target_ms: float = 10.0,
        initial_depths: tuple[int, int, int] = (256, 128, 64),
        window_ms: float = 100.0,
        sync_write_max_bytes: int = 16384,
    ) -> None:
        super().__init__()
        self.targets_us = (read_target_ms * 1000.0, write_target_ms * 1000.0)
        self.max_depth = list(initial_depths)
        self.depth = list(initial_depths)
        self.window_us = window_ms * 1000.0
        self.sync_max = sync_write_max_bytes
        self.qs: list[deque[int]] = [deque() for _ in range(N_DOMAINS)]
        self.deficit = [0.0] * N_DOMAINS
        self.cur = 0
        self.n = 0
        self.lat: list[list[float]] = [[] for _ in range(N_DOMAINS)]
        self.window_end: float | None = None

    def domain(self, rid: int) -> int:
        assert self.e is not None
        if int(self.e.op[rid]) == 0:
            return READ
        return SYNC_WRITE if int(self.e.size[rid]) <= self.sync_max else OTHER

    def add(self, rid: int, now: float) -> None:
        self.qs[self.domain(rid)].append(rid)
        self.n += 1
        if self.window_end is None:
            self.window_end = now + self.window_us

    def pop(self, now: float) -> int:
        if self.n == 0:
            return -1
        for _ in range(2 * N_DOMAINS + 1):
            q = self.qs[self.cur]
            if q and self.deficit[self.cur] >= 1.0:
                self.deficit[self.cur] -= 1.0
                self.n -= 1
                return q.popleft()
            if not q:
                self.deficit[self.cur] = 0.0
            self.cur = (self.cur + 1) % N_DOMAINS
            if self.qs[self.cur]:
                self.deficit[self.cur] += float(self.depth[self.cur])
        # unreachable in practice (a non-empty queue always receives a quantum >= 1)
        for d, q in enumerate(self.qs):
            if q:
                self.n -= 1
                self.cur = d
                return q.popleft()
        return -1

    def on_complete(self, rid: int, now: float) -> None:
        assert self.e is not None
        self.lat[self.domain(rid)].append(now - float(self.e.ts[rid]))
        if self.window_end is not None and now >= self.window_end:
            self._adjust()
            self.window_end = now + self.window_us

    def _adjust(self) -> None:
        p90 = [float(np.percentile(x, 90)) if x else 0.0 for x in self.lat]
        if self.lat[READ] and p90[READ] > self.targets_us[0]:
            self.depth[SYNC_WRITE] = max(1, self.depth[SYNC_WRITE] // 2)
            self.depth[OTHER] = max(1, self.depth[OTHER] // 2)
        elif self.lat[SYNC_WRITE] and p90[SYNC_WRITE] > self.targets_us[1]:
            self.depth[OTHER] = max(1, self.depth[OTHER] // 2)
        else:
            for d in range(N_DOMAINS):
                step = max(1, self.max_depth[d] // 8)
                self.depth[d] = min(self.max_depth[d], self.depth[d] + step)
        self.lat = [[] for _ in range(N_DOMAINS)]

    def __len__(self) -> int:
        return self.n
