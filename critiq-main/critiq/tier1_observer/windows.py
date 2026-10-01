"""Per-trace request index used by the Observer.

Precomputes, once per replayed request stream, the per-request quantities the
Tier 1 features need so every cycle is a handful of array slices:

* ``seq_flag``  — request starts where the same actor's previous request ended;
* ``has_prev``  — the actor had an earlier request;
* ``gap_prev``  — µs since the same actor's previous request (NaN if none);
* ``jump``      — bytes from the end of the same actor's previous request to this
  request's start (0 = sequential; 0 if none);
* ``sys_gap``   — µs since the previous request of any actor (NaN for the first);
* ``span_seen`` — largest ``offset + size`` seen so far (device span observed);
* ``actor_pos`` — each actor's request indices, in time order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from critiq.sim.engine import RequestArrays


@dataclass
class RequestIndex:
    """Derived per-request arrays; see module docstring."""

    req: RequestArrays
    seq_flag: np.ndarray
    has_prev: np.ndarray
    gap_prev: np.ndarray
    sys_gap: np.ndarray
    span_seen: np.ndarray
    actor_pos: list[np.ndarray]
    jump: np.ndarray
    tokens: np.ndarray | None = field(default=None, repr=False)  # filled by tokens.request_tokens

    @classmethod
    def build(cls, req: RequestArrays, n_actors: int) -> RequestIndex:
        n = len(req)
        ts = req.ts.astype(np.int64)
        end = req.offset + req.size
        order = np.lexsort((np.arange(n), req.actor))  # by actor, then time
        a_sorted = req.actor[order]
        same = np.zeros(n, dtype=bool)
        if n > 1:
            same[1:] = a_sorted[1:] == a_sorted[:-1]
        prev_idx = np.full(n, -1, dtype=np.int64)
        prev_idx[order[1:][same[1:]]] = order[:-1][same[1:]]
        has_prev = prev_idx >= 0
        seq_flag = np.zeros(n, dtype=bool)
        gap_prev = np.full(n, np.nan)
        pi = prev_idx[has_prev]
        seq_flag[has_prev] = req.offset[has_prev] == end[pi]
        gap_prev[has_prev] = ts[has_prev] - ts[pi]
        jump = np.zeros(n, dtype=np.int64)
        jump[has_prev] = req.offset[has_prev] - end[pi]
        sys_gap = np.full(n, np.nan)
        if n > 1:
            sys_gap[1:] = np.diff(ts)
        span_seen = np.maximum.accumulate(end) if n else end
        bounds = np.searchsorted(a_sorted, np.arange(n_actors + 1))
        actor_pos = [order[bounds[a]:bounds[a + 1]] for a in range(n_actors)]
        return cls(req, seq_flag, has_prev, gap_prev, sys_gap, span_seen, actor_pos, jump)
