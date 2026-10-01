"""The 12 per-actor features (spec Section 7), computed at a cycle end.

For actors with at least ``min_requests_per_actor`` requests arriving in
``[t_end - actor_window_s, t_end)``:

====  =================  ===================================================
 #    name               definition
====  =================  ===================================================
 1    read_ratio         reads / requests
 2    mean_size_log2     log2(mean request size in bytes)
 3    size_cv            std / mean of size (population std; 0 if mean 0)
 4    seq_score          of the actor's last ``seq_history`` requests that have a
                         predecessor: fraction starting where it ended
 5    gap_mean_us        mean inter-arrival (both requests inside the window)
 6    gap_cv             std / mean of those inter-arrivals (0 if < 2 gaps)
 7    iops               requests / window seconds
 8    mbps               MB (1e6 bytes) / window seconds
 9    small_write_share  writes of <= ``small_write_bytes`` / requests
10    offset_spread      (max - min offset) / device span observed so far
11    queue_depth        the actor's outstanding requests (queued + in service) in
                         the simulator at the cycle end
12    time_of_day        seconds since midnight / 86400 (0 when the trace epoch is
                         unknown, e.g. FIU until verified)
====  =================  ===================================================
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from critiq.tier1_observer.windows import RequestIndex

N_ACTOR_FEATURES = 12


def _cv(sum_: np.ndarray, sumsq: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, sum_ / np.maximum(n, 1), 0.0)
        var = np.maximum(np.where(n > 0, sumsq / np.maximum(n, 1), 0.0) - mean**2, 0.0)
        cv = np.where(mean > 0, np.sqrt(var) / np.where(mean > 0, mean, 1.0), 0.0)
    return mean, cv


def compute_actor_features(
    idx: RequestIndex,
    hi: int,
    t_end_us: float,
    outstanding_actor: np.ndarray,
    window_s: float,
    min_requests: int,
    seq_history: int,
    small_write_bytes: int,
    time_of_day: Callable[[float], float],
) -> tuple[np.ndarray, np.ndarray]:
    """Features for eligible actors at ``t_end_us``.

    Args:
        idx: request index of the replayed stream.
        hi: number of requests that arrived before ``t_end_us``.
        outstanding_actor: per-actor outstanding requests from the engine.

    Returns:
        ``(actor_ids, features)`` with shapes ``(k,)`` and ``(k, 12)``.
    """
    req = idx.req
    window_us = window_s * 1e6
    t_lo = t_end_us - window_us
    # integer key: a float key makes numpy copy-convert the whole int64 slice every cycle (O(hi))
    lo = int(np.searchsorted(req.ts[:hi], math.ceil(t_lo), side="left"))
    if hi - lo < min_requests:
        return np.empty(0, np.int32), np.empty((0, N_ACTOR_FEATURES))

    a = req.actor[lo:hi]
    uniq, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    keep = counts >= min_requests
    if not keep.any():
        return np.empty(0, np.int32), np.empty((0, N_ACTOR_FEATURES))
    k = len(uniq)
    n = counts.astype(np.float64)
    op = req.op[lo:hi]
    size = req.size[lo:hi].astype(np.float64)
    off = req.offset[lo:hi]

    reads = np.bincount(inv, weights=(op == 0).astype(np.float64), minlength=k)
    s_sum = np.bincount(inv, weights=size, minlength=k)
    s_sq = np.bincount(inv, weights=size * size, minlength=k)
    s_mean, s_cv = _cv(s_sum, s_sq, n)
    small_w = np.bincount(inv, weights=((op == 1) & (size <= small_write_bytes)).astype(np.float64), minlength=k)

    g = idx.gap_prev[lo:hi]
    ts_w = req.ts[lo:hi].astype(np.float64)
    gv = np.isfinite(g) & (ts_w - np.nan_to_num(g) >= t_lo)
    g0 = np.where(gv, g, 0.0)
    g_n = np.bincount(inv, weights=gv.astype(np.float64), minlength=k)
    g_mean, g_cv = _cv(np.bincount(inv, weights=g0, minlength=k), np.bincount(inv, weights=g0 * g0, minlength=k), g_n)
    g_cv = np.where(g_n >= 2, g_cv, 0.0)

    off_min = np.full(k, np.iinfo(np.int64).max, dtype=np.int64)
    off_max = np.zeros(k, dtype=np.int64)
    np.minimum.at(off_min, inv, off)
    np.maximum.at(off_max, inv, off)
    span = float(max(idx.span_seen[hi - 1], 1))

    tod = float(time_of_day(t_end_us))
    feats = np.zeros((k, N_ACTOR_FEATURES))
    feats[:, 0] = reads / n
    feats[:, 1] = np.log2(np.maximum(s_mean, 1.0))
    feats[:, 2] = s_cv
    for j in np.flatnonzero(keep):
        pos = idx.actor_pos[int(uniq[j])]
        end = int(np.searchsorted(pos, hi, side="left"))
        last = pos[max(0, end - seq_history):end]
        hp = idx.has_prev[last]
        feats[j, 3] = float(idx.seq_flag[last][hp].mean()) if hp.any() else 0.0
    feats[:, 4] = g_mean
    feats[:, 5] = g_cv
    feats[:, 6] = n / window_s
    feats[:, 7] = s_sum / 1e6 / window_s
    feats[:, 8] = small_w / n
    feats[:, 9] = (off_max - off_min).astype(np.float64) / span
    feats[:, 10] = outstanding_actor[uniq]
    feats[:, 11] = tod
    return uniq[keep].astype(np.int32), feats[keep]
