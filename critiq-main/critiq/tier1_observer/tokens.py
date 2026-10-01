"""Request tokens for the Trace Transformer (Tier 2 classifier input).

Every request becomes four small integers (definition and vocabulary in
``feature_spec``): operation, size bucket, offset-jump bucket relative to the
same actor's previous request, and the time gap since that request.

The classifier reads, for an eligible actor at a cycle end, the actor's last
``SEQ_LEN`` requests **inside the actor window** (the same window the 12
features use), left-padded with the pad id when the window holds fewer.

:func:`window_tokens` builds these at runtime (one cycle); :func:`table_tokens`
builds them for many rows of an actor-feature table at once. Both read the same
per-request token array, so training data and runtime input are identical.
"""

from __future__ import annotations

import math

import numpy as np

from critiq.inference.contract import feature_spec as fs
from critiq.tier1_observer.windows import RequestIndex

N_FIELDS = len(fs.TOKEN_FIELDS)
PAD_ROW = np.asarray(fs.TOKEN_PAD, dtype=np.int8)


def request_tokens(idx: RequestIndex) -> np.ndarray:
    """Token ids of every request of the stream, shape ``(n, 4)`` int8 (cached on ``idx``)."""
    if idx.tokens is not None:
        return idx.tokens
    req = idx.req
    n = len(req)
    tok = np.zeros((n, N_FIELDS), dtype=np.int8)
    tok[:, 0] = req.op
    size = np.maximum(req.size, 1)
    tok[:, 1] = np.clip(np.floor(np.log2(size)).astype(np.int64), fs.SIZE_LOG2_MIN, fs.SIZE_LOG2_MAX) \
        - fs.SIZE_LOG2_MIN
    hp = idx.has_prev
    n_buckets = len(fs.JUMP_EDGES_LOG2) + 1
    edges = np.power(2.0, np.asarray(fs.JUMP_EDGES_LOG2, dtype=np.float64))
    jump = idx.jump[hp]
    bucket = np.searchsorted(edges, np.abs(jump).astype(np.float64), side="left")
    tok[hp, 2] = np.where(jump == 0, 1, 2 + bucket + np.where(jump < 0, n_buckets, 0))
    gap_edges = np.asarray(fs.GAP_EDGES_US, dtype=np.float64)
    tok[hp, 3] = 1 + np.searchsorted(gap_edges, idx.gap_prev[hp], side="right")
    idx.tokens = tok
    return tok


def _gather(tok: np.ndarray, pos: np.ndarray, start: np.ndarray, end: np.ndarray, seq_len: int) -> np.ndarray:
    """For each row, the last ``seq_len`` of ``pos[start:end]`` as tokens, left-padded."""
    k = len(start)
    out = np.empty((k, seq_len, N_FIELDS), dtype=np.int8)
    out[:] = PAD_ROW
    if not k or not len(pos):
        return out
    cols = end[:, None] - seq_len + np.arange(seq_len)[None, :]
    valid = cols >= start[:, None]
    out[valid] = tok[pos[np.where(valid, cols, 0)[valid]]]
    return out


def window_tokens(idx: RequestIndex, hi: int, t_end_us: float, window_s: float, actor_ids: np.ndarray,
                  seq_len: int = fs.SEQ_LEN) -> np.ndarray:
    """Token sequences ``(k, seq_len, 4)`` for ``actor_ids`` at one cycle end.

    Args:
        hi: number of requests that arrived before ``t_end_us``.
    """
    tok = request_tokens(idx)
    lo = int(np.searchsorted(idx.req.ts[:hi], math.ceil(t_end_us - window_s * 1e6), side="left"))
    out = np.empty((len(actor_ids), seq_len, N_FIELDS), dtype=np.int8)
    for j, a in enumerate(actor_ids):
        pos = idx.actor_pos[int(a)]
        start = np.asarray([np.searchsorted(pos, lo, side="left")])
        end = np.asarray([np.searchsorted(pos, hi, side="left")])
        out[j] = _gather(tok, pos, start, end, seq_len)[0]
    return out


def table_tokens(idx: RequestIndex, t_end_us: np.ndarray, actor_id: np.ndarray, window_s: float,
                 seq_len: int = fs.SEQ_LEN) -> np.ndarray:
    """Token sequences ``(rows, seq_len, 4)`` for rows ``(t_end_us, actor_id)`` of an actor table."""
    tok = request_tokens(idx)
    t_end = np.asarray(t_end_us, dtype=np.int64)
    actor = np.asarray(actor_id, dtype=np.int64)
    hi = np.searchsorted(idx.req.ts, t_end, side="left")
    lo = np.searchsorted(idx.req.ts, t_end - int(round(window_s * 1e6)), side="left")
    out = np.empty((len(t_end), seq_len, N_FIELDS), dtype=np.int8)
    for a in np.unique(actor):
        m = np.flatnonzero(actor == a)
        pos = idx.actor_pos[int(a)]
        out[m] = _gather(tok, pos, np.searchsorted(pos, lo[m], side="left"),
                         np.searchsorted(pos, hi[m], side="left"), seq_len)
    return out
