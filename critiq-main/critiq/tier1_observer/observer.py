"""Tier 1 Observer and offline feature extraction (spec Sections 7, 10.3, 10.4).

The same :class:`Observer` code runs at runtime (inside the pipeline) and
offline (building training data), so training and runtime features match.

Offline:

* :func:`extract_actor_features` (Phase 4) — replay with ``sim.scheduler`` at default priorities, 12 features
  per eligible actor per cycle → ``data/features/<ds>/<trace>_actor.parquet``.
* :func:`extract_system_stats` (Phase 7, needs the RF) — the same replay,
  tagging each request with its actor's stabilized class held when it arrived;
  60 statistics per active cycle plus the VAE auxiliary target
  ``log1p(P99 latency in ms of requests arriving in the next cycle)``
  → ``<trace>_system.parquet``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import ACTOR_FEATURES, SYSTEM_STATS
from critiq.labeling.aux_targets import next_cycle_p99_log
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.runner import build_engine
from critiq.tier1_observer.actor_features import compute_actor_features
from critiq.tier1_observer.system_stats import compute_system_stats, window_full
from critiq.tier1_observer.tokens import table_tokens, window_tokens
from critiq.tier1_observer.windows import RequestIndex
from critiq.traces import Trace, is_holdout, list_traces, load_trace, split_of_cycles

logger = logging.getLogger(__name__)

FILETIME_TO_UNIX_US = 11_644_473_600 * 1_000_000


def time_of_day_fn(meta: dict[str, Any]) -> Callable[[float], float]:
    """Map rebased ``ts_us`` to fraction of the UTC day; constant 0 if the epoch is unknown."""
    epoch = str(meta.get("timestamp_epoch", ""))
    base = int(meta.get("base_ts_us_abs", 0))
    if epoch.startswith("windows_filetime"):
        unix0 = base - FILETIME_TO_UNIX_US
    elif epoch.startswith("unix"):  # Alibaba: expected Unix µs (flagged unverified in meta)
        unix0 = base
    else:
        return lambda t: 0.0

    def tod(t_us: float) -> float:
        s = (unix0 + t_us) / 1e6
        return (s % 86400.0) / 86400.0

    # sanity: a plausible calendar date, otherwise treat the epoch as unknown
    try:
        year = datetime.fromtimestamp(unix0 / 1e6, tz=timezone.utc).year
    except (OverflowError, OSError, ValueError):
        return lambda t: 0.0
    return tod if 1990 <= year <= 2100 else (lambda t: 0.0)


class Observer:
    """Computes Tier 1 features from an engine replaying ``req``."""

    def __init__(self, cfg: Config, req: RequestArrays, n_actors: int, meta: dict[str, Any], engine: Engine) -> None:
        f = cfg.features
        self.idx = RequestIndex.build(req, n_actors)
        self.engine = engine
        self.window_s = float(f.actor_window_s)
        self.min_requests = int(f.min_requests_per_actor)
        self.seq_history = int(f.seq_history)
        self.small_write = int(f.small_write_bytes)
        self.windows = tuple(int(w) for w in f.system_windows)
        self.bins = tuple(int(b) for b in f.size_hist_bins_log2)
        self.tod = time_of_day_fn(meta)
        self.floor = 0

    @property
    def n_seen(self) -> int:
        """Requests that have arrived so far."""
        return self.engine.i

    def actor_features(self, t_end_us: float) -> tuple[np.ndarray, np.ndarray]:
        return compute_actor_features(
            self.idx, self.engine.i, t_end_us, self.engine.outstanding_actor, self.window_s,
            self.min_requests, self.seq_history, self.small_write, self.tod,
        )

    def actor_tokens(self, t_end_us: float, actor_ids: np.ndarray) -> np.ndarray:
        """Request-token sequences ``(k, SEQ_LEN, 4)`` of ``actor_ids`` (Trace Transformer input)."""
        return window_tokens(self.idx, self.engine.i, t_end_us, self.window_s, actor_ids)

    def system_stats(self, t_end_us: float) -> np.ndarray:
        return compute_system_stats(
            self.idx, self.engine.i, t_end_us, self.engine.qd, self.engine.cls, self.windows, self.bins, self.floor
        )

    def ready(self) -> bool:
        """The largest window is full (Fingerprinter may run)."""
        return window_full(self.engine.i, self.floor, max(self.windows))

    def flush(self) -> None:
        """Forget requests seen so far for the system windows (after a change alarm)."""
        self.floor = self.engine.i

    def window_empty(self, t_end_us: float) -> bool:
        i = self.engine.i
        return i == 0 or float(self.idx.req.ts[i - 1]) < t_end_us - self.window_s * 1e6


def tokens_fn(cfg: Config, trace: Trace) -> Callable[[pd.DataFrame], np.ndarray]:
    """Function giving the token sequences of actor-table rows (``t_end_us``, ``actor_id``) of ``trace``."""
    idx = RequestIndex.build(RequestArrays.from_frame(trace.events), trace.n_actors)
    window_s = float(cfg.features.actor_window_s)

    def fn(rows: pd.DataFrame) -> np.ndarray:
        return table_tokens(idx, rows["t_end_us"].to_numpy(), rows["actor_id"].to_numpy(), window_s)

    return fn


def _next_cycle(obs: Observer, c: int, cyc: int) -> int:
    """Next cycle to evaluate: jump over idle stretches where nothing can change."""
    i = obs.engine.i
    if i >= obs.engine.n:
        return c + 1
    if obs.window_empty((c + 1) * cyc):
        return max(c + 1, int(obs.idx.req.ts[i]) // cyc)
    return c + 1


def _n_cycles(req: RequestArrays, cyc: int, window_s: float) -> int:
    if not len(req):
        return 0
    return int(req.ts[-1]) // cyc + 1 + math.ceil(window_s * 1e6 / cyc)


def extract_actor_features(cfg: Config, trace: Trace, max_cycles: int | None = None) -> pd.DataFrame:
    """Phase 4: per-actor features for every cycle of ``trace`` (replay at default priorities)."""
    req = RequestArrays.from_frame(trace.events)
    cyc = int(cfg.cycle_ms * 1000)
    eng = build_engine(cfg, req, str(cfg.sim.scheduler), trace.n_actors, trace.span_bytes, trace.spindles)
    obs = Observer(cfg, req, trace.n_actors, trace.meta, eng)
    n_cyc = _n_cycles(req, cyc, obs.window_s)
    if max_cycles:
        n_cyc = min(n_cyc, max_cycles)
    cyc_parts, id_parts, feat_parts = [], [], []
    c = 0
    while c < n_cyc:
        t_end = (c + 1) * cyc
        eng.advance_to(t_end)
        ids, feats = obs.actor_features(t_end)
        if len(ids):
            cyc_parts.append(np.full(len(ids), c, dtype=np.int64))
            id_parts.append(ids)
            feat_parts.append(feats)
        c = _next_cycle(obs, c, cyc)
    cols = list(ACTOR_FEATURES)
    if not id_parts:
        return pd.DataFrame(columns=["cycle_idx", "t_end_us", "actor_id", "actor_key", *cols, "split"])
    cycles = np.concatenate(cyc_parts)
    df = pd.DataFrame(np.vstack(feat_parts), columns=cols)
    df.insert(0, "cycle_idx", cycles)
    df.insert(1, "t_end_us", (cycles + 1) * cyc)
    df.insert(2, "actor_id", np.concatenate(id_parts))
    keys = trace.actor_map.set_index("actor_id")["actor_key"]
    df.insert(3, "actor_key", df["actor_id"].map(keys).astype(str))
    df["split"] = split_of_cycles(cfg, cycles, trace.duration_us, trace.dataset, trace.name)
    df["is_holdout"] = is_holdout(cfg, trace.dataset, trace.name)
    df["dataset"] = trace.dataset
    df["trace_name"] = trace.name
    return df


def extract_system_stats(
    cfg: Config, trace: Trace, stabilized: pd.DataFrame, clf_revision: str, max_cycles: int | None = None
) -> pd.DataFrame:
    """Phase 7: 60 system statistics (with class mix) + aux target per active cycle.

    Args:
        stabilized: rows ``(cycle_idx, actor_id, stab_class)`` — the stabilized
            Tier-2 class of each actor at the end of each cycle, produced by the
            RF + stabilizer over the Phase 4 actor features.
        clf_revision: model-repo commit of the RF used (recorded in every row).
    """
    req = RequestArrays.from_frame(trace.events)
    cyc = int(cfg.cycle_ms * 1000)
    eng = build_engine(cfg, req, str(cfg.sim.scheduler), trace.n_actors, trace.span_bytes, trace.spindles)
    obs = Observer(cfg, req, trace.n_actors, trace.meta, eng)
    n_cyc = _n_cycles(req, cyc, obs.window_s)
    if max_cycles:
        n_cyc = min(n_cyc, max_cycles)
    # rows of ``stabilized`` per cycle as array slices (a dict of per-cycle frames would cost GBs)
    st = stabilized.sort_values("cycle_idx", kind="stable")
    s_cycle = st["cycle_idx"].to_numpy(np.int64)
    s_actor = st["actor_id"].to_numpy(np.int64)
    s_class = st["stab_class"].to_numpy(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(s_cycle)) + 1] if len(s_cycle) else np.empty(0, np.int64)
    ends = np.r_[starts[1:], len(s_cycle)] if len(s_cycle) else np.empty(0, np.int64)
    span = {int(s_cycle[lo]): (int(lo), int(hi)) for lo, hi in zip(starts, ends, strict=True)}
    del st
    rows_c, rows_s, rows_seen, rows_full = [], [], [], []
    largest = max(obs.windows)
    c = 0
    prev_i = 0
    while c < n_cyc:
        t_end = (c + 1) * cyc
        eng.advance_to(t_end)
        if eng.i > prev_i:  # at least one arrival in this cycle
            rows_c.append(c)
            rows_s.append(obs.system_stats(t_end))
            rows_seen.append(eng.i)
            rows_full.append(window_full(eng.i, obs.floor, largest))
        prev_i = eng.i
        lo_c, hi_c = span.get(c, (0, 0))
        for j in range(lo_c, hi_c):
            eng.set_class(int(s_actor[j]), int(s_class[j]))
        c = _next_cycle(obs, c, cyc)  # skipped cycles contain no arrivals
    eng.run()
    cols = list(SYSTEM_STATS)
    if not rows_c:
        return pd.DataFrame(columns=["cycle_idx", "t_end_us", *cols, "aux_target"])
    cycles = np.asarray(rows_c, dtype=np.int64)
    df = pd.DataFrame(np.vstack(rows_s), columns=cols)
    df.insert(0, "cycle_idx", cycles)
    df.insert(1, "t_end_us", (cycles + 1) * cyc)
    df.insert(2, "n_seen", np.asarray(rows_seen, dtype=np.int64))
    df.insert(3, "window_full", np.asarray(rows_full, dtype=bool))
    df["aux_target"] = next_cycle_p99_log(req.ts, eng.latency_us(), cyc, cycles)
    df["split"] = split_of_cycles(cfg, cycles, trace.duration_us, trace.dataset, trace.name)
    df["is_holdout"] = is_holdout(cfg, trace.dataset, trace.name)
    df["dataset"] = trace.dataset
    df["trace_name"] = trace.name
    df["clf_revision"] = clf_revision
    return df


def features_dir(cfg: Config, dataset: str) -> Path:
    return cfg.resolve_path("features") / dataset


def write_actor_features(
    cfg: Config, dataset: str, traces: list[str] | None = None, max_cycles: int | None = None
) -> list[Path]:
    """Extract and write ``<trace>_actor.parquet`` for each parsed trace of ``dataset``."""
    names = traces or list_traces(cfg, dataset)
    if not names:
        raise FileNotFoundError(f"no parsed {dataset} traces; run `critiq parse --dataset {dataset}` first")
    out_dir = features_dir(cfg, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        tr = load_trace(cfg, dataset, name)
        df = extract_actor_features(cfg, tr, max_cycles)
        p = out_dir / f"{name}_actor.parquet"
        df.to_parquet(p, index=False)
        logger.info("%s/%s: %d actor-feature rows over %d cycles", dataset, name, len(df), df["cycle_idx"].nunique())
        paths.append(p)
    return paths
