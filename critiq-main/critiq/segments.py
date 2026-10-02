"""Building the trace segments experiments run on (spec Section 15.1).

* :func:`seeded_segment` — a ``segment_s`` window inside a split period, its
  start drawn from the seed (the seed is what varies between repeated runs).
  ``pick="busy"`` draws it from the busiest windows of the period instead: a
  prioritiser only has something to do while requests are competing.
* :func:`first_seconds` — the first N seconds of a period (cold start).
* :func:`filter_actors` — keep only some actors (homogeneous / all-critical).
* :func:`splice` — overlay another segment's requests from time ``at_s`` on
  (sudden workload shift).
* :func:`merge` — put several traces' actors on one device (complex mix).

All results are :class:`~critiq.traces.Trace` objects rebased to start at 0
with dense actor ids, ready for :func:`critiq.pipeline.run_critiq`.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from critiq.config import Config
from critiq.traces import Trace, load_trace, processed_dir, split_bounds_us


def _seed_for(seed: int, *parts: str) -> int:
    return seed + int(hashlib.sha256("/".join(parts).encode()).hexdigest()[:8], 16)


def _rebuild(events: pd.DataFrame, dataset: str, name: str, meta: dict, t0_us: int) -> Trace:
    ev = events.sort_values("ts_us", kind="stable").reset_index(drop=True).copy()
    ev["ts_us"] = ev["ts_us"] - t0_us
    ev["actor_key"] = ev["actor_key"].astype(str)
    keys = pd.unique(ev["actor_key"])
    remap = {k: i for i, k in enumerate(keys)}
    ev["actor_id"] = ev["actor_key"].map(remap).astype(np.int32)
    amap = pd.DataFrame({"actor_id": np.arange(len(keys), dtype=np.int32), "actor_key": keys})
    m = dict(meta)
    m["base_ts_us_abs"] = int(meta.get("base_ts_us_abs", 0)) + t0_us
    m["duration_s"] = float(ev["ts_us"].max()) / 1e6 if len(ev) else 0.0
    return Trace(dataset, name, ev, amap, m)


def period_bounds(cfg: Config, dataset: str, name: str, period: str) -> tuple[int, int]:
    meta = load_trace(cfg, dataset, name, 0, 1).meta
    return split_bounds_us(cfg, int(meta["duration_s"] * 1e6), dataset, name)[period]


def load_profile(cfg: Config, dataset: str, name: str, bin_s: float) -> np.ndarray:
    """Requests per ``bin_s`` window over the whole trace (cached next to the trace)."""
    d = processed_dir(cfg, dataset)
    cache = d / f"{name}_load_{int(bin_s)}s.npy"
    src = d / f"{name}.parquet"
    if cache.is_file() and cache.stat().st_mtime >= src.stat().st_mtime:
        return np.load(cache)
    ts = pq.read_table(src, columns=["ts_us"])["ts_us"].to_numpy()
    counts = np.bincount((ts // int(bin_s * 1e6)).astype(np.int64))
    np.save(cache, counts)
    return counts


def busy_starts(cfg: Config, dataset: str, name: str, period: str, segment_s: float, fraction: float) -> np.ndarray:
    """Start times (µs) of the busiest ``fraction`` of the ``segment_s`` windows lying inside ``period``."""
    lo, hi = period_bounds(cfg, dataset, name, period)
    seg = int(segment_s * 1e6)
    counts = load_profile(cfg, dataset, name, segment_s)
    bins = np.arange(-(-lo // seg), min(hi // seg, len(counts)), dtype=np.int64)  # int64: bin * seg exceeds int32
    if not len(bins):
        return np.empty(0, dtype=np.int64)
    k = max(1, int(np.ceil(len(bins) * fraction)))
    top = bins[np.argsort(-counts[bins], kind="stable")[:k]]
    starts = np.sort(top) * seg
    assert starts.min() >= lo and starts.max() + seg <= hi, "busy window outside the period"
    return starts


def seeded_segment(cfg: Config, dataset: str, name: str, period: str, segment_s: float, seed: int,
                   pick: str = "random", busy_fraction: float = 0.1) -> Trace:
    """A ``segment_s`` window inside ``period``, start chosen by ``seed`` (whole period if shorter).

    ``pick="random"``: anywhere in the period. ``pick="busy"``: one of the busiest
    ``busy_fraction`` of the period's windows (by request count); consecutive seeds
    get different windows.
    """
    lo, hi = period_bounds(cfg, dataset, name, period)
    seg = int(segment_s * 1e6)
    starts = busy_starts(cfg, dataset, name, period, segment_s, busy_fraction) if pick == "busy" else None
    if pick not in ("random", "busy"):
        raise ValueError(f"pick must be random|busy, got {pick!r}")
    if hi - lo <= seg:
        t0, t1 = lo, hi
    elif starts is not None and len(starts):
        order = np.random.default_rng(_seed_for(0, dataset, name, period, "busy")).permutation(starts)
        t0 = int(order[seed % len(order)])
        t1 = t0 + seg
    else:
        rng = np.random.default_rng(_seed_for(seed, dataset, name, period))
        t0 = int(rng.integers(lo, hi - seg))
        t1 = t0 + seg
    tr = load_trace(cfg, dataset, name, t0, t1)
    return _rebuild(tr.events, dataset, f"{name}@{t0 / 1e6:.0f}s", tr.meta, t0)


def first_seconds(cfg: Config, dataset: str, name: str, period: str, seconds: float) -> Trace:
    lo, hi = period_bounds(cfg, dataset, name, period)
    t1 = min(hi, lo + int(seconds * 1e6))
    tr = load_trace(cfg, dataset, name, lo, t1)
    return _rebuild(tr.events, dataset, f"{name}@start{seconds:g}s", tr.meta, lo)


def filter_actors(tr: Trace, keep_keys: list[str], suffix: str) -> Trace:
    ev = tr.events[tr.events["actor_key"].isin(keep_keys)]
    return _rebuild(ev, tr.dataset, f"{tr.name}{suffix}", tr.meta, 0)


def busiest_actor(tr: Trace) -> str:
    return str(tr.events["actor_key"].value_counts().index[0])


def actors_with_class(tr: Trace, tags: np.ndarray, cls: int, min_share: float = 0.8) -> list[str]:
    """Actors whose requests carry class ``cls`` at least ``min_share`` of the time."""
    df = pd.DataFrame({"k": tr.events["actor_key"].to_numpy(), "c": tags})
    share = df.assign(hit=df["c"] == cls).groupby("k")["hit"].mean()
    return sorted(share[share >= min_share].index.tolist())


def splice(base: Trace, extra: Trace, at_s: float, suffix: str = "+shift") -> Trace:
    """Overlay ``extra``'s requests (shifted to start at ``at_s``) onto ``base``; actor keys kept distinct."""
    add = extra.events.copy()
    add["ts_us"] = add["ts_us"] - add["ts_us"].min() + int(at_s * 1e6)
    add["actor_key"] = "shift:" + add["actor_key"].astype(str)
    ev = pd.concat([base.events, add], ignore_index=True)
    return _rebuild(ev, base.dataset, f"{base.name}{suffix}", base.meta, 0)


def merge(traces: list[Trace], name: str) -> Trace:
    """All requests of ``traces`` on one device; each trace starts at 0; offsets separated by trace.

    The merged device gets the disks of all its parts (``spindles`` add up).
    """
    parts, span = [], 0
    for tr in traces:
        ev = tr.events.copy()
        ev["ts_us"] = ev["ts_us"] - ev["ts_us"].min()
        ev["actor_key"] = tr.name + ":" + ev["actor_key"].astype(str)
        ev["offset_bytes"] = ev["offset_bytes"] + span
        if len(ev):
            span = int((ev["offset_bytes"] + ev["size_bytes"]).max()) + 1
        parts.append(ev)
    meta = {"timestamp_epoch": "unknown", "base_ts_us_abs": 0, "spindles": sum(tr.spindles for tr in traces)}
    return _rebuild(pd.concat(parts, ignore_index=True), traces[0].dataset, name, meta, 0)
