"""Priority labels for the policy MLP by counterfactual simulation (spec Section 10.5).

Requires the trained classifier (classes come from :func:`classify_actor_table`).

For sampled ``(cycle, actor)`` pairs from the train/val periods of FIU and MSR:

1. Replay the trace with ``sim.scheduler``, every actor at ``class_map[stabilized class]``
   (the CLASS-ONLY policy). At the end of the sampled cycle, snapshot the simulator.
2. For each ``p`` in P0..P3, give the target actor ``p`` (others unchanged) and
   simulate ``horizon_cycles`` ahead; also simulate a reference with **all**
   actors at P2. Requests arriving inside the horizon are followed until they
   finish (up to ``DRAIN_CYCLES`` extra cycles).
3. ``cost(p) = Σ_c w_c · P99_c(p) / P99_c(all-P2) + starvation_penalty · share(wait > max_wait_ms)``,
   over the classes ``c`` present among horizon requests (by class tag at arrival).
4. Label = argmin cost; ties go to the **less aggressive** (higher-numbered) priority.

Each label row also stores the cycle's 60 system statistics and the actor's
raw class and confidence, i.e. exactly the MLP inputs used at runtime.
Traces are processed in parallel with joblib; sampling is seeded.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from critiq.config import Config
from critiq.inference.contract import CLASSES, SYSTEM_STATS
from critiq.reporting import write_json
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.runner import build_engine
from critiq.traces import load_trace

logger = logging.getLogger(__name__)

DRAIN_CYCLES = 40
TIE_RTOL = 1e-9


def _stable_seed(seed: int, text: str) -> int:
    return seed + int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def branch_cost(
    eng: Engine, lo: int, hi: int, weights: dict[int, float], ref_p99: dict[int, float],
    penalty: float, max_wait_us: float,
) -> tuple[float, dict[int, float]]:
    """Cost of the requests ``[lo, hi)`` in the current engine state (see module doc)."""
    lat = eng.finish_us[lo:hi] - eng.ts[lo:hi]
    wait = eng.start_us[lo:hi] - eng.ts[lo:hi]
    cls = eng.cls[lo:hi]
    p99: dict[int, float] = {}
    cost = 0.0
    for c in range(len(CLASSES)):
        m = (cls == c) & np.isfinite(lat)
        if not m.any():
            continue
        p99[c] = float(np.percentile(lat[m], 99))
        if c in ref_p99:
            cost += weights[c] * p99[c] / max(ref_p99[c], 1.0)
    finite = np.isfinite(wait)
    starved = float((wait[finite] > max_wait_us).sum() + (~finite).sum()) / max(hi - lo, 1)
    return cost + penalty * starved, p99


def _run_branch(eng: Engine, snap: Any, prios: dict[int, int], t_start: int, t_horizon: int, cyc: int,
                lo: int, hi: int) -> None:
    eng.restore(snap)
    for a, p in prios.items():
        eng.set_priority(a, p)
    eng.advance_to(t_horizon)
    t = t_horizon
    for _ in range(DRAIN_CYCLES):
        if hi <= lo or np.isfinite(eng.start_us[lo:hi]).all():
            break
        t += cyc
        eng.advance_to(t)


NUMERIC_COLUMNS = ["ts_us", "actor_id", "op", "offset_bytes", "size_bytes"]
# Config sections the labels depend on (a change elsewhere keeps finished parts).
LABEL_SECTIONS = ("seed", "cycle_ms", "features", "classes", "split", "stabilizer", "sim", "devices", "cost",
                  "class_map", "feedback")


def label_trace(cfg: Config, dataset: str, name: str, classes_path: str, system_path: str,
                pairs: pd.DataFrame, clf_revision: str) -> pd.DataFrame:
    """Label the sampled ``pairs`` (cycle_idx, actor_id) of one trace. Runs in a worker process."""
    cyc = int(cfg.cycle_ms * 1000)
    H = int(cfg.cost.horizon_cycles)
    weights = {int(k): float(v) for k, v in cfg.cost.class_weights.items()}
    penalty = float(cfg.cost.starvation_penalty)
    max_wait_us = float(cfg.feedback.max_wait_ms) * 1000
    class_map = {int(k): int(v) for k, v in cfg.class_map.items()}

    targets = {int(c): g["actor_id"].astype(int).tolist() for c, g in pairs.groupby("cycle_idx")}
    last_target = max(targets) if targets else -1
    classes = pd.read_parquet(classes_path, columns=["cycle_idx", "actor_id", "clf_class", "clf_confidence",
                                                     "stab_class"])
    classes = classes[classes["cycle_idx"] <= last_target]
    c_cycle = classes["cycle_idx"].to_numpy(np.int64)
    c_actor = classes["actor_id"].to_numpy(np.int64)
    c_stab = classes["stab_class"].to_numpy(np.int64)
    c_raw = classes["clf_class"].to_numpy(np.int64)
    c_conf = classes["clf_confidence"].to_numpy(np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(c_cycle)) + 1] if len(c_cycle) else np.empty(0, np.int64)
    ends = np.r_[starts[1:], len(c_cycle)] if len(c_cycle) else np.empty(0, np.int64)
    span = {int(c_cycle[lo]): (int(lo), int(hi)) for lo, hi in zip(starts, ends, strict=True)}
    system = pd.read_parquet(system_path, columns=["cycle_idx", "split", *SYSTEM_STATS])
    sys_by_cycle = system[system["cycle_idx"].isin(list(targets))].set_index("cycle_idx")
    del system, classes

    tr = load_trace(cfg, dataset, name, columns=NUMERIC_COLUMNS)
    req = RequestArrays.from_frame(tr.events)
    eng = build_engine(cfg, req, str(cfg.sim.scheduler), tr.n_actors, tr.span_bytes, tr.spindles)
    tr.events = tr.events.iloc[:0]  # the engine holds the arrays; drop the frame
    rows: list[dict[str, Any]] = []

    for c in sorted(set(span) | set(targets)):
        t_end = (c + 1) * cyc
        eng.advance_to(t_end)
        lo_c, hi_c = span.get(c, (0, 0))
        for j in range(lo_c, hi_c):
            eng.set_class(int(c_actor[j]), int(c_stab[j]))
            eng.set_priority(int(c_actor[j]), class_map[int(c_stab[j])])
        if c not in targets or c not in sys_by_cycle.index:
            continue
        snap = eng.snapshot()
        lo = int(np.searchsorted(req.ts, t_end, side="left"))
        hi = int(np.searchsorted(req.ts, t_end + H * cyc, side="left"))
        all_p2 = {a: 2 for a in range(tr.n_actors)}
        _run_branch(eng, snap, all_p2, t_end, t_end + H * cyc, cyc, lo, hi)
        _, ref = branch_cost(eng, lo, hi, weights, {}, penalty, max_wait_us)
        info = {int(c_actor[j]): j for j in range(lo_c, hi_c)}
        for a in targets[c]:
            costs = []
            for p in range(4):
                _run_branch(eng, snap, {a: p}, t_end, t_end + H * cyc, cyc, lo, hi)
                costs.append(branch_cost(eng, lo, hi, weights, ref, penalty, max_wait_us)[0])
            costs_arr = np.asarray(costs)
            best = float(costs_arr.min())
            tied = np.flatnonzero(np.isclose(costs_arr, best, rtol=TIE_RTOL, atol=1e-12))
            j = info.get(a)
            row: dict[str, Any] = {
                "dataset": dataset, "trace_name": name, "cycle_idx": c, "actor_id": a,
                "split": sys_by_cycle.at[c, "split"],
                "clf_class": int(c_raw[j]) if j is not None else -1,
                "clf_confidence": float(c_conf[j]) if j is not None else 0.0,
                "stab_class": int(c_stab[j]) if j is not None else -1,
                **{f"cost_p{p}": costs[p] for p in range(4)},
                "label": int(tied.max()), "tie": bool(len(tied) > 1), "n_horizon_requests": hi - lo,
                "clf_revision": clf_revision,
            }
            row.update({s: float(sys_by_cycle.at[c, s]) for s in SYSTEM_STATS})
            rows.append(row)
        eng.restore(snap)
    logger.info("%s/%s: %d priority labels", dataset, name, len(rows))
    return pd.DataFrame(rows)


def sample_pairs(cfg: Config, tables: dict[tuple[str, str], tuple[str, str]]) -> dict:
    """Allocate ``cost.label_pairs`` over traces in proportion to eligible pairs; seeded.

    ``tables`` maps ``(dataset, trace)`` to the paths of its class table and system table.
    """
    eligible: dict[tuple[str, str], pd.DataFrame] = {}
    for key, (classes_path, system_path) in tables.items():
        system = pd.read_parquet(system_path, columns=["cycle_idx", "window_full", "split"])
        classes = pd.read_parquet(classes_path, columns=["cycle_idx", "actor_id"])
        ok_cycles = system.loc[system["window_full"] & system["split"].isin(["train", "val"]), "cycle_idx"]
        e = classes.loc[classes["cycle_idx"].isin(ok_cycles), ["cycle_idx", "actor_id"]]
        if len(e):
            eligible[key] = e.reset_index(drop=True)
    total = sum(len(e) for e in eligible.values())
    want = int(cfg.cost.label_pairs)
    out = {}
    for key, e in eligible.items():
        n = min(len(e), int(round(want * len(e) / total))) if total else 0
        rng = np.random.default_rng(_stable_seed(int(cfg.seed), "/".join(key)))
        idx = np.sort(rng.choice(len(e), size=n, replace=False)) if n else np.empty(0, int)
        out[key] = e.iloc[idx].reset_index(drop=True)
    return out


def _label_part(cfg: Config, dataset: str, name: str, classes_path: str, system_path: str,
                pairs: pd.DataFrame, clf_revision: str) -> str:
    """Label one trace unless an up-to-date part file exists; returns the part path."""
    parts = cfg.resolve_path("labels") / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    out, tag = parts / f"{dataset}__{name}.parquet", parts / f"{dataset}__{name}.json"
    stamp = {"clf_revision": clf_revision, "config_hash": cfg.hash_of(*LABEL_SECTIONS), "n_pairs": int(len(pairs)),
             "pairs_hash": hashlib.sha256(pairs.to_csv(index=False).encode()).hexdigest()[:16]}
    if out.is_file() and tag.is_file() and json.loads(tag.read_text(encoding="utf-8")) == stamp:
        logger.info("%s/%s: priority labels up to date", dataset, name)
        return str(out)
    df = label_trace(cfg, dataset, name, classes_path, system_path, pairs, clf_revision)
    df.to_parquet(out, index=False)
    write_json(stamp, tag)
    return str(out)


def build_priority_labels(
    cfg: Config, tables: dict[tuple[str, str], tuple[str, str]], clf_revision: str, n_jobs: int = -1,
) -> pd.DataFrame:
    """Label sampled pairs across traces; writes ``priority_labels.parquet`` and a report.

    Traces are labelled in parallel (at most ``labeling.parallel_label_traces`` at
    once: each worker holds a whole trace). A trace already labelled with the same
    classifier revision, config and sampled pairs is not redone.
    """
    pairs = sample_pairs(cfg, tables)
    jobs = [
        delayed(_label_part)(cfg, ds, name, tables[(ds, name)][0], tables[(ds, name)][1], p, clf_revision)
        for (ds, name), p in pairs.items() if len(p)
    ]
    cap = int(cfg.labeling.get("parallel_label_traces", 2))
    workers = 1 if n_jobs == 1 else max(1, min(cap, len(jobs) or 1, n_jobs if n_jobs > 0 else cap))
    paths = Parallel(n_jobs=workers)(jobs) if jobs else []
    parts = [pd.read_parquet(p) for p in paths]
    parts = [x for x in parts if len(x)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out_dir = cfg.resolve_path("labels")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "priority_labels.parquet", index=False)
    report = label_report(df)
    write_json(report, out_dir / "priority_label_report.json")
    return df


def label_report(df: pd.DataFrame) -> dict[str, Any]:
    """Label distribution, tie rate, and distribution per actor class."""
    if df.empty:
        return {"n": 0}
    dist = df["label"].value_counts(normalize=True).sort_index()
    by_cls = {
        CLASSES[int(c)] if c >= 0 else "unknown": g["label"].value_counts(normalize=True).sort_index().to_dict()
        for c, g in df.groupby("clf_class")
    }
    return {
        "n": len(df),
        "label_distribution": {f"P{int(k)}": float(v) for k, v in dist.items()},
        "tie_rate": float(df["tie"].mean()),
        "by_clf_class": {k: {f"P{int(p)}": float(v) for p, v in d.items()} for k, d in by_cls.items()},
        "per_trace": df.groupby(["dataset", "trace_name"]).size().rename("n").reset_index().to_dict("records"),
    }
