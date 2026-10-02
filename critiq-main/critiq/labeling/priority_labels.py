"""Priority labels for the policy MLP by counterfactual simulation (spec Section 10.5).

Requires the trained classifier (classes come from :func:`classify_actor_table`).

For sampled ``(cycle, actor)`` pairs from the train/val periods of FIU and MSR:

1. Replay the trace with ``sim.scheduler``, every actor at ``class_map[stabilized class]``
   (the CLASS-ONLY policy). At the end of the sampled cycle, snapshot the simulator.
2. For each ``p`` in P0..P3, give the target actor ``p`` (others unchanged) and
   simulate ``horizon_cycles`` ahead; also simulate a reference with **all**
   actors at P2. Requests arriving inside the horizon are followed until they
   finish (up to ``DRAIN_CYCLES`` extra cycles).
3. ``cost(p) = Σ_c w_c · slowdown_c(p) + starvation_penalty · share(wait > max_wait_ms)``,
   over the classes ``c`` present among horizon requests (by class tag at arrival), where
   ``slowdown_c = P99_c(p) / P99_c(all-P2)``. Classes listed in ``cost.tolerant_classes``
   (maintenance, system: background work) are *delay-tolerant*: their slowdown counts as 1
   up to ``cost.tolerant_slowdown`` and as ``slowdown / tolerant_slowdown`` beyond it. They
   are still protected by the starvation penalty. Without this, a large relative slowdown of
   background I/O outweighs any gain for latency-critical I/O and the cheapest policy is to
   never prioritise at all.
4. Label = the priority the class map gives the actor's stabilized class (what it has in
   the replay) unless another priority lowers the cost by more than ``cost.min_gain``; among
   equally good alternatives the less aggressive (higher-numbered) one wins. So the policy
   learns the class map plus the situations where departing from it clearly pays. In most
   sampled cycles the disk is not contended and every priority costs the same (``tie``).

Each row also stores the per-class slowdowns and the starved share of every branch, so
labels can be re-derived for a different cost setting without simulating again
(:func:`relabel`).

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


N_CLS = len(CLASSES)
DEFAULT_PRIORITY = 2


def branch_outcome(eng: Engine, lo: int, hi: int, max_wait_us: float) -> tuple[dict[int, float], float]:
    """Per-class P99 latency (µs) and starved share of the requests ``[lo, hi)`` in the current engine state."""
    lat = eng.finish_us[lo:hi] - eng.ts[lo:hi]
    wait = eng.start_us[lo:hi] - eng.ts[lo:hi]
    cls = eng.cls[lo:hi]
    p99: dict[int, float] = {}
    for c in range(N_CLS):
        m = (cls == c) & np.isfinite(lat)
        if m.any():
            p99[c] = float(np.percentile(lat[m], 99))
    finite = np.isfinite(wait)
    starved = float((wait[finite] > max_wait_us).sum() + (~finite).sum()) / max(hi - lo, 1)
    return p99, starved


def slowdowns(p99: dict[int, float], ref_p99: dict[int, float]) -> np.ndarray:
    """``P99_c / P99_c(reference)`` per class (NaN where the class is absent from either)."""
    out = np.full(N_CLS, np.nan)
    for c, v in p99.items():
        if c in ref_p99:
            out[c] = v / max(ref_p99[c], 1.0)
    return out


def cost_of(slow: np.ndarray, starved: np.ndarray | float, cost_cfg: Any) -> np.ndarray:
    """Cost from per-class slowdowns ``(..., 5)`` and starved share ``(...)`` (see module doc)."""
    w = np.asarray([float(cost_cfg.class_weights[c]) for c in range(N_CLS)])
    tol = float(cost_cfg.get("tolerant_slowdown", 1.0))
    s = np.asarray(slow, dtype=np.float64).copy()
    for c in cost_cfg.get("tolerant_classes", []) or []:
        s[..., int(c)] = np.where(np.isnan(s[..., int(c)]), np.nan, np.maximum(s[..., int(c)] / tol, 1.0))
    return np.nansum(s * w, axis=-1) + float(cost_cfg.starvation_penalty) * np.asarray(starved, dtype=np.float64)


def map_priority(stab_class: Any, class_map: Any) -> np.ndarray:
    """Priority the class map gives each stabilized class (the default P2 for an unknown class)."""
    table = {int(k): int(v) for k, v in dict(class_map).items()}
    return np.asarray([table.get(int(s), DEFAULT_PRIORITY) for s in np.atleast_1d(stab_class)], dtype=np.int64)


def choose_label(costs: np.ndarray, min_gain: float, default: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labels and tie flags from costs ``(n, 4)`` and each row's ``default`` priority.

    The default (the class map's priority) stays unless the best priority beats
    it by more than ``min_gain``; then the less aggressive of the best priorities
    wins. ``tie`` marks rows where every priority costs the same.
    """
    costs = np.atleast_2d(np.asarray(costs, dtype=np.float64))
    default = np.asarray(default, dtype=np.int64)
    best = costs.min(axis=1, keepdims=True)
    tied = np.isclose(costs, best, rtol=TIE_RTOL, atol=1e-12)
    act = costs[np.arange(len(costs)), default] - best[:, 0] > max(float(min_gain), 0.0)
    least_aggressive = costs.shape[1] - 1 - np.argmax(tied[:, ::-1], axis=1)
    return np.where(act, least_aggressive, default).astype(np.int64), tied.all(axis=1)


def relabel(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Recompute ``cost_p*``, ``label`` and ``tie`` of a label table from its stored branch outcomes."""
    out = df.copy()
    costs = np.stack([
        cost_of(out[[f"slow_p{p}_c{c}" for c in range(N_CLS)]].to_numpy(np.float64),
                out[f"starved_p{p}"].to_numpy(np.float64), cfg.cost) for p in range(4)], axis=1)
    for p in range(4):
        out[f"cost_p{p}"] = costs[:, p]
    default = map_priority(out["stab_class"].to_numpy(), cfg.class_map)
    out["map_priority"] = default
    out["label"], out["tie"] = choose_label(costs, float(cfg.cost.get("min_gain", 0.0)), default)
    return out


def relabel_saved(cfg: Config) -> dict[str, Any]:
    """Re-derive the saved priority labels for the current ``cost`` / ``class_map`` settings (no simulation)."""
    out_dir = cfg.resolve_path("labels")
    path = out_dir / "priority_labels.parquet"
    df = relabel(pd.read_parquet(path), cfg)
    df.to_parquet(path, index=False)
    for part in sorted((out_dir / "parts").glob("*.parquet")):
        relabel(pd.read_parquet(part), cfg).to_parquet(part, index=False)
    report = label_report(df)
    write_json(report, out_dir / "priority_label_report.json")
    return report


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
    min_gain = float(cfg.cost.get("min_gain", 0.0))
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
        ref, _ = branch_outcome(eng, lo, hi, max_wait_us)
        info = {int(c_actor[j]): j for j in range(lo_c, hi_c)}
        for a in targets[c]:
            slow, starved = np.empty((4, N_CLS)), np.empty(4)
            for p in range(4):
                _run_branch(eng, snap, {a: p}, t_end, t_end + H * cyc, cyc, lo, hi)
                p99, starved[p] = branch_outcome(eng, lo, hi, max_wait_us)
                slow[p] = slowdowns(p99, ref)
            costs = cost_of(slow, starved, cfg.cost)
            j = info.get(a)
            default = class_map[int(c_stab[j])] if j is not None else DEFAULT_PRIORITY
            label, tie = choose_label(costs[None, :], min_gain, np.asarray([default]))
            row: dict[str, Any] = {
                "dataset": dataset, "trace_name": name, "cycle_idx": c, "actor_id": a,
                "split": sys_by_cycle.at[c, "split"],
                "clf_class": int(c_raw[j]) if j is not None else -1,
                "clf_confidence": float(c_conf[j]) if j is not None else 0.0,
                "stab_class": int(c_stab[j]) if j is not None else -1,
                **{f"cost_p{p}": float(costs[p]) for p in range(4)},
                "label": int(label[0]), "tie": bool(tie[0]), "map_priority": int(default),
                "n_horizon_requests": hi - lo,
                "clf_revision": clf_revision,
                **{f"slow_p{p}_c{c}": float(slow[p, c]) for p in range(4) for c in range(N_CLS)},
                **{f"starved_p{p}": float(starved[p]) for p in range(4)},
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
    """Label distribution, how often the priority matters, and the distribution per actor class."""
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
        "departs_from_class_map_rate": float((df["label"] != df["map_priority"]).mean())
        if "map_priority" in df else float("nan"),
        "by_clf_class": {k: {f"P{int(p)}": float(v) for p, v in d.items()} for k, d in by_cls.items()},
        "per_trace": df.groupby(["dataset", "trace_name"]).size().rename("n").reset_index().to_dict("records"),
    }
