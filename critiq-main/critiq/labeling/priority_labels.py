"""Priority labels for the policy MLP by counterfactual simulation (spec Section 10.5).

Requires the trained RF (classes come from :func:`classify_actor_table`).

For sampled ``(cycle, actor)`` pairs from the train/val periods of FIU and MSR:

1. Replay the trace with **BFQ**, every actor at ``rf_only_map[stabilized class]``
   (the RF-ONLY policy). At the end of the sampled cycle, snapshot the simulator.
2. For each ``p`` in P0..P3, give the target actor ``p`` (others unchanged) and
   simulate ``horizon_cycles`` ahead; also simulate a reference with **all**
   actors at P2. Requests arriving inside the horizon are followed until they
   finish (up to ``DRAIN_CYCLES`` extra cycles).
3. ``cost(p) = Σ_c w_c · P99_c(p) / P99_c(all-P2) + starvation_penalty · share(wait > max_wait_ms)``,
   over the classes ``c`` present among horizon requests (by class tag at arrival).
4. Label = argmin cost; ties go to the **less aggressive** (higher-numbered) priority.

Each label row also stores the cycle's 60 system statistics and the actor's
raw RF class and confidence, i.e. exactly the MLP inputs used at runtime.
Traces are processed in parallel with joblib; sampling is seeded.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from critiq.config import Config, load_config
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


def label_trace(cfg_path: str | None, cfg_root: str | None, dataset: str, name: str,
                classes: pd.DataFrame, system: pd.DataFrame, pairs: pd.DataFrame, rf_revision: str) -> pd.DataFrame:
    """Label the sampled ``pairs`` (cycle_idx, actor_id) of one trace. Runs in a worker process."""
    cfg = load_config(cfg_path, root=cfg_root)
    cyc = int(cfg.cycle_ms * 1000)
    H = int(cfg.cost.horizon_cycles)
    weights = {int(k): float(v) for k, v in cfg.cost.class_weights.items()}
    penalty = float(cfg.cost.starvation_penalty)
    max_wait_us = float(cfg.feedback.max_wait_ms) * 1000
    rf_map = {int(k): int(v) for k, v in cfg.rf_only_map.items()}

    tr = load_trace(cfg, dataset, name)
    req = RequestArrays.from_frame(tr.events)
    eng = build_engine(cfg, req, "bfq", tr.n_actors, tr.span_bytes)
    by_cycle = {int(c): g for c, g in classes.groupby("cycle_idx", sort=True)}
    sys_by_cycle = system.set_index("cycle_idx")
    targets = {int(c): g["actor_id"].astype(int).tolist() for c, g in pairs.groupby("cycle_idx")}
    rows: list[dict[str, Any]] = []
    stab_prio = np.full(tr.n_actors, 2, dtype=np.int8)

    for c in sorted(set(by_cycle) | set(targets)):
        t_end = (c + 1) * cyc
        eng.advance_to(t_end)
        g = by_cycle.get(c)
        if g is not None:
            for a, k in zip(g["actor_id"].to_numpy(), g["stab_class"].to_numpy(), strict=True):
                eng.set_class(int(a), int(k))
                stab_prio[int(a)] = rf_map[int(k)]
                eng.set_priority(int(a), int(stab_prio[int(a)]))
        if c not in targets or c not in sys_by_cycle.index:
            continue
        snap = eng.snapshot()
        lo = int(np.searchsorted(req.ts, t_end, side="left"))
        hi = int(np.searchsorted(req.ts, t_end + H * cyc, side="left"))
        all_p2 = {a: 2 for a in range(tr.n_actors)}
        _run_branch(eng, snap, all_p2, t_end, t_end + H * cyc, cyc, lo, hi)
        _, ref = branch_cost(eng, lo, hi, weights, {}, penalty, max_wait_us)
        info = g.set_index("actor_id") if g is not None else None
        for a in targets[c]:
            costs = []
            for p in range(4):
                _run_branch(eng, snap, {a: p}, t_end, t_end + H * cyc, cyc, lo, hi)
                costs.append(branch_cost(eng, lo, hi, weights, ref, penalty, max_wait_us)[0])
            costs_arr = np.asarray(costs)
            best = float(costs_arr.min())
            tied = np.flatnonzero(np.isclose(costs_arr, best, rtol=TIE_RTOL, atol=1e-12))
            row: dict[str, Any] = {
                "dataset": dataset, "trace_name": name, "cycle_idx": c, "actor_id": a,
                "split": sys_by_cycle.at[c, "split"],
                "rf_class": int(info.at[a, "rf_class"]) if info is not None and a in info.index else -1,
                "rf_confidence": float(info.at[a, "rf_confidence"]) if info is not None and a in info.index else 0.0,
                "stab_class": int(info.at[a, "stab_class"]) if info is not None and a in info.index else -1,
                **{f"cost_p{p}": costs[p] for p in range(4)},
                "label": int(tied.max()), "tie": bool(len(tied) > 1), "n_horizon_requests": hi - lo,
                "rf_revision": rf_revision,
            }
            row.update({s: float(sys_by_cycle.at[c, s]) for s in SYSTEM_STATS})
            rows.append(row)
        eng.restore(snap)
    logger.info("%s/%s: %d priority labels", dataset, name, len(rows))
    return pd.DataFrame(rows)


def sample_pairs(cfg: Config, tables: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]) -> dict:
    """Allocate ``cost.label_pairs`` over traces in proportion to eligible pairs; seeded."""
    eligible: dict[tuple[str, str], pd.DataFrame] = {}
    for key, (classes, system) in tables.items():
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


def build_priority_labels(
    cfg: Config, tables: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]], rf_revision: str,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Label sampled pairs across traces; writes ``priority_labels.parquet`` and a report."""
    pairs = sample_pairs(cfg, tables)
    cfg_path = str(cfg.source) if cfg.source else None
    jobs = [
        delayed(label_trace)(cfg_path, str(cfg.root), ds, name, tables[(ds, name)][0], tables[(ds, name)][1],
                             p, rf_revision)
        for (ds, name), p in pairs.items() if len(p)
    ]
    parts = Parallel(n_jobs=n_jobs)(jobs) if jobs else []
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
        for c, g in df.groupby("rf_class")
    }
    return {
        "n": len(df),
        "label_distribution": {f"P{int(k)}": float(v) for k, v in dist.items()},
        "tie_rate": float(df["tie"].mean()),
        "by_rf_class": {k: {f"P{int(p)}": float(v) for p, v in d.items()} for k, d in by_cls.items()},
        "per_trace": df.groupby(["dataset", "trace_name"]).size().rename("n").reset_index().to_dict("records"),
    }
