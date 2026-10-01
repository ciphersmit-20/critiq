"""Fit HDD model parameters to MSR recorded response times (spec Section 11).

Method, per host (MSR actor ``{host}_{disk}``):

1. Keep requests that arrived at an **idle** device in the recorded trace
   (arrival ≥ every earlier request's recorded completion ``ts + resp``), so the
   recorded response time is pure service time.
2. The head is assumed to rest where the previous request (trace order) ended.
   With ``nonseq = distance > sequential_threshold`` and
   ``d = sqrt(min(1, distance / span))`` the HDD model is linear:
   ``resp ≈ nonseq·A + nonseq·d·B + size·C``, fitted by non-negative least squares.
   Rotation is fixed at ``rotational_ms_avg`` (a physical constant of the drive),
   so ``seek_min = A − rotation``, ``seek_max = seek_min + B``, ``transfer = 1/C``.
3. Validation: replay **all** requests of the host through the simulator with the
   ``noop`` scheduler and the fitted model; report Pearson and Spearman
   correlation of simulated vs recorded latency. Target ≥ 0.85 — reported
   honestly whether met or not.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from critiq.config import Config
from critiq.reporting import write_json, write_table
from critiq.sim.device import HDDModel
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.schedulers import NoopScheduler
from critiq.traces import list_traces, load_trace

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    """Fitted parameters and validation scores for one host."""

    trace: str
    host: str
    n_requests: int
    n_idle: int
    seek_ms_min: float
    seek_ms_max: float
    rotational_ms_avg: float
    transfer_mb_s: float
    fit_r2_idle: float
    pearson: float
    spearman: float
    meets_target: bool
    note: str = ""


def idle_arrival_mask(ts_us: np.ndarray, resp_us: np.ndarray) -> np.ndarray:
    """True where a request arrived after all earlier requests had completed."""
    done = ts_us + resp_us
    prev_max = np.concatenate([[-np.inf], np.maximum.accumulate(done)[:-1]])
    return ts_us >= prev_max


def design_matrix(offset: np.ndarray, size: np.ndarray, seq_threshold: int, span: int) -> np.ndarray:
    """Columns ``[nonseq, nonseq*sqrt(d/span), size]`` using the previous request's end as head."""
    head = np.concatenate([[0], (offset + size)[:-1]])
    dist = np.abs(offset - head).astype(np.float64)
    nonseq = (dist > seq_threshold).astype(np.float64)
    d = np.sqrt(np.minimum(1.0, dist / max(span, 1)))
    return np.column_stack([nonseq, nonseq * d, size.astype(np.float64)])


def fit_hdd(
    offset: np.ndarray, size: np.ndarray, resp_us: np.ndarray, idle: np.ndarray,
    rotational_ms: float, seq_threshold: int, span: int,
) -> tuple[HDDModel, float]:
    """NNLS fit of the HDD model on idle-arrival requests; returns (model, R² on idle rows)."""
    X = design_matrix(offset, size, seq_threshold, span)[idle]
    y = resp_us[idle].astype(np.float64)
    coef, _ = optimize.nnls(X, y)
    a, b, c = (float(v) for v in coef)
    pred = X @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) or 1.0
    seek_min = max(0.0, a / 1000.0 - rotational_ms)
    model = HDDModel(
        seek_ms_min=seek_min,
        seek_ms_max=seek_min + b / 1000.0,
        rotational_ms_avg=rotational_ms if a / 1000.0 >= rotational_ms else a / 1000.0,
        transfer_mb_s=(1.0 / c) if c > 1e-12 else 1e6,
        sequential_threshold_bytes=seq_threshold,
        span_bytes=span,
    )
    return model, 1.0 - ss_res / ss_tot


def calibrate_host(
    events: pd.DataFrame, trace: str, host: str, cfg: Config, max_requests: int | None = None
) -> tuple[CalibrationResult, pd.DataFrame]:
    """Calibrate and validate one host. Returns the result and a scatter sample."""
    ev = events.sort_values("ts_us", kind="stable").reset_index(drop=True)
    if max_requests:
        ev = ev.iloc[:max_requests]
    h = cfg.sim.hdd
    ts = ev["ts_us"].to_numpy(np.float64)
    resp = ev["resp_us"].to_numpy(np.float64)
    ok = np.isfinite(resp)
    off = ev["offset_bytes"].to_numpy(np.int64)
    size = ev["size_bytes"].to_numpy(np.int64)
    span = int((off + size).max()) if len(ev) else 1
    idle = idle_arrival_mask(ts, np.where(ok, resp, 0.0)) & ok
    n_idle = int(idle.sum())
    min_idle = int(cfg.sim.calibration.min_idle_requests)
    if n_idle < min_idle:
        res = CalibrationResult(trace, host, len(ev), n_idle, np.nan, np.nan, np.nan, np.nan, np.nan,
                                np.nan, np.nan, False, f"skipped: fewer than {min_idle} idle-arrival requests")
        return res, pd.DataFrame()
    model, r2 = fit_hdd(off, size, resp, idle, float(h.rotational_ms_avg),
                        int(h.sequential_threshold_bytes), span)

    req = RequestArrays(
        ts=ev["ts_us"].to_numpy(np.int64), actor=np.zeros(len(ev), np.int32),
        op=ev["op"].to_numpy(np.int8), offset=off, size=size,
    )
    sim_model = HDDModel(**{k: v for k, v in asdict(model).items() if k not in ("head", "n_servers")})
    eng = Engine(req, sim_model, NoopScheduler(), n_actors=1)
    eng.run()
    sim_lat = eng.latency_us()
    m = ok & np.isfinite(sim_lat)
    pearson = float(stats.pearsonr(sim_lat[m], resp[m])[0]) if m.sum() > 2 else np.nan
    spearman = float(stats.spearmanr(sim_lat[m], resp[m])[0]) if m.sum() > 2 else np.nan
    target = float(cfg.sim.calibration.target_correlation)
    res = CalibrationResult(
        trace, host, len(ev), n_idle, model.seek_ms_min, model.seek_ms_max, model.rotational_ms_avg,
        model.transfer_mb_s, r2, pearson, spearman,
        meets_target=bool(pearson >= target and spearman >= target),
    )
    rng = np.random.default_rng(int(cfg.seed))
    idx = np.flatnonzero(m)
    if len(idx) > 5000:
        idx = np.sort(rng.choice(idx, 5000, replace=False))
    scatter = pd.DataFrame({"host": host, "recorded_us": resp[idx], "simulated_us": sim_lat[idx]})
    return res, scatter


def calibrate_msr(cfg: Config, traces: list[str] | None = None, max_requests: int | None = None) -> pd.DataFrame:
    """Calibrate every MSR host; writes tables, per-host params and scatter samples."""
    names = traces or list_traces(cfg, "msr", volumes=True)  # recorded response times are per volume
    if not names:
        raise FileNotFoundError("no parsed MSR traces; run `critiq parse --dataset msr` first")
    results: list[CalibrationResult] = []
    scatters: list[pd.DataFrame] = []
    for name in names:
        tr = load_trace(cfg, "msr", name, volumes=True)
        for aid, grp in tr.events.groupby("actor_id", sort=True):
            host = str(tr.actor_map.loc[tr.actor_map["actor_id"] == aid, "actor_key"].iloc[0])
            res, sc = calibrate_host(grp, name, host, cfg, max_requests)
            logger.info("calibration %s/%s: pearson=%.3f spearman=%.3f (%s)", name, host,
                        res.pearson, res.spearman, "ok" if res.meets_target else "MISSED")
            results.append(res)
            if not sc.empty:
                scatters.append(sc)
    df = pd.DataFrame([asdict(r) for r in results])
    research = cfg.resolve_path("research")
    write_table(df, research / "results" / "tables", "calibration", title="Simulator calibration (MSR, noop)")
    params = {r.host: asdict(r) for r in results}
    write_json(params, cfg.resolve_path("processed") / "msr" / "calibration.json")
    if scatters:
        out = research / "results" / "runs" / "calibration"
        out.mkdir(parents=True, exist_ok=True)
        pd.concat(scatters, ignore_index=True).to_parquet(out / "scatter.parquet", index=False)
    return df


def load_calibrated_hdd(cfg: Config, host: str | None = None) -> dict[str, Any] | None:
    """Return fitted HDD parameters (one host, or the median over hosts meeting target)."""
    p = cfg.resolve_path("processed") / "msr" / "calibration.json"
    if not p.is_file():
        return None
    import json

    data = json.loads(p.read_text(encoding="utf-8"))
    rows = [data[host]] if host and host in data else [r for r in data.values() if r.get("meets_target")]
    rows = [r for r in rows if r.get("seek_ms_min") is not None]
    if not rows:
        return None
    keys = ("seek_ms_min", "seek_ms_max", "rotational_ms_avg", "transfer_mb_s")
    return {k: float(np.median([r[k] for r in rows])) for k in keys}


def calibration_dir(cfg: Config) -> Path:
    return cfg.resolve_path("research") / "results" / "runs" / "calibration"
