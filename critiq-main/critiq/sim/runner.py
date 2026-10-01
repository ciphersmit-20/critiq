"""Convenience runners: build device + scheduler + engine and summarise latency."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.sim.calibrate import load_calibrated_hdd
from critiq.sim.device import DeviceModel, make_device
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.schedulers import make_scheduler

logger = logging.getLogger(__name__)


def build_device(cfg: Config, span_bytes: int, spindles: int = 1) -> DeviceModel:
    """Device from config; HDD parameters replaced by MSR calibration when enabled and present."""
    dev = make_device(cfg.sim, span_bytes=span_bytes, spindles=spindles)
    if cfg.sim.device_profile == "hdd" and cfg.sim.get("use_calibration", False):
        fitted = load_calibrated_hdd(cfg)
        if fitted:
            for k, v in fitted.items():
                setattr(dev, k, v)
            logger.debug("using calibrated HDD parameters %s", fitted)
    return dev


def build_engine(
    cfg: Config, req: RequestArrays, scheduler: str, n_actors: int, span_bytes: int | None = None,
    spindles: int = 1,
) -> Engine:
    """Engine for ``req`` with the named scheduler and the configured device (``spindles`` disks)."""
    span = span_bytes if span_bytes is not None else (int((req.offset + req.size).max()) if len(req) else 1)
    return Engine(req, build_device(cfg, span, spindles), make_scheduler(scheduler, cfg.sim), n_actors=n_actors)


def percentile_summary(lat_us: np.ndarray, percentiles: list[int] | tuple[int, ...]) -> dict[str, float]:
    """``{"p50_ms": .., "p95_ms": .., "p99_ms": .., "mean_ms": .., "n": ..}`` over finite values."""
    x = lat_us[np.isfinite(lat_us)] / 1000.0
    out: dict[str, float] = {"n": float(len(x))}
    for p in percentiles:
        out[f"p{p}_ms"] = float(np.percentile(x, p)) if len(x) else float("nan")
    out["mean_ms"] = float(x.mean()) if len(x) else float("nan")
    return out


def summarize(records: dict[str, np.ndarray], percentiles: Any, by: str | None = None) -> pd.DataFrame:
    """Latency percentiles overall (``by=None``) or grouped by a record column (e.g. ``cls``, ``op``)."""
    lat = records["total_us"]
    if by is None:
        return pd.DataFrame([percentile_summary(lat, percentiles)])
    keys = records[by]
    rows = []
    for k in np.unique(keys):
        row: dict[str, Any] = {by: k}
        row.update(percentile_summary(lat[keys == k], percentiles))
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_table(
    cfg: Config, req: RequestArrays, n_actors: int, schedulers: list[str], span_bytes: int | None = None
) -> pd.DataFrame:
    """P50/P95/P99 per scheduler, overall and per op (all actors at default priority)."""
    rows = []
    for name in schedulers:
        eng = build_engine(cfg, req, name, n_actors, span_bytes)
        eng.run()
        rec = eng.records()
        for label, mask in (("all", np.ones(len(req), bool)), ("read", req.op == 0), ("write", req.op == 1)):
            row: dict[str, Any] = {"scheduler": name, "requests": label}
            row.update(percentile_summary(rec["total_us"][mask], list(cfg.eval.percentiles)))
            rows.append(row)
    return pd.DataFrame(rows)
