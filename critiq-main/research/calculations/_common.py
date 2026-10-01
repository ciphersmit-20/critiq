"""Shared helpers for the calculation scripts (plain Python, no notebooks).

Every script can be run on its own (``python research/calculations/<name>.py``)
or through ``critiq calc <name>``. Config comes from ``CRITIQ_CONFIG`` /
``CRITIQ_ROOT`` if set, otherwise ``configs/default.yaml`` of this project.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from critiq.config import Config, load_config
from critiq.metrics import cached_run_metrics
from critiq.runs import list_runs

MAIN = Path(__file__).resolve().parents[2]
CRITIQ_ARM = "critiq"        # mq-deadline + CritiQ priorities
STATIC_ARM = "static_map"    # mq-deadline + static class-to-priority map
BASE_ARM = "mq_deadline"     # plain mq-deadline: the baseline CritiQ is measured against

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("calculations")


def get_cfg() -> Config:
    return load_config(os.environ.get("CRITIQ_CONFIG") or None, root=os.environ.get("CRITIQ_ROOT") or MAIN)


def tables_dir(cfg: Config) -> Path:
    d = cfg.resolve_path("research") / "results" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir(cfg: Config) -> Path:
    d = cfg.resolve_path("research") / "results" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def runs(cfg: Config, experiment: str) -> pd.DataFrame:
    """Saved runs of an experiment (empty frame if none)."""
    df = list_runs(cfg, experiment)
    if df.empty:
        log.warning("no saved runs for experiment %r", experiment)
    return df


def per_run_latency(cfg: Config, experiment: str) -> pd.DataFrame:
    """Long table: one row per (run, class) with P50/P95/P99 and run identifiers."""
    meta = runs(cfg, experiment)
    pcts = list(cfg.eval.percentiles)
    rows = []
    for _, m in meta.iterrows():
        met = cached_run_metrics(Path(m["path"]), pcts)
        for pc in met["per_class"]:
            rows.append({
                "experiment": experiment, "arm": m.get("arm"), "test": m.get("test"), "dataset": m.get("dataset"),
                "segment": m.get("segment"), "seed": m.get("seed"), "run_id": m.get("run_id"),
                **pc, "mb_s": met["mb_s"], "iops": met["iops"], "jain": met["jain"],
                "bypass_share": met["mode_share"].get("BYPASS", 0.0) if "mode_share" in met else np.nan,
            })
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, resamples: int, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over segments (resampling whole segments)."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(resamples, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def key_class(df: pd.DataFrame) -> pd.DataFrame:
    """Rows for the latency-critical class where a segment has it, else the ``all`` row."""
    has_lc = df.groupby(["segment", "seed"])["class"].transform(lambda s: (s == "latency_critical").any())
    pick = np.where(has_lc, df["class"] == "latency_critical", df["class"] == "all")
    out = df[pick].copy()
    out["key_class"] = np.where(out["class"] == "latency_critical", "latency_critical", "all")
    return out
