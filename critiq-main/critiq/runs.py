"""Saving, loading and listing simulation runs (spec Section 15.1).

Each run is a folder ``research/results/runs/<experiment>/<run_id>/`` with

* ``requests.parquet`` — request-level records (latency, wait, priority, class);
* ``cycles.parquet``   — cycle-level records (mode + reason, timings, changes);
* ``ood.parquet``      — the Tier 7 unfamiliar-window buffer (if any);
* ``run.json``         — config hash, git commit, model revision, seed,
  segment, scheduler/policy/ablation and wall-clock timestamps.

Every save appends a line to ``research/reports/experiment_log.md``.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from critiq.config import Config
from critiq.pipeline import RunResult
from critiq.reporting import write_json


def git_commit(root: Path) -> str:
    """Current git commit of the project (``"unknown"`` outside a repository)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def make_run_id(meta: dict[str, Any]) -> str:
    parts = [meta.get("dataset"), meta.get("trace"), meta.get("segment", "all"), meta.get("scheduler"),
             meta.get("policy"), meta.get("ablation") or "none", f"s{meta.get('seed', 0)}"]
    return "__".join(re.sub(r"[^A-Za-z0-9._+=-]", "-", str(p)) for p in parts)  # safe on every filesystem


def runs_root(cfg: Config) -> Path:
    return cfg.resolve_path("research") / "results" / "runs"


def save_run(cfg: Config, result: RunResult, experiment: str, extra: dict[str, Any] | None = None) -> Path:
    """Write one run and log it; returns the run folder."""
    meta = {**result.meta, **(extra or {})}
    meta.setdefault("seed", int(cfg.seed))
    run_id = make_run_id(meta)
    d = runs_root(cfg) / experiment / run_id
    d.mkdir(parents=True, exist_ok=True)
    result.requests.to_parquet(d / "requests.parquet", index=False)
    if not result.cycles.empty:
        result.cycles.to_parquet(d / "cycles.parquet", index=False)
    if not result.ood.empty:
        result.ood.to_parquet(d / "ood.parquet", index=False)
    meta.update(run_id=run_id, experiment=experiment, git_commit=git_commit(cfg.root),
                saved_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    write_json(meta, d / "run.json")
    log = cfg.resolve_path("research") / "reports" / "experiment_log.md"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not log.is_file():
        log.write_text("# Experiment log\n\n| saved (UTC) | experiment | run | config | git | model revision |\n"
                       "|---|---|---|---|---|---|\n", encoding="utf-8")
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"| {meta['saved_at']} | {experiment} | {run_id} | {meta.get('config_hash')} | "
                 f"{str(meta['git_commit'])[:12]} | {meta.get('model_revision')} |\n")
    return d


def load_run(path: Path) -> RunResult:
    """Read a saved run folder back into a :class:`RunResult`."""
    p = Path(path)
    meta = json.loads((p / "run.json").read_text(encoding="utf-8"))
    req = pd.read_parquet(p / "requests.parquet")
    cyc = pd.read_parquet(p / "cycles.parquet") if (p / "cycles.parquet").is_file() else pd.DataFrame()
    ood = pd.read_parquet(p / "ood.parquet") if (p / "ood.parquet").is_file() else pd.DataFrame()
    return RunResult(req, cyc, meta, ood)


def list_runs(cfg: Config, experiment: str | None = None) -> pd.DataFrame:
    """One row per saved run (from ``run.json``)."""
    root = runs_root(cfg)
    pattern = f"{experiment}/*/run.json" if experiment else "*/*/run.json"
    rows = []
    for f in sorted(root.glob(pattern)):
        m = json.loads(f.read_text(encoding="utf-8"))
        m["path"] = str(f.parent)
        rows.append(m)
    return pd.DataFrame(rows)
