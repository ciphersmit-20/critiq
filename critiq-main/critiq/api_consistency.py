"""Remote (HF Space) vs hub_local consistency check (spec Sections 2 and 15.1).

Runs the full CritiQ pipeline twice on the same trace segment — once with each
client — and compares, cycle by cycle, the Guard mode, the stabilized classes
and the applied priorities. The two runs must make identical decisions.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from critiq.config import Config
from critiq.inference.contract import InferenceClient
from critiq.pipeline import run_critiq
from critiq.traces import Trace


def _decisions(trace: Trace, cfg: Config, client: InferenceClient, max_cycles: int | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def grab(r: dict[str, Any]) -> None:
        rows.append({
            "cycle_idx": r["cycle_idx"], "mode": r["mode"],
            "classes": tuple(sorted((d.actor_id, d.stable_class) for d in r["decisions"])),
            "priorities": tuple(sorted(r["priorities"].items())),
            "inference_ms": r["inference_ms"],
        })

    run_critiq(trace, cfg, client, policy="critiq", max_cycles=max_cycles, on_cycle=grab)
    return pd.DataFrame(rows)


def compare_clients(
    trace: Trace, cfg: Config, remote: InferenceClient, local: InferenceClient, max_cycles: int | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-cycle comparison table and a summary (``identical`` is the pass/fail)."""
    a = _decisions(trace, cfg, remote, max_cycles)
    b = _decisions(trace, cfg, local, max_cycles)
    m = a.merge(b, on="cycle_idx", suffixes=("_remote", "_local"), how="outer")
    for k in ("mode", "classes", "priorities"):
        m[f"{k}_match"] = m[f"{k}_remote"] == m[f"{k}_local"]
    m["all_match"] = m[["mode_match", "classes_match", "priorities_match"]].all(axis=1)
    summary = {
        "cycles": int(len(m)),
        "identical": bool(m["all_match"].all()),
        "mode_match_rate": float(m["mode_match"].mean()) if len(m) else float("nan"),
        "class_match_rate": float(m["classes_match"].mean()) if len(m) else float("nan"),
        "priority_match_rate": float(m["priorities_match"].mean()) if len(m) else float("nan"),
        "remote_ms_p50": float(m["inference_ms_remote"].median()),
        "remote_ms_p99": float(m["inference_ms_remote"].quantile(0.99)),
        "local_ms_p50": float(m["inference_ms_local"].median()),
    }
    return m, summary
