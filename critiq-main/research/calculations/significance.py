"""Paired comparison of CritiQ (and the static class map) against plain mq-deadline.

Unit of analysis: one trace segment (dataset, segment, seed). Metric: P99 of the
latency-critical class (or of all requests when a segment has none). Test:
Wilcoxon signed-rank, two-sided. Effect sizes: median relative change and the
matched-pairs rank-biserial correlation (negative = the arm is faster than the baseline).

Writes ``tables/significance``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import BASE_ARM, CRITIQ_ARM, STATIC_ARM, get_cfg, key_class, log, per_run_latency, tables_dir  # noqa: E402
from scipy import stats  # noqa: E402

from critiq.reporting import write_table  # noqa: E402


def rank_biserial(diff: np.ndarray) -> float:
    d = diff[diff != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def compare(df: pd.DataFrame, arm: str, scope: str) -> dict:
    k = key_class(df)
    wide = k.pivot_table(index=["dataset", "segment", "seed"], columns="arm", values="p99_ms")
    if arm not in wide or BASE_ARM not in wide:
        return {}
    pair = wide[[arm, BASE_ARM]].dropna()
    diff = (pair[arm] - pair[BASE_ARM]).to_numpy()
    rel = (pair[arm] / pair[BASE_ARM] - 1).to_numpy()
    p = float(stats.wilcoxon(diff).pvalue) if len(pair) >= 6 and np.any(diff != 0) else float("nan")
    return {"arm": arm, "scope": scope, "pairs": len(pair), "median_rel_change_pct": float(np.median(rel) * 100),
            "mean_rel_change_pct": float(np.mean(rel) * 100), "wins": int((diff < 0).sum()),
            "losses": int((diff > 0).sum()), "wilcoxon_p": p, "rank_biserial": rank_biserial(diff),
            "note": "" if len(pair) >= 6 else "fewer than 6 pairs: no test"}


def main() -> int:
    cfg = get_cfg()
    df = per_run_latency(cfg, "main_comparison")
    if df.empty:
        log.warning("no main_comparison runs")
        return 0
    rows = []
    for arm in (CRITIQ_ARM, STATIC_ARM):
        rows.append(compare(df, arm, "all datasets"))
        for ds, g in df.groupby("dataset"):
            rows.append(compare(g, arm, ds))
    out = pd.DataFrame([r for r in rows if r])
    write_table(out, tables_dir(cfg), "significance",
                title="Paired comparison vs mq-deadline (P99 of latency-critical requests per segment)")
    log.info("significance: %d comparisons", len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
