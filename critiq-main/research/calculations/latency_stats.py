"""P50/P95/P99 per class per scheduler arm: mean ± std over segments and seeds, with
bootstrap 95% CIs for P99 (segments resampled as whole units, because requests within
a segment are not independent).

Writes ``tables/main_comparison``, ``tables/typical_load``, ``tables/ablations`` and ``tables/per_run_latency``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import BASE_ARM, bootstrap_ci, get_cfg, log, per_run_latency, tables_dir  # noqa: E402

from critiq.reporting import write_table  # noqa: E402


def aggregate(df: pd.DataFrame, resamples: int, seed: int, percentiles: list[int]) -> pd.DataFrame:
    rows = []
    for (arm, cls), g in df.groupby(["arm", "class"], sort=True):
        row = {"arm": arm, "class": cls, "segments": len(g), "requests": int(g["n"].sum())}
        for p in percentiles:
            row[f"p{p}_mean_ms"] = float(g[f"p{p}_ms"].mean())
            row[f"p{p}_std_ms"] = float(g[f"p{p}_ms"].std(ddof=1)) if len(g) > 1 else float("nan")
        lo, hi = bootstrap_ci(g["p99_ms"].to_numpy(), resamples, seed)
        row["p99_ci_lo_ms"], row["p99_ci_hi_ms"] = lo, hi
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    base = out[out["arm"] == BASE_ARM].set_index("class")["p99_mean_ms"]
    out["p99_vs_base_pct"] = [100 * (r.p99_mean_ms / base[r["class"]] - 1) if r["class"] in base.index else np.nan
                             for _, r in out.iterrows()]
    order = {"latency_critical": 0, "interactive": 1, "throughput": 2, "maintenance": 3, "system": 4,
             "unclassified": 5, "all": 6}
    return out.sort_values(["class", "arm"], key=lambda s: s.map(order) if s.name == "class" else s)


def main() -> int:
    cfg = get_cfg()
    pcts = list(cfg.eval.percentiles)
    out = tables_dir(cfg)
    all_rows = []
    for exp in ("main_comparison", "typical_load", "ablations"):
        df = per_run_latency(cfg, exp)
        if df.empty:
            continue
        all_rows.append(df)
        agg = aggregate(df, int(cfg.eval.bootstrap_resamples), int(cfg.seed), pcts)
        write_table(agg, out, exp, title=f"{exp}: latency per class (ms), mean ± std over segments, "
                                         "bootstrap 95% CI for P99")
        log.info("%s: %d arms x classes", exp, len(agg))
    if all_rows:
        write_table(pd.concat(all_rows, ignore_index=True), out, "per_run_latency", title="Per-run latency")
    return 0


if __name__ == "__main__":
    sys.exit(main())
