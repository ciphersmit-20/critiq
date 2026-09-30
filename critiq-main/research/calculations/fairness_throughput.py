"""Jain's fairness index, MB/s, IOPS and maximum wait per class for every arm of
``main_comparison`` (mean over segments). Writes ``tables/fairness_throughput``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from _common import get_cfg, log, runs, tables_dir  # noqa: E402

from critiq.metrics import cached_run_metrics  # noqa: E402
from critiq.reporting import write_table  # noqa: E402


def main() -> int:
    cfg = get_cfg()
    meta = runs(cfg, "main_comparison")
    if meta.empty:
        return 0
    rows = []
    for _, m in meta.iterrows():
        met = cached_run_metrics(Path(m["path"]), list(cfg.eval.percentiles))
        row = {"arm": m["arm"], "dataset": m["dataset"], "mb_s": met["mb_s"], "iops": met["iops"], "jain": met["jain"]}
        row.update({f"max_wait_ms_{k}": v for k, v in met["max_wait_ms"].items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    agg = df.drop(columns=["dataset"]).groupby("arm").mean(numeric_only=True).reset_index()
    write_table(agg, tables_dir(cfg), "fairness_throughput", title="Throughput, fairness and max wait (mean)")
    log.info("fairness_throughput: %d arms", len(agg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
