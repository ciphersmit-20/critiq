"""Per-cycle CPU time per tier (all CritiQ runs) and API latency in remote mode.

Writes ``tables/overhead`` (mean / P50 / P99 ms per tier per cycle) and, when
remote-mode runs or the api_consistency cycle file exist, ``tables/api_latency``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from _common import get_cfg, log, tables_dir  # noqa: E402

from critiq.pipeline import TIERS  # noqa: E402
from critiq.reporting import write_table  # noqa: E402
from critiq.runs import list_runs, runs_root  # noqa: E402


def main() -> int:
    cfg = get_cfg()
    meta = list_runs(cfg)
    if meta.empty:
        log.warning("no runs")
        return 0
    parts = []
    for _, m in meta.iterrows():
        p = Path(m["path"]) / "cycles.parquet"
        if p.is_file():
            c = pd.read_parquet(p, columns=[f"ms_{t}" for t in TIERS] + ["inference_ms", "inference_source"])
            c["mode"] = m.get("inference_mode", "")
            parts.append(c)
    if not parts:
        log.warning("no CritiQ cycle records")
        return 0
    cyc = pd.concat(parts, ignore_index=True)
    rows = []
    for t in TIERS:
        x = cyc[f"ms_{t}"]
        rows.append({"tier": t, "mean_ms": x.mean(), "p50_ms": x.quantile(0.5), "p99_ms": x.quantile(0.99)})
    tot = cyc[[f"ms_{t}" for t in TIERS]].sum(axis=1)
    rows.append({"tier": "total", "mean_ms": tot.mean(), "p50_ms": tot.quantile(0.5), "p99_ms": tot.quantile(0.99)})
    out = tables_dir(cfg)
    write_table(pd.DataFrame(rows), out, "overhead", title=f"Per-cycle overhead per tier ({len(cyc):,} cycles)")
    lat = cyc.loc[cyc["inference_source"] == "remote", "inference_ms"]
    extra = runs_root(cfg) / "api_consistency_cycles.parquet"
    if extra.is_file():
        lat = pd.concat([lat, pd.read_parquet(extra)["inference_ms_remote"]], ignore_index=True)
    if len(lat.dropna()):
        q = lat.dropna().quantile([0.5, 0.9, 0.95, 0.99])
        write_table(pd.DataFrame({"quantile": q.index, "api_ms": q.values}), out, "api_latency",
                    title=f"Remote API latency per cycle ({len(lat.dropna()):,} calls)")
    log.info("overhead: %d cycles", len(cyc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
