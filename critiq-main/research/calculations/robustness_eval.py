"""Pass/fail per robustness test against ``eval.safety_tolerance``.

For every robustness segment: pass if CritiQ's P99 (latency-critical class, or all
requests when absent) ≤ plain mq-deadline's P99 × (1 + tolerance). A test passes only if every
one of its segments passes. Extras:

* homogeneous — also reports the BYPASS share (expected high) with a 1% tolerance;
* sudden_shift — detection delay (cycles from the splice to the first change
  alarm) and recovery (cycles until the Guard is back in the mode it held before);
* simulator_fidelity — median Pearson/Spearman of the calibration ≥ target.

Writes ``tables/robustness`` and ``tables/robustness_segments``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from _common import BASE_ARM, CRITIQ_ARM, get_cfg, key_class, log, per_run_latency, runs, tables_dir  # noqa: E402

from critiq.reporting import write_table  # noqa: E402


def shift_recovery(run_path: str, at_s: float, cycle_ms: float) -> tuple[float, float]:
    c = pd.read_parquet(Path(run_path) / "cycles.parquet")
    at = int(at_s * 1000 / cycle_ms)
    before = c[c["cycle_idx"] < at]["mode"]
    after = c[c["cycle_idx"] >= at]
    alarm = after[after["change_alarm"].astype(str) != ""]
    delay = float(alarm["cycle_idx"].iloc[0] - at) if len(alarm) else float("nan")
    prior = before.mode().iloc[0] if len(before) else "FULL"
    back = after[(after["cycle_idx"] > (alarm["cycle_idx"].iloc[0] if len(alarm) else at)) & (after["mode"] == prior)]
    rec = float(back["cycle_idx"].iloc[0] - at) if len(back) else float("nan")
    return delay, rec


def main() -> int:
    cfg = get_cfg()
    spec = yaml.safe_load((cfg.resolve_path("research") / "experiments" / "robustness.yaml").read_text())
    tests = {t["name"]: t for t in spec["tests"]}
    tol_default = float(cfg.eval.safety_tolerance)
    df = per_run_latency(cfg, "robustness")
    meta = runs(cfg, "robustness")
    seg_rows = []
    if not df.empty:
        k = key_class(df)
        for (test, segment, seed), g in k.groupby(["test", "segment", "seed"]):
            arms = g.set_index("arm")
            if CRITIQ_ARM not in arms.index or BASE_ARM not in arms.index:
                continue
            tol = float(tests.get(test, {}).get("tolerance", tol_default))
            c99, b99 = float(arms.at[CRITIQ_ARM, "p99_ms"]), float(arms.at[BASE_ARM, "p99_ms"])
            row = {"test": test, "segment": segment, "seed": seed, "class": arms.at[CRITIQ_ARM, "key_class"],
                   "critiq_p99_ms": c99, "base_p99_ms": b99, "ratio": c99 / b99 if b99 > 0 else np.nan,
                   "tolerance": tol, "pass": bool(c99 <= b99 * (1 + tol)),
                   "bypass_share": float(arms.at[CRITIQ_ARM, "bypass_share"])}
            if test == "sudden_shift":
                p = meta[(meta["test"] == test) & (meta["segment"] == segment) & (meta["seed"] == seed)
                         & (meta["arm"] == CRITIQ_ARM)]["path"]
                if len(p):
                    row["detect_cycles"], row["recover_cycles"] = shift_recovery(
                        p.iloc[0], float(tests[test].get("at_s", 60)), float(cfg.cycle_ms))
            seg_rows.append(row)
    segs = pd.DataFrame(seg_rows)
    rows = []
    for name, t in tests.items():
        if t["kind"] == "calibration":
            cal = cfg.resolve_path("research") / "results" / "tables" / "calibration.csv"
            if cal.is_file():
                c = pd.read_csv(cal)
                target = float(cfg.sim.calibration.target_correlation)
                mp, ms = float(c["pearson"].median()), float(c["spearman"].median())
                rows.append({"test": name, "segments": len(c), "passed": int(c["meets_target"].sum()),
                             "pass": bool(mp >= target and ms >= target),
                             "detail": f"median Pearson {mp:.3f}, Spearman {ms:.3f} (target {target})"})
            else:
                rows.append({"test": name, "segments": 0, "passed": 0, "pass": None,
                             "detail": "not run: no calibration table (critiq calibrate)"})
            continue
        g = segs[segs["test"] == name] if not segs.empty else segs
        if g.empty:
            rows.append({"test": name, "segments": 0, "passed": 0, "pass": None, "detail": "not run / no segments"})
            continue
        detail = f"worst CritiQ/mq-deadline P99 ratio {g['ratio'].max():.3f}"
        if name == "homogeneous":
            detail += f"; mean BYPASS share {g['bypass_share'].mean():.0%}"
        if name == "sudden_shift" and "recover_cycles" in g:
            detail += (f"; median detection {g['detect_cycles'].median():.0f} cycles, "
                       f"recovery {g['recover_cycles'].median():.0f} cycles")
        rows.append({"test": name, "segments": len(g), "passed": int(g["pass"].sum()), "pass": bool(g["pass"].all()),
                     "detail": detail})
    out = tables_dir(cfg)
    write_table(pd.DataFrame(rows), out, "robustness",
                title="Robustness tests (pass = never worse than mq-deadline + tolerance)")
    if not segs.empty:
        write_table(segs, out, "robustness_segments", title="Robustness per segment")
    log.info("robustness: %d tests", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
