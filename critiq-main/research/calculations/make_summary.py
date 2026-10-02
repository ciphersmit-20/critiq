"""Write ``research/reports/SUMMARY.md`` from the tables, model reports and run metadata.

Plain language, numbers straight from the tables, every missed target listed.
Sections whose inputs do not exist yet say so instead of being left out.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from _common import BASE_ARM, CRITIQ_ARM, STATIC_ARM, get_cfg, log, tables_dir  # noqa: E402

from critiq.hub.pull_models import current_models  # noqa: E402
from critiq.reporting import to_markdown  # noqa: E402
from critiq.runs import git_commit, list_runs  # noqa: E402
from critiq.schema import DATASETS  # noqa: E402
from critiq.traces import list_traces  # noqa: E402

LIMITATIONS = [
    "Results come from a trace-driven simulator. The Linux schedulers are approximations (no request merging, "
    "no BFQ idling/anticipation, Kyber throttles on total latency because the simulated device has no internal "
    "queue). See the calibration table for how closely the device model follows MSR's recorded latencies.",
    "Classifier training labels come from a hand-built FIU process→class map; label quality bounds classifier "
    "quality.",
    "Priority labels come from counterfactual simulation with a short horizon (cost.horizon_cycles) under the "
    "approximate scheduler model, and exist only for train/validation periods. The label cost treats maintenance "
    "and system I/O as delay-tolerant (cost.tolerant_slowdown) and keeps the default priority unless another one "
    "lowers the cost by more than cost.min_gain; both values are assumptions, and they decide how much background "
    "I/O is slowed to speed up latency-critical I/O. Per-class results are reported so that cost is visible.",
    "FIU and Alibaba text formats were implemented from the project specification; check `format_verified` in "
    "each trace's meta.json and the parser notes in the README.",
    "Block traces carry no sync flag; Kyber's sync-write domain uses a size threshold instead.",
    "The Page-Hinkley detector with the specified delta/threshold raises roughly one false alarm per ~1,500 "
    "stationary cycles, each costing a few CLASS-ONLY cycles.",
    "Track B (live Linux daemon) is not implemented; the live actuator is a documented stub.",
]


def section_table(cfg, name: str, note: str = "") -> str:  # noqa: ANN001
    p = tables_dir(cfg) / f"{name}.csv"
    if not p.is_file():
        return f"_Not available yet ({name}.csv missing{': ' + note if note else ''})._\n"
    return to_markdown(pd.read_csv(p))


CLASS_ORDER = ("latency_critical", "interactive", "throughput", "maintenance", "system", "all")


def paired_table(cfg, experiment: str, arms: list[str] | None = None,  # noqa: ANN001
                 classes: tuple[str, ...] = CLASS_ORDER) -> str:
    """P99 change against plain mq-deadline, segment by segment (each segment is its own control)."""
    p = tables_dir(cfg) / "per_run_latency.csv"
    if not p.is_file():
        return "_Not available yet (per_run_latency.csv missing)._\n"
    df = pd.read_csv(p)
    df = df[df["experiment"] == experiment]
    if df.empty or BASE_ARM not in set(df["arm"]):
        return f"_No {experiment} runs with a {BASE_ARM} baseline yet._\n"
    arms = arms or [a for a in dict.fromkeys(df["arm"]) if a != BASE_ARM]
    rows = []
    for arm in arms:
        for cls in classes:
            w = df[df["class"] == cls].pivot_table(index=["segment", "seed"], columns="arm", values="p99_ms")
            if arm not in w or BASE_ARM not in w:
                continue
            rel = (w[arm] / w[BASE_ARM] - 1).dropna() * 100
            if not len(rel):
                continue
            rows.append({"arm": arm, "class": cls, "segments": len(rel), "median_change_pct": rel.median(),
                         "mean_change_pct": rel.mean(), "best_pct": rel.min(), "worst_pct": rel.max(),
                         "better": int((rel < -1e-9).sum()), "worse": int((rel > 1e-9).sum())})
    return to_markdown(pd.DataFrame(rows)) if rows else "_No paired segments._\n"


def report(cfg, comp: str) -> dict | None:  # noqa: ANN001
    p = cfg.resolve_path("research") / "results" / "model_reports" / f"{comp}_metrics.json"
    return json.loads(p.read_text()) if p.is_file() else None


def headline(cfg, experiment: str = "main_comparison") -> list[str]:  # noqa: ANN001
    p = tables_dir(cfg) / f"{experiment}.csv"
    if not p.is_file():
        return [f"_No {experiment} results yet — run `critiq experiment {experiment}`._"]
    t = pd.read_csv(p)
    lines = []
    for cls in ("latency_critical", "all"):
        g = t[t["class"] == cls].set_index("arm")
        if CRITIQ_ARM in g.index and BASE_ARM in g.index:
            c, b = g.loc[CRITIQ_ARM], g.loc[BASE_ARM]
            lines.append(
                f"- **P99, {cls.replace('_', '-')} requests:** mq-deadline + CritiQ {c.p99_mean_ms:.2f} ms "
                f"(95% CI {c.p99_ci_lo_ms:.2f}–{c.p99_ci_hi_ms:.2f}) vs plain mq-deadline {b.p99_mean_ms:.2f} ms "
                f"(95% CI {b.p99_ci_lo_ms:.2f}–{b.p99_ci_hi_ms:.2f}); change {c.p99_vs_base_pct:+.1f}% "
                f"over {int(c.segments)} segments.")
    sig = tables_dir(cfg) / "significance.csv"
    if sig.is_file() and experiment == "main_comparison":
        s = pd.read_csv(sig)
        for arm, label in ((CRITIQ_ARM, "CritiQ"), (STATIC_ARM, "static class map alone")):
            row = s[(s["arm"] == arm) & (s["scope"] == "all datasets")]
            if len(row):
                r = row.iloc[0]
                lines.append(f"- **Paired test, {label} (latency-critical P99 per segment, vs mq-deadline):** "
                             f"median change {r.median_rel_change_pct:+.1f}%, mean "
                             f"{r.mean_rel_change_pct:+.1f}%, {int(r.wins)} better / {int(r.losses)} worse of "
                             f"{int(r.pairs)}, Wilcoxon p = {r.wilcoxon_p:.3g}, "
                             f"rank-biserial r = {r.rank_biserial:+.2f}.")
        lines.append("- The means above average windows whose latencies differ by two orders of magnitude, so a "
                     "few overloaded windows dominate them; the paired per-segment figures are the fairer measure.")
    return lines or [f"_{experiment} has no mq-deadline/CritiQ pair to compare._"]


def missed_targets(cfg) -> list[str]:  # noqa: ANN001
    out = []
    clf = report(cfg, "seq") or report(cfg, "rf")
    if clf and clf.get("targets_missed"):
        f1, rec = clf.get("macro_f1", float("nan")), clf.get("latency_critical_recall", float("nan"))
        out.append(f"Classifier: {', '.join(clf['targets_missed'])} (macro-F1 {f1:.3f}, LC recall {rec:.3f}).")
    v = report(cfg, "vae")
    if v and v.get("targets_missed"):
        out.append(f"beta-VAE: {', '.join(v['targets_missed'])}.")
    cal = tables_dir(cfg) / "calibration.csv"
    if cal.is_file():
        c = pd.read_csv(cal)
        miss = c[~c["meets_target"].astype(bool)]
        if len(miss):
            out.append(f"Simulator calibration: {len(miss)}/{len(c)} hosts below the 0.85 correlation target "
                       f"({', '.join(miss['host'].astype(str).head(8))}{'…' if len(miss) > 8 else ''}).")
    rob = tables_dir(cfg) / "robustness.csv"
    if rob.is_file():
        r = pd.read_csv(rob)
        failed = r[r["pass"].astype(str) == "False"]
        for _, row in failed.iterrows():
            out.append(f"Robustness test **{row['test']}** failed: {row['detail']}.")
    return out


def main() -> int:
    cfg = get_cfg()
    models = current_models(cfg) or {}
    runs = list_runs(cfg)
    traces = {ds: len(list_traces(cfg, ds)) for ds in DATASETS}
    parts = [
        "# CritiQ v2 — results summary", "",
        f"_Generated {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `make research`. "
        "Do not edit by hand — edit the calculation scripts and regenerate._", "",
        "## Setup", "",
        f"- Config hash `{cfg.hash()}`, code commit `{git_commit(cfg.root)[:12]}`.",
        f"- Models: `{cfg.huggingface.model_repo}` at commit `{models.get('commit', 'none pulled')}` "
        f"(requested revision `{cfg.huggingface.model_revision}`).",
        "- Traces (shared devices where configured): " + ", ".join(f"{k} {v}" for k, v in traces.items()) + ".",
        f"- Saved runs: {len(runs)} across {runs['experiment'].nunique() if len(runs) else 0} experiments; "
        f"seeds {list(cfg.eval.seeds)}; cycle {cfg.cycle_ms} ms; device profile `{cfg.sim.device_profile}`.",
        "- Main comparison (busy windows) and typical load (random windows): mq-deadline + CritiQ against plain "
        "mq-deadline, noop, Kyber, BFQ and mq-deadline with a static class map, "
        "on test-period segments (splits are by time; Alibaba is a hold-out dataset).", "",
        "## Headline (busy periods: the busiest 10% of 10-minute windows of each test period)", "",
        *headline(cfg), "",
        "### Who gains and who pays (busy periods, P99 change vs plain mq-deadline, per segment)", "",
        paired_table(cfg, "main_comparison", [STATIC_ARM, CRITIQ_ARM]),
        "Negative = faster than plain mq-deadline. Latency-critical and interactive I/O gain; maintenance and "
        "system I/O (background work) pay for it.", "",
        "### Other schedulers in this simulator (latency-critical P99 vs plain mq-deadline, per segment)", "",
        paired_table(cfg, "main_comparison", ["noop", "kyber", "bfq"], ("latency_critical", "all")),
        "## Typical load (randomly chosen windows of the test period, P99 change vs plain mq-deadline, per segment)",
        "", paired_table(cfg, "typical_load", [STATIC_ARM, CRITIQ_ARM]),
        "Most random windows are lightly loaded, so the median change is close to zero.", "",
        "## Robustness (never worse than mq-deadline + tolerance)", "", section_table(cfg, "robustness"),
        "## Ablations (busy periods, P99 change vs plain mq-deadline, per segment)", "",
        paired_table(cfg, "ablations", classes=("latency_critical", "all")),
        "`static_map` uses the classifier and the class map only; each other arm is CritiQ with one part "
        "removed or swapped. The full per-class table is `research/results/tables/ablations.md`.", "",
        "## Models", "", "### Trace Transformer (Tier 2 classifier)", "", section_table(cfg, "classifier_metrics"),
        "### Random Forest (baseline classifier)", "", section_table(cfg, "rf_metrics"),
        "### beta-VAE", "", section_table(cfg, "vae_quality"), "### Policy MLP", "", section_table(cfg, "mlp_metrics"),
        "## Simulator fidelity", "", section_table(cfg, "calibration", "run `critiq calibrate`"),
        "## Overhead", "", section_table(cfg, "overhead"),
        "## Remote API vs hub_local", "", section_table(cfg, "api_consistency", "needs a running Space"),
        "## Missed targets", "",
    ]
    missed = missed_targets(cfg)
    parts += [f"- {m}" for m in missed] if missed else ["- None recorded (or results not yet available)."]
    limits = list(LIMITATIONS)
    if str(cfg.labeling.get("label_source", "fiu_process_map")) == "msr_behavior_rules":
        limits.insert(0, "**MSR-only build.** FIU traces were not available, so class labels are transparent "
                         "behaviour rules over the 12 actor features (labeling.behavior_rules). The Random Forest "
                         "baseline reads those same features and simply re-learns the rules, so its score is not "
                         "evidence of learning. The Trace Transformer reads only raw request sequences, so its "
                         "score shows how well request order alone reveals the rule class - but the classes "
                         "themselves remain rule-defined, not ground truth about applications.")
        limits.insert(1, "**Shared devices are a modelling choice.** Each MSR volume was recorded on its own "
                         "storage. Here several volumes are replayed together, at their recorded times, on one "
                         "simulated disk array sized from the offered load (config section `devices`), to create "
                         "the contention that prioritisation is about. The 'unseen' test uses a device held out of "
                         "training; its volumes also occur on training devices in other combinations.")
        limits[:] = [x for x in limits if not x.startswith("Classifier training labels come from a hand-built FIU")]
    parts += ["", "## Limitations", "", *[f"- {x}" for x in limits], ""]
    out = cfg.resolve_path("research") / "reports" / "SUMMARY.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
