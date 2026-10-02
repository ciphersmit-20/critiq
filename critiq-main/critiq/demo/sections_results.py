"""Walkthrough sections 9–10: the results against plain mq-deadline, and the closing summary.

Every number is read from the saved tables under ``research/results/tables`` (or
computed from them the same way ``research/calculations/make_summary.py`` does);
nothing is simulated here.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from critiq.demo import charts
from critiq.demo.context import Ctx
from critiq.inference.contract import feature_spec as fs

BASE = "mq_deadline"
CLASS_ORDER = ("latency_critical", "interactive", "throughput", "maintenance", "system", "all")
ARM_LABEL = {"mq_deadline": "plain mq-deadline", "static_map": "class map alone", "critiq": "CritiQ",
             "noop": "noop", "kyber": "kyber", "bfq": "bfq"}
ABLATIONS = (
    ("critiq", "full CritiQ (all seven tiers)"),
    ("static_map", "classifier + fixed class map only"),
    ("no_guard", "Guard off: the models are always trusted"),
    ("no_vae", "no fingerprint, no familiarity check"),
    ("plain_ae", "plain autoencoder instead of the beta-VAE"),
    ("single_window", "system stats from one window, not three"),
    ("no_change_detector", "change detector (Page-Hinkley) off"),
    ("homogeneous_bypass", "old rule: single-class device -> BYPASS"),
    ("rf_classifier", "Random Forest instead of the Transformer"),
)
ROBUSTNESS = {
    "cold_start": "start-up, models not ready",
    "unseen_hosts": "device held out of training",
    "unseen_alibaba": "another dataset (Alibaba)",
    "sudden_shift": "workload changes abruptly",
    "homogeneous": "all workloads in one class",
    "all_critical": "everything latency-critical",
    "complex_mix": "many workloads on one device",
    "simulator_fidelity": "simulated vs real latency",
}


def paired(df: pd.DataFrame, experiment: str, arm: str, cls: str) -> pd.Series | None:
    """P99 change (%) of ``arm`` against plain mq-deadline, window by window (each window is its own control)."""
    d = df[(df["experiment"] == experiment) & (df["class"] == cls)]
    if d.empty:
        return None
    w = d.pivot_table(index=["segment", "seed"], columns="arm", values="p99_ms")
    if arm not in w or BASE not in w:
        return None
    rel = (w[arm] / w[BASE] - 1).dropna() * 100
    return rel if len(rel) else None


def stats(rel: pd.Series) -> dict[str, float]:
    return {"n": len(rel), "median": float(rel.median()), "mean": float(rel.mean()), "best": float(rel.min()),
            "worst": float(rel.max()), "better": int((rel < -1e-9).sum()), "worse": int((rel > 1e-9).sum())}


def pct(v: float, digits: int = 1) -> str:
    """A change in percent, green when faster, red when slower."""
    if not np.isfinite(v):
        return "-"
    style = "green" if v < -0.05 else ("red" if v > 0.05 else "white")
    return f"[{style}]{v:+.{digits}f}%[/]"


def _cdf_curves(ctx: Ctx, df: pd.DataFrame) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], str, list[list[str]]]:
    """CDF curves for one window: the one walked through in STEPS 4–8 if captured, else the median saved window."""
    from critiq.metrics import latency_cdf

    arms = (("mq_deadline", "plain mq-deadline"), ("static_map", "class map alone"), ("critiq", "CritiQ"))
    snap = ctx.peek_snapshot()
    rows: list[list[str]] = []
    if snap is not None:
        curves = {label: snap["cdf"][arm] for arm, label in arms if arm in snap["cdf"]}
        base = None
        for arm, label in arms:
            pc = snap["per_class"].get(arm)
            if pc is None:
                continue
            r = pc[pc["class"] == "latency_critical"]
            if r.empty:
                continue
            r = r.iloc[0]
            base = float(r["p99_ms"]) if arm == BASE else base
            rows.append([label, f"{int(r['n']):,}", f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}", f"{r['p99_ms']:.1f}",
                         "-" if arm == BASE or not base else pct(100 * (float(r["p99_ms"]) / base - 1))])
        return curves, f"{snap['device']}, hour {snap['t0_s'] / 3600:.1f} (window of STEPS 4-8)", rows

    rel = paired(df, "main_comparison", "critiq", "latency_critical")
    if rel is None:
        return {}, "", rows
    seg, seed = (rel - rel.median()).abs().idxmin()
    d = df[(df["experiment"] == "main_comparison") & (df["segment"] == seg) & (df["seed"] == seed)
           & (df["class"] == "latency_critical")].set_index("arm")
    curves = {}
    for arm, label in arms:
        if arm not in d.index:
            continue
        p = ctx.research / "results" / "runs" / "main_comparison" / str(d.loc[arm, "run_id"]) / "requests.parquet"
        if not p.is_file():
            ctx.ui.missing(p, "research")
            continue
        curves[label] = latency_cdf(pd.read_parquet(p, columns=["total_us", "eval_cls"]), cls=0, points=200)
        r = d.loc[arm]
        rows.append([label, f"{int(r['n']):,}", f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}", f"{r['p99_ms']:.1f}",
                     "-" if arm == BASE else pct(100 * (float(r["p99_ms"]) / float(d.loc[BASE, "p99_ms"]) - 1))])
    return curves, f"{str(seg).split(':')[-1]} (the median window)", rows


def _missed_targets(ctx: Ctx) -> list[str]:
    """The bullets of the "Missed targets" section of SUMMARY.md."""
    p = ctx.research / "reports" / "SUMMARY.md"
    if not p.is_file():
        ctx.ui.missing(p, "research")
        return []
    m = re.search(r"^## Missed targets\s*\n(.*?)(?=^## |\Z)", p.read_text(encoding="utf-8"), re.S | re.M)
    return [ln[2:].replace("**", "").strip() for ln in (m.group(1).splitlines() if m else []) if ln.startswith("- ")]


def _experiment(ctx: Ctx, name: str) -> dict[str, Any]:
    """The segment definition of a saved experiment for this dataset (``research/experiments/<name>.yaml``)."""
    import yaml

    p = ctx.research / "experiments" / f"{name}.yaml"
    if not p.is_file():
        return {}
    spec = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return next((dict(s) for s in spec.get("segments", []) if s.get("dataset") == ctx.dataset), {})


# -------------------------------------------------------------- 9 results
def results(ctx: Ctx) -> None:
    ui, cfg = ctx.ui, ctx.cfg
    df = ctx.table("per_run_latency")
    sig = ctx.table("significance")
    main = None if df is None else df[df["experiment"] == "main_comparison"]
    n_win = 0 if main is None or main.empty else main[["segment", "seed"]].drop_duplicates().shape[0]
    arms = [] if main is None else [a for a in dict.fromkeys(main["arm"])]
    spec = _experiment(ctx, "main_comparison")
    window = (f"{float(spec['segment_s']) / 60:g} min each, the busiest {100 * float(spec['busy_fraction']):g}%"
              if spec.get("segment_s") and spec.get("busy_fraction") else "see research/experiments")
    ui.io("Answers the question: are urgent (latency-critical) requests faster than under plain mq-deadline?",
          f"saved experiment runs: {n_win} busy windows of the test period ({window}) x {len(arms)} arms; "
          f"per_run_latency: [{0 if df is None else len(df):,} rows]",
          ["every window is replayed under every arm on the same simulated device, with the same requests;",
           "change = P99 of the arm / P99 of plain mq-deadline - 1, window by window (each window is its own "
           "control);", "Wilcoxon signed-rank test over the windows (two-sided)"],
          "median and mean change, windows faster / slower, per class, per scheduler, per ablation")
    if df is None or main is None or main.empty:
        ui.note("no saved experiment results to show; run `python -m critiq.cli run-all --restart-from research`")
        ui.next("STEP 10: the summary.")
        return

    # ------------------------------------------------------------ headline
    lc = {arm: paired(df, "main_comparison", arm, "latency_critical") for arm in ("critiq", "static_map")}
    lines = []
    for arm, label in (("critiq", "mq-deadline + CritiQ"), ("static_map", "mq-deadline + class map alone")):
        rel = lc[arm]
        if rel is None:
            continue
        s = stats(rel)
        p = float("nan")
        if sig is not None:
            row = sig[(sig["arm"] == arm) & (sig["scope"] == "all datasets")]
            p = float(row["wilcoxon_p"].iloc[0]) if len(row) else p
        head = "bold green" if s["median"] < 0 else "bold red"
        lines.append(f"[bold]{label}[/]\n"
                     f"   median change [{head}]{s['median']:+.1f}%[/]    mean {pct(s['mean'])}    "
                     f"[green]faster in {s['better']}[/] / [red]slower in {s['worse']}[/] / unchanged in "
                     f"{s['n'] - s['better'] - s['worse']} of {s['n']} windows\n"
                     f"   best window {pct(s['best'])}    worst window {pct(s['worst'])}    Wilcoxon p = {p:.2g}"
                     + ("  (not chance)" if np.isfinite(p) and p < 0.05 else ""))
    ui.panel("P99 latency of [bold]latency-critical[/] requests, against plain mq-deadline "
             "(busy windows of the test period)\n\n" + "\n\n".join(lines),
             title="HEADLINE", style="green")
    mc = ctx.table("main_comparison")
    if mc is not None:
        g = mc[mc["class"] == "latency_critical"].set_index("arm")
        if "critiq" in g.index and BASE in g.index:
            ui.para(f"pooled over all windows: CritiQ {g.loc['critiq', 'p99_mean_ms']:.0f} ms vs plain mq-deadline "
                    f"{g.loc[BASE, 'p99_mean_ms']:.0f} ms ({g.loc['critiq', 'p99_vs_base_pct']:+.1f}%); a few "
                    "overloaded windows dominate this mean, so the per-window figures above are the fairer measure",
                    style="dim")
    if lc["critiq"] is not None and lc["static_map"] is not None \
            and lc["static_map"].median() <= lc["critiq"].median():
        ui.note(f"honest reading: the fixed class map alone ({lc['static_map'].median():+.1f}%) is at least as good "
                f"at the median as the full system ({lc['critiq'].median():+.1f}%): the gain comes from "
                "recognising the class.")

    if lc["critiq"] is not None:
        ui.blank()
        charts.per_window(ctx, lc["critiq"].to_numpy(), "CritiQ")

    curves, where, rows = _cdf_curves(ctx, df)
    if curves:
        ui.blank()
        charts.cdf(ctx, curves, where)
        if rows:
            ui.table(["this window, latency-critical", "requests", "P50 ms", "P95 ms", "P99 ms", "P99 vs mq-deadline"],
                     rows)

    # ------------------------------------------------- who gains, who pays
    ui.sub("Who gains and who pays (P99 change vs plain mq-deadline, per window; negative = faster):")
    rows, med = [], {"class map alone": [], "CritiQ": []}
    labels = []
    for cls in CLASS_ORDER:
        a, b = paired(df, "main_comparison", "static_map", cls), paired(df, "main_comparison", "critiq", cls)
        if a is None or b is None:
            continue
        sa, sb = stats(a), stats(b)
        labels.append(cls.replace("_", "-"))
        med["class map alone"].append(sa["median"])
        med["CritiQ"].append(sb["median"])
        rows.append([("[bold]" + cls.replace("_", "-") + "[/]") if cls == "latency_critical" else cls.replace("_", "-"),
                     str(sb["n"]), pct(sa["median"]), pct(sa["mean"]), f"{sa['better']}/{sa['worse']}",
                     pct(sb["median"]), pct(sb["mean"]), f"{sb['better']}/{sb['worse']}"])
    ui.table(["request class", "n", "map median", "map mean", "faster/slower", "CritiQ median", "CritiQ mean",
              "faster/slower"], rows)
    ui.print("   map = mq-deadline + the fixed class map alone; n = windows that contain the class", style="dim")
    if labels:
        ui.blank()
        charts.grouped(ctx, labels, med, "Median P99 change per request class, in % (below zero = faster)",
                       "who_gains_who_pays", "median change in %")
        pay = [(c, m) for c, m in zip(labels, med["CritiQ"], strict=True) if m > 0.05 and c != "all"]
        if pay:
            ui.note("the cost is real: " + ", ".join(f"{c} {m:+.1f}%" for c, m in pay)
                    + " at the median. Background work waits so that urgent work does not.")

    # ---------------------------------------------------- other schedulers
    others = [(a, paired(df, "main_comparison", a, "latency_critical")) for a in ("noop", "kyber", "bfq",
                                                                                 "static_map", "critiq")]
    others = [(a, stats(r)) for a, r in others if r is not None]
    if others:
        ui.sub("The other Linux schedulers in the same simulator (latency-critical P99 vs plain mq-deadline):")
        ui.table(["scheduler", "median change", "mean change", "faster / slower"],
                 [[ARM_LABEL[a] if a in ("noop", "kyber", "bfq") else f"mq-deadline + {ARM_LABEL[a]}",
                   pct(s["median"]), pct(s["mean"]), f"{s['better']} / {s['worse']}"] for a, s in others])
        ui.blank()
        charts.diverging(ctx, [ARM_LABEL[a] for a, _ in others], [s["median"] for _, s in others],
                         "Latency-critical P99 vs plain mq-deadline, median change per window:", "other_schedulers")
        worse = [ARM_LABEL[a] for a, s in others if a in ("noop", "kyber", "bfq") and s["median"] > 0]
        if worse:
            ui.para(f"{', '.join(worse)}: all slower than mq-deadline here, which is why mq-deadline is the "
                    "baseline to beat and the scheduler CritiQ drives", style="dim")

    # --------------------------------------------------------- typical load
    typ = [(cls, arm, paired(df, "typical_load", arm, cls)) for cls in ("latency_critical", "all")
           for arm in ("static_map", "critiq")]
    typ = [(c, a, stats(r)) for c, a, r in typ if r is not None]
    if typ:
        ui.sub("Typical load (randomly chosen windows of the test period, not the busiest):")
        ui.table(["request class", "arm", "windows", "median change", "mean change", "faster / slower",
                  "worst window"],
                 [[c.replace("_", "-"), ARM_LABEL[a], str(s["n"]), pct(s["median"], 2), pct(s["mean"]),
                   f"{s['better']} / {s['worse']}", pct(s["worst"])] for c, a, s in typ], left=2)
        t = next((s for c, a, s in typ if c == "latency_critical" and a == "critiq"), None)
        if t is not None and abs(t["median"]) < 0.5:
            ui.para("most random windows are lightly loaded: with no queue there is nothing to reorder, so "
                    "the median change is about zero", style="dim")

    # ------------------------------------------------------------ ablations
    abl = {a: paired(df, "ablations", a, "latency_critical") for a, _ in ABLATIONS}
    abl = {a: stats(r) for a, r in abl.items() if r is not None}
    if abl:
        ui.sub("Ablations: CritiQ with one part removed or swapped (latency-critical P99 vs plain mq-deadline):")
        worst_limit = 20.0
        rows = []
        for a, what in ABLATIONS:
            if a not in abl:
                continue
            s = abl[a]
            worst = f"[bold white on red] {s['worst']:+.0f}% [/]" if s["worst"] > worst_limit else pct(s["worst"])
            rows.append([f"[bold]{a}[/]" if a == "critiq" else a, what, pct(s["median"]), pct(s["mean"]),
                         f"{s['better']}/{s['worse']}", pct(s["best"]), worst])
        ui.table(["arm", "what is different", "median", "mean", "faster/slower", "best", "worst"], rows, left=2)
        ui.print(f"   best / worst = the best and the worst single window; red box = a window made more than "
                 f"{worst_limit:.0f}% slower", style="dim")
        full = abl.get("critiq")
        takeaways = []
        if full and "no_guard" in abl:
            g = abl["no_guard"]
            takeaways.append(
                f"Safety: without the Guard the worst window is {g['worst']:+.0f}% (with it {full['worst']:+.1f}%), "
                f"while the median hardly moves ({g['median']:+.1f}% vs {full['median']:+.1f}%)."
                if g["worst"] > full["worst"] + 5 else
                f"Removing the Guard did not make the worst window worse ({g['worst']:+.1f}% vs "
                f"{full['worst']:+.1f}%).")
        if full and "rf_classifier" in abl:
            r = abl["rf_classifier"]
            takeaways.append(
                f"Classifier: with the Random Forest the mean is {r['mean']:+.1f}% and the worst window "
                f"{r['worst']:+.0f}%; the Trace Transformer gives {full['mean']:+.1f}% and {full['worst']:+.1f}%."
                if r["mean"] > full["mean"] else
                f"The Random Forest classifier does as well as the Trace Transformer here ({r['mean']:+.1f}% vs "
                f"{full['mean']:+.1f}% mean).")
        if full and "static_map" in abl:
            m = abl["static_map"]
            takeaways.append(
                f"Policy: the fixed class map alone reaches {m['median']:+.1f}% (CritiQ {full['median']:+.1f}%): "
                "the learned policy does not beat it; most of the gain is knowing the class."
                if m["median"] <= full["median"] else
                f"Policy: the learned policy ({full['median']:+.1f}%) beats the fixed class map ({m['median']:+.1f}%).")
        for i, t in enumerate(takeaways, start=1):
            ui.para(f"[bold]{i}.[/] {t}")

    # ----------------------------------------------------------- robustness
    rob = ctx.table("robustness")
    if rob is not None and len(rob):
        tol = float(cfg.eval.safety_tolerance) if "safety_tolerance" in cfg.eval else None
        ui.sub("Robustness: never worse than plain mq-deadline"
               + (f" + {100 * tol:g}% tolerance:" if tol is not None else ":"))
        rows = []
        for r in rob.itertuples(index=False):
            state = str(r[3])
            count = f" {int(r.passed)}/{int(r.segments)}"
            badge = (f"[black on green] PASS{count} [/]" if state == "True" else f"[white on red] FAIL{count} [/]"
                     if state == "False" else "[black on yellow] NOT RUN [/]")
            rows.append([r.test, ROBUSTNESS.get(r.test, ""), badge,
                         str(r.detail).replace("CritiQ/mq-deadline P99 ratio", "P99 ratio")])
        ui.table(["test", "situation", "result", "detail"], rows, left=4)
        ui.para("P99 ratio = CritiQ / plain mq-deadline in the worst window (1.000 = identical); NOT RUN = this "
                "dataset has no such segments", style="dim")

    missed = _missed_targets(ctx)
    if missed:
        ui.sub("Targets that were NOT met (reported, not hidden):")
        for m in missed:
            ui.note(m)
        ui.print("   full list of limitations: research/reports/SUMMARY.md, section \"Limitations\"", style="dim")
    ui.next("STEP 10: the whole project on one screen.")


# -------------------------------------------------------------- 10 summary
def summary(ctx: Ctx) -> None:
    from critiq.traces import holdout_traces, processed_dir

    ui, cfg = ctx.ui, ctx.cfg
    vol_dir = processed_dir(cfg, ctx.dataset, volumes=True)
    volumes, devs = ctx.volumes(), ctx.devices()
    n_req = sum(int(ctx.json(vol_dir / f"{v}_meta.json").get("rows_valid", 0)) for v in volumes)
    seq, vae, mlp = ctx.report("seq"), ctx.report("vae"), ctx.report("mlp")
    over = ctx.table("overhead")
    df = ctx.table("per_run_latency")

    def tier_ms(name: str) -> str:
        if over is None:
            return "-"
        r = over[over["tier"] == name]
        return f"{float(r['mean_ms'].iloc[0]):.1f} ms per cycle" if len(r) else "-"

    full = guard = None
    if df is not None:
        r = paired(df, "main_comparison", "critiq", "latency_critical")
        full = stats(r) if r is not None else None
        r = paired(df, "ablations", "no_guard", "latency_critical")
        guard = stats(r) if r is not None else None
    held = [d for d in devs if d in holdout_traces(cfg, ctx.dataset)]
    down = f" {ui.sym('to')}"
    params = sum(p.numel() for p in ctx.client().bundle.seq.parameters()) if _has_seq(ctx) else seq.get("parameters")
    rows = [
        ["DATASET", f"{len(volumes)} MSR Cambridge volumes, one week", f"{n_req:,} requests" if n_req else "-"],
        [f"{down} DEVICES", f"{len(devs)} shared devices ({len(held)} held out for testing)",
         "time split " + " / ".join(f"{100 * float(cfg.split[k]):.0f}%" for k in ("train", "val", "test"))],
        [f"{down} [1] OBSERVER", f"12 features + {fs.SEQ_LEN} tokens per workload, 60 system stats",
         tier_ms("t1_observer")],
        [f"{down} [2] CLASSIFIER", "Trace Transformer" + (f", {int(params):,} parameters" if params else ""),
         f"macro-F1 {seq['macro_f1']:.3f} (test period)" if seq else "-"],
        [f"{down} [3] FINGERPRINTER", f"beta-VAE 60 {ui.sym('to')} {fs.FINGERPRINT_DIM}, 8 known load patterns",
         f"silhouette {vae['silhouette']:.3f}, {vae['active_units']}/{fs.FINGERPRINT_DIM} units active"
         if vae else "-"],
        [f"{down} [4] GUARD", "9 rules, modes FULL / CLASS_ONLY / BYPASS",
         f"worst window {full['worst']:+.1f}% (without: {guard['worst']:+.0f}%)" if full and guard else "-"],
        [f"{down} [5] POLICY", "MLP 38-64-32-4, trained on what-if simulation labels",
         f"accuracy {mlp['accuracy']:.3f} (validation)" if mlp else "-"],
        [f"{down} [6] ACTUATOR", "priority -> mq-deadline class (only changes are sent)", tier_ms("t6_actuator")],
        [f"{down} [7] FEEDBACK", "latency per request; starvation promotion",
         f"all tiers {tier_ms('total').replace(' per cycle', '')} of {cfg.cycle_ms:.0f} ms"],
    ]
    ui.sub("The pipeline, with what each block measured:")
    ui.table(["block", "what it is", "measured"], rows, left=3)
    if full:
        ui.panel(f"[bold]RESULT[/]  latency-critical P99 vs plain mq-deadline: median "
                 f"[bold green]{full['median']:+.1f}%[/], faster in [bold]{full['better']} of {full['n']}[/] busy "
                 f"windows, slower in {full['worse']}", style="green")

    ui.sub("In three lines:")
    ui.print(f"   [bold]Built[/]   a complete, reproducible pipeline from {n_req:,} real disk requests to "
             "priorities on mq-deadline,")
    ui.print("           with three models, none of them the Random Forest or DQN of the inspiration paper.")
    if full:
        ui.print(f"   [bold]Shown[/]   urgent requests get faster than under plain mq-deadline in {full['better']} of "
                 f"{full['n']} busy windows (median {full['median']:+.1f}%);")
        ui.print("           background I/O pays for it, and the Guard keeps the worst case small.")
    ui.print("   [bold yellow]Honest[/]  this is a trace-driven simulation, not a live kernel; the disk model missed "
             "its calibration target;")
    ui.print("           the fixed class map alone does about as well as the learned policy.")

    ui.sub("Where to look next:")
    root = ctx.research.parent
    for what, where in (("the full write-up", "PROJECT_DOCUMENTATION.md (repository root)"),
                        ("all results in one file", ctx.research / "reports" / "SUMMARY.md"),
                        ("every table shown here (CSV + Markdown)", ctx.tables_dir),
                        ("the figures for the report", ctx.research / "results" / "figures"),
                        ("the interactive view", "python -m critiq.cli dashboard"),
                        ("the trained models", f"huggingface.co/{cfg.huggingface.model_repo}")):
        try:
            where = where.relative_to(root) if hasattr(where, "relative_to") else where
        except ValueError:
            pass
        ui.print(f"   {what:<42} {where}")


def _has_seq(ctx: Ctx) -> bool:
    try:
        return ctx.client().bundle.seq is not None
    except Exception:  # noqa: BLE001 - no pulled models
        return False


def result_line(ctx: Ctx) -> dict[str, Any] | None:
    """The headline numbers (used by the closing line of the walkthrough)."""
    df = ctx.table("per_run_latency")
    r = None if df is None else paired(df, "main_comparison", "critiq", "latency_critical")
    return stats(r) if r is not None else None
