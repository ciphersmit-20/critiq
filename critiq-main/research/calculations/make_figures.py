"""Regenerate every figure (PNG + PDF, 300 dpi, serif) into ``research/results/figures``.

Each figure is skipped with a log message when its input does not exist yet.
t-SNE and OOD-score figures are produced in Colab (notebook 02); they are copied
from the pulled model snapshot (``vae/figures``).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import CRITIQ_ARM, figures_dir, get_cfg, log, runs, tables_dir  # noqa: E402

from critiq.hub.pull_models import current_models  # noqa: E402
from critiq.inference.contract import CLASSES, PRIORITIES  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "figure.dpi": 100})
ARM_ORDER = ["noop", "kyber", "bfq", "mq_deadline", "static_map", "critiq"]
MODE_Y = {"BYPASS": 0, "CLASS_ONLY": 1, "FULL": 2}


def save(fig, out: Path, name: str) -> None:  # noqa: ANN001
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    log.info("figure %s", name)


def table(cfg, name: str) -> pd.DataFrame | None:  # noqa: ANN001
    p = tables_dir(cfg) / f"{name}.csv"
    return pd.read_csv(p) if p.is_file() else None


def report(cfg, comp: str) -> dict | None:  # noqa: ANN001
    p = cfg.resolve_path("research") / "results" / "model_reports" / f"{comp}_metrics.json"
    return json.loads(p.read_text()) if p.is_file() else None


def fig_calibration(cfg, out) -> None:  # noqa: ANN001
    p = cfg.resolve_path("research") / "results" / "runs" / "calibration" / "scatter.parquet"
    if not p.is_file():
        return log.info("skip calibration_scatter: run `critiq calibrate`")
    df = pd.read_parquet(p)
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for host, g in df.groupby("host"):
        ax.scatter(g["recorded_us"] / 1000, g["simulated_us"] / 1000, s=2, alpha=0.4, label=host)
    both = df[["recorded_us", "simulated_us"]] / 1000
    lim = [max(1e-3, both.min().min()), both.max().max()]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="recorded latency (ms)", ylabel="simulated latency (ms)",
           title="Simulator calibration (MSR, noop)")
    if df["host"].nunique() <= 12:
        ax.legend(fontsize=6, markerscale=3)
    save(fig, out, "calibration_scatter")


def fig_confusion(cm: list, labels: list[str], title: str, out: Path, name: str) -> None:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    ax.grid(False)
    save(fig, out, name)


def fig_models(cfg, out) -> None:  # noqa: ANN001
    seq = report(cfg, "seq")
    if seq and "confusion_matrix" in seq:
        fig_confusion(seq["confusion_matrix"], [c.replace("_", " ") for c in CLASSES],
                      "Trace Transformer confusion matrix", out, "classifier_confusion_matrix")
    rf = report(cfg, "rf")
    if rf and "confusion_matrix" in rf and "feature_importance" in rf:
        fig_confusion(rf["confusion_matrix"], [c.replace("_", " ") for c in CLASSES], "RF confusion matrix", out,
                      "rf_confusion_matrix")
        imp = pd.Series(rf["feature_importance"]).sort_values()
        fig, ax = plt.subplots(figsize=(3.5, 3))
        imp.plot.barh(ax=ax, color="#4c72b0")
        ax.set(xlabel="mean decrease in impurity", title="RF feature importance")
        save(fig, out, "rf_feature_importance")
    else:
        log.info("skip RF figures: no rf_metrics.json (critiq hub pull-models)")
    mlp = report(cfg, "mlp")
    if mlp and "confusion_matrix" in mlp:
        fig_confusion(mlp["confusion_matrix"], list(PRIORITIES), "Policy MLP confusion matrix", out,
                      "mlp_confusion_matrix")
    info = current_models(cfg)
    for name in ("vae_tsne", "vae_ood_scores"):
        copied = False
        if info:
            for ext in ("png", "pdf"):
                src = Path(info["path"]) / "vae" / "figures" / f"{name}.{ext}"
                if src.is_file():
                    shutil.copyfile(src, out / f"{name}.{ext}")
                    copied = True
        if not copied:
            log.info("skip %s: not in the pulled model snapshot (made by notebook 02)", name)


def fig_latency_cdf(cfg, out) -> None:  # noqa: ANN001
    meta = runs(cfg, "main_comparison")
    if meta.empty:
        return
    rng = np.random.default_rng(int(cfg.seed))
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for arm in [a for a in ARM_ORDER if a in set(meta["arm"])]:
        lat = []
        for p in meta.loc[meta["arm"] == arm, "path"]:
            r = pd.read_parquet(Path(p) / "requests.parquet", columns=["total_us", "eval_cls"])
            lat.append(r.loc[r["eval_cls"] == 0, "total_us"].to_numpy() / 1000)
        x = np.concatenate(lat) if lat else np.empty(0)
        x = x[np.isfinite(x)]
        if len(x) > 200_000:
            x = rng.choice(x, 200_000, replace=False)
        if len(x):
            x = np.sort(x)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=arm, lw=1.4 if arm == CRITIQ_ARM else 0.9)
    ax.set(xscale="log", xlabel="latency (ms)", ylabel="CDF", title="Latency-critical requests")
    ax.legend(fontsize=6)
    save(fig, out, "latency_cdf_critical")


def fig_p99(cfg, out) -> None:  # noqa: ANN001
    t = table(cfg, "main_comparison")
    if t is None:
        return
    classes = [c for c in [*CLASSES, "all"] if c in set(t["class"])]
    arms = [a for a in ARM_ORDER if a in set(t["arm"])]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    w = 0.8 / max(len(arms), 1)
    for i, arm in enumerate(arms):
        g = t[t["arm"] == arm].set_index("class").reindex(classes)
        err = np.vstack([g["p99_mean_ms"] - g["p99_ci_lo_ms"], g["p99_ci_hi_ms"] - g["p99_mean_ms"]])
        ax.bar(np.arange(len(classes)) + i * w, g["p99_mean_ms"], w, yerr=np.nan_to_num(err), capsize=2, label=arm)
    ax.set_xticks(np.arange(len(classes)) + w * (len(arms) - 1) / 2, [c.replace("_", "\n") for c in classes])
    ax.set(ylabel="P99 latency (ms)", yscale="log", title="P99 by class and scheduler (95% bootstrap CI)")
    ax.legend(fontsize=6, ncol=len(arms), loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    save(fig, out, "p99_by_scheduler_per_class")


def fig_throughput_fairness(cfg, out) -> None:  # noqa: ANN001
    t = table(cfg, "fairness_throughput")
    if t is None:
        return
    t = t.set_index("arm").reindex([a for a in ARM_ORDER if a in set(t["arm"])])
    for col, name, label in (("mb_s", "throughput_by_scheduler", "throughput (MB/s)"),
                             ("jain", "fairness_by_scheduler", "Jain's fairness index")):
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        ax.bar(t.index, t[col], color=["#dd8452" if a == CRITIQ_ARM else "#4c72b0" for a in t.index])
        ax.set(ylabel=label)
        ax.tick_params(axis="x", rotation=45)
        if col == "jain":
            ax.set_ylim(0, 1)
        save(fig, out, name)


def fig_guard_timeline(cfg, out) -> None:  # noqa: ANN001
    meta = runs(cfg, "main_comparison")
    if meta.empty or CRITIQ_ARM not in set(meta["arm"]):
        return
    p = Path(meta.loc[meta["arm"] == CRITIQ_ARM, "path"].iloc[0])
    c = pd.read_parquet(p / "cycles.parquet", columns=["t_end_us", "mode"])
    fig, ax = plt.subplots(figsize=(7, 1.8))
    ax.step(c["t_end_us"] / 1e6, c["mode"].map(MODE_Y), where="post", lw=0.8)
    ax.set_yticks(list(MODE_Y.values()), list(MODE_Y))
    ax.set(xlabel="time in segment (s)", title=f"Guard mode timeline ({p.name.split('__')[1]})")
    save(fig, out, "guard_mode_timeline")


def fig_ablation(cfg, out) -> None:  # noqa: ANN001
    t = table(cfg, "ablations")
    if t is None:
        return
    cls = "latency_critical" if "latency_critical" in set(t["class"]) else "all"
    g = t[t["class"] == cls].set_index("arm")
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    err = np.vstack([g["p99_mean_ms"] - g["p99_ci_lo_ms"], g["p99_ci_hi_ms"] - g["p99_mean_ms"]])
    ax.bar(g.index, g["p99_mean_ms"], yerr=np.nan_to_num(err), capsize=2)
    ax.tick_params(axis="x", rotation=45)
    ax.set(ylabel=f"P99 {cls.replace('_', ' ')} (ms)", title="Ablations")
    save(fig, out, "ablation_p99")


def fig_robustness(cfg, out) -> None:  # noqa: ANN001
    t = table(cfg, "robustness_segments")
    if t is None:
        return
    tests = list(dict.fromkeys(t["test"]))
    fig, ax = plt.subplots(figsize=(5, 2.6))
    for i, name in enumerate(tests):
        g = t[t["test"] == name]
        ax.scatter(np.full(len(g), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(g)), g["ratio"],
                   c=np.where(g["pass"], "#55a868", "#c44e52"), s=12)
    ax.axhline(1 + float(cfg.eval.safety_tolerance), color="k", ls="--", lw=0.8, label="safety limit")
    ax.set_xticks(range(len(tests)), [n.replace("_", "\n") for n in tests])
    ax.set(ylabel="CritiQ P99 / mq-deadline P99", title="Robustness")
    ax.legend(fontsize=6)
    save(fig, out, "robustness_summary")


def fig_overhead(cfg, out) -> None:  # noqa: ANN001
    t = table(cfg, "overhead")
    if t is None:
        return
    t = t[t["tier"] != "total"]
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.bar(t["tier"], t["mean_ms"], label="mean")
    ax.scatter(t["tier"], t["p99_ms"], color="k", marker="_", s=120, label="P99")
    ax.tick_params(axis="x", rotation=45)
    ax.set(ylabel="ms per cycle", title="Per-tier overhead")
    ax.legend(fontsize=6)
    save(fig, out, "tier_overhead")


def main() -> int:
    cfg = get_cfg()
    out = figures_dir(cfg)
    for f in (fig_calibration, fig_models, fig_latency_cdf, fig_p99, fig_throughput_fairness, fig_guard_timeline,
              fig_ablation, fig_robustness, fig_overhead):
        f(cfg, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
