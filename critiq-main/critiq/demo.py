"""``critiq demo``: a short terminal walkthrough of the finished project.

Prints, in plain text:

1. what has been built and run (pipeline stages, trained models);
2. one **live** comparison on a busy window of a shared device — plain
   mq-deadline, mq-deadline with the static class map, and mq-deadline with
   CritiQ — simulated on the spot with the pulled models;
3. the saved overall result over all evaluation windows.

Nothing is written to the research folder; the live run is for showing only.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import CLASSES
from critiq.metrics import per_class_percentiles

WIDTH = 78
CLASS_ROWS = ("latency_critical", "interactive", "throughput", "maintenance", "system", "all")
PRIORITY_CLASS = {0: "real-time", 1: "best-effort", 2: "best-effort", 3: "idle"}


def _rule(title: str = "") -> None:
    print()
    print(("== " + title + " ").ljust(WIDTH, "=") if title else "=" * WIDTH)


def _table(rows: list[list[str]], header: list[str], text_columns: int = 1) -> None:
    """Print an aligned table; the first ``text_columns`` columns are left-aligned, the rest right-aligned."""
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def fmt(cells: list[str]) -> str:
        return "  ".join(str(c).ljust(w) if i < text_columns else str(c).rjust(w)
                         for i, (c, w) in enumerate(zip(cells, widths, strict=True)))

    print("  " + fmt(header))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + fmt(r))


def _pct(new: float, base: float) -> str:
    if not np.isfinite(new) or not np.isfinite(base) or base <= 0:
        return "-"
    return f"{100 * (new / base - 1):+.1f}%"


def _stages(cfg: Config) -> None:
    from critiq.run_all import STAGES

    state_path = cfg.resolve_path("processed").parent / "run_all_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    done = [s for s in STAGES if state.get(s, {}).get("done")]
    print(f"  Pipeline stages finished: {len(done)} of {len(STAGES)}")
    for s in STAGES:
        info = state.get(s, {})
        mark = "skipped" if info.get("skipped") else ("done" if info.get("done") else "not run")
        print(f"    {s:<10} {mark:<8} {info.get('at', '')}")


def _models(cfg: Config) -> None:
    reports = cfg.resolve_path("research") / "results" / "model_reports"

    def load(name: str) -> dict[str, Any]:
        p = reports / f"{name}_metrics.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    seq, vae, mlp = load("seq"), load("vae"), load("mlp")
    rows = []
    if seq:
        rows.append(["Tier 2  Trace Transformer (classifier)", f"{seq.get('parameters', 0):,} parameters",
                     f"macro-F1 {seq.get('macro_f1', float('nan')):.3f}, "
                     f"latency-critical recall {seq.get('latency_critical_recall', float('nan')):.3f}"])
    if vae:
        rows.append(["Tier 3  beta-VAE (fingerprint + anomaly check)", "32-dim fingerprint",
                     f"flags {100 * vae.get('ood_flag_rate_test', float('nan')):.1f}% of test rows as unfamiliar"])
    if mlp:
        rows.append(["Tier 5  Policy MLP (priority per workload)", "38 -> 64 -> 32 -> 4",
                     f"accuracy {mlp.get('accuracy', float('nan')):.3f}"])
    if rows:
        _table(rows, ["model", "size", "quality on held-out data"], text_columns=3)
    else:
        print("  (no model reports found: run `critiq hub pull-models` or `critiq run-all`)")
    print(f"  Models on Hugging Face: {cfg.huggingface.model_repo}")


def _live(cfg: Config, dataset: str, device: str, seed: int, duration_s: float) -> None:
    from critiq.inference.hub_local import HubLocalClient
    from critiq.pipeline import reference_class_tags, run_critiq
    from critiq.segments import seeded_segment

    client = HubLocalClient(cfg)
    seg = seeded_segment(cfg, dataset, device, "test", duration_s, seed, "busy", 0.1)
    start_s = float(seg.name.split("@")[1].rstrip("s"))
    keys = seg.actor_map.set_index("actor_id")["actor_key"].astype(str).to_dict()
    print(f"  Device {device}: {seg.n_actors} workloads sharing a {seg.spindles}-disk array")
    print(f"  Window: {duration_s / 60:.0f} minutes starting {start_s / 3600:.1f} h into the week "
          f"(one of the busiest 10% of the test period), {len(seg.events):,} requests")
    tags = reference_class_tags(cfg, seg, client)

    seen: dict[int, Counter] = {a: Counter() for a in keys}
    prio: dict[int, Counter] = {a: Counter() for a in keys}

    def grab(row: dict[str, Any]) -> None:
        for d in row["decisions"]:
            seen[d.actor_id][d.stable_class] += 1
        for a, p in row["priorities"].items():
            prio[a][p] += 1

    arms = [("plain mq-deadline", "baseline", None), ("+ static class map", "static_map", None),
            ("+ CritiQ", "critiq", grab)]
    results = {}
    for label, policy, hook in arms:
        t = time.time()
        res = run_critiq(seg, cfg, None if policy == "baseline" else client, policy=policy, eval_classes=tags,
                         on_cycle=hook)
        results[label] = res
        print(f"    simulated {label:<20} in {time.time() - t:4.1f} s")

    print()
    print("  What CritiQ saw (Trace Transformer class per workload, and the priority it set most often):")
    rows = []
    for a, key in sorted(keys.items()):
        n_req = int((seg.events["actor_id"] == a).sum())
        cls = seen[a].most_common(1)
        pr = prio[a].most_common(1)
        rows.append([key, f"{n_req:,}", CLASSES[cls[0][0]] if cls and cls[0][0] >= 0 else "(too quiet to classify)",
                     f"P{pr[0][0]} ({PRIORITY_CLASS[pr[0][0]]})" if pr else "P2 (best-effort)"])
    _table([[r[0], r[2], r[3], r[1]] for r in rows],
           ["workload", "class (most cycles)", "priority (most cycles)", "requests"], text_columns=3)

    base = per_class_percentiles(results["plain mq-deadline"].requests, [99]).set_index("class")
    stat = per_class_percentiles(results["+ static class map"].requests, [99]).set_index("class")
    crit = per_class_percentiles(results["+ CritiQ"].requests, [99]).set_index("class")
    print()
    print("  99th-percentile latency in this window (ms; lower is better):")
    rows = []
    for c in CLASS_ROWS:
        if c not in base.index:
            continue
        b = float(base.at[c, "p99_ms"])
        s = float(stat.at[c, "p99_ms"]) if c in stat.index else float("nan")
        k = float(crit.at[c, "p99_ms"]) if c in crit.index else float("nan")
        rows.append([c.replace("_", "-") + (" requests" if c != "all" else " requests together"),
                     f"{int(base.at[c, 'n']):,}", f"{b:.1f}", f"{s:.1f}", _pct(s, b), f"{k:.1f}", _pct(k, b)])
    _table(rows, ["class", "requests", "plain", "static map", "change", "CritiQ", "change"])
    share = results["+ CritiQ"].meta.get("mode_share", {})
    print()
    print("  Guard decisions in this window: " + ", ".join(
        f"{m} {100 * share.get(m, 0):.0f}%" for m in ("FULL", "CLASS_ONLY", "BYPASS")))
    print("    FULL = policy network decides, CLASS_ONLY = class map only, BYPASS = CritiQ stands aside")


def _saved(cfg: Config) -> None:
    tables = cfg.resolve_path("research") / "results" / "tables"
    sig, runs = tables / "significance.csv", tables / "per_run_latency.csv"
    if not sig.is_file() or not runs.is_file():
        print("  (no saved experiment results yet: run `critiq run-all`)")
        return
    s = pd.read_csv(sig)
    s = s[s["scope"] == "all datasets"].set_index("arm")
    rows = []
    for arm, label in (("critiq", "mq-deadline + CritiQ"), ("static_map", "mq-deadline + static class map")):
        if arm in s.index:
            r = s.loc[arm]
            rows.append([label, f"{r.median_rel_change_pct:+.1f}%", f"{r.mean_rel_change_pct:+.1f}%",
                         f"{int(r.wins)} / {int(r.losses)} of {int(r.pairs)}", f"{r.wilcoxon_p:.1e}"])
    print("  Latency-critical P99 against plain mq-deadline, busiest windows of the test period:")
    _table(rows, ["scheduler", "median", "mean", "better / worse", "Wilcoxon p"])
    df = pd.read_csv(runs)
    df = df[df["experiment"] == "main_comparison"]
    rows = []
    for cls in ("interactive", "maintenance", "system", "all"):
        w = df[df["class"] == cls].pivot_table(index=["segment", "seed"], columns="arm", values="p99_ms")
        if "critiq" in w and "mq_deadline" in w:
            rel = (w["critiq"] / w["mq_deadline"] - 1).dropna() * 100
            rows.append([cls, f"{rel.median():+.1f}%", f"{rel.mean():+.1f}%"])
    if rows:
        print()
        print("  The price, CritiQ against plain mq-deadline (P99 per window):")
        _table(rows, ["class", "median", "mean"])
    print()
    print(f"  Full report: {cfg.resolve_path('research') / 'reports' / 'SUMMARY.md'}")


def run_demo(cfg: Config, dataset: str = "msr", device: str | None = None, seed: int | None = None,
             duration_s: float = 600.0, live: bool = True) -> int:
    """Print the walkthrough; returns a process exit code."""
    from critiq.traces import list_traces

    logging.getLogger().setLevel(logging.WARNING)
    print("=" * WIDTH)
    print("  CritiQ v2 - learned disk I/O prioritisation (trace-driven simulation)")
    print("  When several workloads share a disk, recognise the latency-sensitive")
    print("  ones and serve them first, on top of the Linux mq-deadline scheduler.")
    print("=" * WIDTH)

    _rule("1. What has been built and run")
    _stages(cfg)
    devices = list_traces(cfg, dataset)
    print(f"  Data: real MSR Cambridge block traces, replayed on {len(devices)} shared devices: {', '.join(devices)}")
    print()
    _models(cfg)

    if live:
        if not devices:
            print("\n  No devices found; run `critiq run-all` first.")
            return 1
        device = device or ("mix_b" if "mix_b" in devices else devices[0])
        if device not in devices:
            print(f"\n  Unknown device {device!r}; choose one of: {', '.join(devices)}")
            return 2
        _rule("2. Live comparison on one busy window")
        _live(cfg, dataset, device, int(seed if seed is not None else cfg.eval.seeds[0]), duration_s)
        print()
        print("  This is one window. The overall result over every evaluation window is below.")

    _rule("3. Overall result (saved experiments)")
    _saved(cfg)
    print("=" * WIDTH)
    return 0
