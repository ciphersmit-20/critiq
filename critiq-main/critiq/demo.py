"""``critiq demo``: the project as a walk through its pipeline, in plain text.

1. **Input** — the dataset: the raw trace files and their sizes, the shared
   devices built from them, and how the week is split for training and testing.
2. **The pipeline, tier by tier** — one busy window is simulated live with the
   pulled models, and one real 500 ms cycle of it is printed as
   *what goes into each tier → what comes out*, Tier 1 to Tier 7.
3. **Output** — the latency of every request class under plain mq-deadline,
   the static class map and CritiQ in that window, then the saved result over
   all evaluation windows.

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
from critiq.inference.contract import ACTOR_FEATURES, CLASSES, SYSTEM_STATS
from critiq.inference.contract import feature_spec as fs
from critiq.metrics import per_class_percentiles

WIDTH = 96
CLASS_ROWS = ("latency_critical", "interactive", "throughput", "maintenance", "system", "all")
PRIORITY_CLASS = {0: "real-time", 1: "best-effort", 2: "best-effort", 3: "idle"}
JUMP_STEPS = ("64 KB", "1 MB", "16 MB", "256 MB", "4 GB")
GAP_NAMES = ("first request", "<0.1 ms", "<1 ms", "<10 ms", "<100 ms", "<1 s", "<10 s", ">=10 s")


# ------------------------------------------------------------------ printing
def _rule(title: str) -> None:
    print()
    print(("== " + title + " ").ljust(WIDTH, "="))


def _tier(n: int, name: str, what: str) -> None:
    print()
    print(f"  -- Tier {n}: {name} " + "-" * max(4, WIDTH - 16 - len(name)))
    print(f"     {what}")


def _io(kind: str, text: str) -> None:
    print(f"     {kind:<6} {text}")


def _table(rows: list[list[str]], header: list[str], text_columns: int = 1, indent: int = 2) -> None:
    """Print an aligned table; the first ``text_columns`` columns are left-aligned, the rest right-aligned."""
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def fmt(cells: list[str]) -> str:
        return "  ".join(str(c).ljust(w) if i < text_columns else str(c).rjust(w)
                         for i, (c, w) in enumerate(zip(cells, widths, strict=True)))

    pad = " " * indent
    print(pad + fmt(header))
    print(pad + "  ".join("-" * w for w in widths))
    for r in rows:
        print(pad + fmt(r))


def _pct(new: float, base: float) -> str:
    if not np.isfinite(new) or not np.isfinite(base) or base <= 0:
        return "-"
    return f"{100 * (new / base - 1):+.1f}%"


def _cls(c: int) -> str:
    return CLASSES[int(c)].replace("_", "-") if 0 <= int(c) < len(CLASSES) else "none yet"


def _prio(p: int) -> str:
    return f"P{int(p)} ({PRIORITY_CLASS[int(p)]})"


def _load(path: Any) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def describe_token(row: Any) -> str:
    """One request token ``[op, size, jump, gap]`` in words."""
    op, size, jump, gap = (int(v) for v in row)
    lo = 2 ** (size + fs.SIZE_LOG2_MIN)
    size_txt = (f"{lo // 1024} KB+" if lo >= 1024 else f"{lo} B+") if size < fs.TOKEN_VOCAB[1] - 1 else ">=1 MB"
    if jump == 0:
        jump_txt = "first request"
    elif jump == 1:
        jump_txt = "sequential"
    else:
        k = (jump - 2) % (len(JUMP_STEPS) + 1)
        direction = "forward" if jump - 2 <= len(JUMP_STEPS) else "back"
        jump_txt = f"{direction} " + (f"<={JUMP_STEPS[k]}" if k < len(JUMP_STEPS) else f">{JUMP_STEPS[-1]}")
    return f"{'write' if op else 'read'} {size_txt}, {jump_txt}, gap {GAP_NAMES[gap]}"


# ------------------------------------------------------------- step 1: input
def _dataset(cfg: Config, dataset: str) -> list[str]:
    from critiq.traces import devices_enabled, holdout_traces, list_traces, processed_dir

    raw_dir = cfg.resolve_path("raw") / dataset
    vol_dir = processed_dir(cfg, dataset, volumes=True)
    volumes = list_traces(cfg, dataset, volumes=True)
    rows, total_req, total_bytes, total_mb, malformed, days = [], 0, 0, 0.0, 0, 0.0
    for name in volumes:
        meta = _load(vol_dir / f"{name}_meta.json")
        amap_path = vol_dir / f"{name}_actor_map.csv"
        amap = pd.read_csv(amap_path, keep_default_na=False) if amap_path.is_file() else pd.DataFrame()
        raw = next((p for p in (raw_dir / f"{name}.csv", raw_dir / f"{name}.csv.gz") if p.is_file()), None)
        mb = raw.stat().st_size / 1e6 if raw else float("nan")
        n = int(meta.get("rows_valid", amap["request_count"].sum() if "request_count" in amap else 0))
        reads = int(amap["read_count"].sum()) if "read_count" in amap else 0
        gb = float(amap["total_bytes"].sum()) / 1e9 if "total_bytes" in amap else float("nan")
        total_req += n
        total_bytes += 0 if not np.isfinite(gb) else gb
        total_mb += 0 if not np.isfinite(mb) else mb
        malformed += int(meta.get("rows_malformed", 0))
        days = max(days, float(meta.get("duration_s", 0)) / 86400)
        rows.append([name, ", ".join(amap["actor_key"].astype(str)) if "actor_key" in amap else "-",
                     f"{mb:,.0f} MB" if np.isfinite(mb) else "-", f"{n:,}",
                     f"{100 * reads / n:.0f}%" if n else "-", f"{gb:,.0f} GB" if np.isfinite(gb) else "-"])
    print("  Source: MSR Cambridge block I/O traces (SNIA IOTTA repository): every disk request that real")
    print("  servers made during one week. One record = time, server, disk, read/write, offset, size,")
    print("  response time.")
    print()
    if rows:
        _table(rows, ["trace file", "workload (server_disk)", "file size", "requests", "reads", "data moved"],
               text_columns=2)
        servers = {r[1].split("_")[0] for r in rows}
        print(f"  TOTAL: {len(rows)} volumes from {len(servers)} servers, {total_mb / 1000:.1f} GB of CSV, "
              f"{total_req:,} requests, {total_bytes:,.0f} GB moved, {days:.1f} days,")
        print(f"         {malformed} malformed rows.")
    else:
        print("  (no parsed volumes found: run `critiq run-all`)")

    devices = list_traces(cfg, dataset)
    if devices_enabled(cfg, dataset) and devices:
        dev_dir = processed_dir(cfg, dataset)
        held = holdout_traces(cfg, dataset)
        print()
        print("  A volume alone never competes with anything, so volumes are replayed together, at their recorded")
        print("  times, on shared simulated disk arrays (the array is sized from the load):")
        drows = []
        for name in devices:
            meta = _load(dev_dir / f"{name}_meta.json")
            amap = pd.read_csv(dev_dir / f"{name}_actor_map.csv", keep_default_na=False)
            drows.append([name, ", ".join(amap["actor_key"].astype(str)), f"{int(meta.get('rows_valid', 0)):,}",
                          str(meta.get("spindles", 1)), "test only (never trained on)" if name in held
                          else "train / validation / test"])
        _table(drows, ["shared device", "workloads on it", "requests", "disks", "used for"], text_columns=2)
    sp = cfg.split
    print(f"  Split by time, never at random: first {100 * sp.train:.0f}% of the week = training, next "
          f"{100 * sp.val:.0f}% = validation,")
    print(f"  last {100 * sp.test:.0f}% = test.")
    return devices


# ---------------------------------------------------- step 2: tier by tier
def _pick_cycle(row: dict[str, Any], best: dict[str, Any]) -> None:
    """Keep the most instructive cycle seen so far (FULL mode, several workloads, different priorities)."""
    d = row["decisions"]
    score = (row["mode"] == "FULL") * 4 + (len(d) >= 2) * 2 + (len(set(row["priorities"].values())) > 1) * 2 \
        + (len({x.stable_class for x in d}) > 1) + (row["cycle_idx"] > 40)
    if d and score > best.get("score", -1):
        best.clear()
        best.update(score=score, row=row)


def _tiers(cfg: Config, client: Any, seg: Any, keys: dict[int, str], ex: dict[str, Any], res: Any) -> None:
    reports = cfg.resolve_path("research") / "results" / "model_reports"
    seq, vae, mlp = (_load(reports / f"{c}_metrics.json") for c in ("seq", "vae", "mlp"))
    row, actors, stats, inf = ex["row"], ex["row"]["actors"], ex["row"]["system_stats"], ex["row"]["inference"]
    decisions, prios = row["decisions"], row["priorities"]
    cyc_ms = float(cfg.cycle_ms)
    name = lambda a: keys.get(int(a), str(a))  # noqa: E731
    f = {n: i for i, n in enumerate(ACTOR_FEATURES)}
    s = {n: i for i, n in enumerate(SYSTEM_STATS)}
    w = max(int(x) for x in cfg.features.system_windows)

    print(f"  CritiQ repeats seven steps every {cyc_ms:.0f} ms. Below is ONE real cycle of the live run: cycle "
          f"{row['cycle_idx']} of {len(res.cycles)},")
    print(f"  {row['t_end_us'] / 1e6:.1f} s into the window. For each tier: what goes IN, what comes OUT.")

    _tier(1, "Observer", "Measures what every workload is doing right now. No model, only counting.")
    _io("IN", f"the raw request stream: {row['n_arrivals']} requests arrived in this {cyc_ms:.0f} ms; "
        f"{row['queue_depth']} waiting in the queue")
    _io("OUT", f"(a) per active workload, 12 features over the last {cfg.features.actor_window_s:g} s (6 shown):")
    _table([[name(a.actor_id), f"{a.features[f['iops']]:.0f}", f"{100 * a.features[f['read_ratio']]:.0f}%",
             f"{2 ** a.features[f['mean_size_log2']] / 1024:.1f} KB", f"{100 * a.features[f['seq_score']]:.0f}%",
             f"{a.features[f['mbps']]:.2f}", f"{a.features[f['queue_depth']]:.0f}"] for a in actors],
           ["workload", "requests/s", "reads", "mean size", "sequential", "MB/s", "its queue"], indent=12)
    _io("", f"(b) per active workload, its last {fs.SEQ_LEN} requests as tokens (the newest 2 shown):")
    for a in actors:
        if a.tokens is not None:
            real = [t for t in np.asarray(a.tokens) if t[0] < fs.TOKEN_VOCAB[0]]
            print(f"            {name(a.actor_id)}: " + "  |  ".join(describe_token(t) for t in real[-2:]))
    _io("", f"(c) 60 statistics of the whole disk; over its last {w} requests: "
        f"{stats[s[f'w{w}_iops']]:.0f} requests/s,")
    _io("", f"    {100 * stats[s[f'w{w}_read_share']]:.0f}% reads, "
        f"mean queue {stats[s[f'w{w}_queue_depth_mean']]:.1f}")

    _tier(2, "Classifier (Trace Transformer)", "Decides what kind of workload each one is.")
    _io("MODEL", f"GPT-style causal Transformer, {seq.get('parameters', 0):,} parameters. Pre-trained on "
        f"{(seq.get('rows') or {}).get('pretrain_sequences', 0):,} request sequences")
    _io("", "to predict the next request (generative step), then fine-tuned to classify.")
    _io("", f"On unseen test data: macro-F1 {seq.get('macro_f1', float('nan')):.3f} (1.0 = perfect).")
    _io("IN", f"the token sequences from Tier 1 ({fs.SEQ_LEN} requests x 4 tokens per workload)")
    _io("OUT", "a class and a confidence per workload; the class is kept stable so it does not flicker:")
    _table([[name(d.actor_id), _cls(d.raw_class), f"{100 * d.confidence:.0f}%", _cls(d.stable_class)]
            for d in decisions], ["workload", "class this cycle", "confidence", "stable class used"],
           text_columns=2, indent=12)

    _tier(3, "Fingerprinter (beta-VAE)", "Summarises the state of the whole disk and checks if it is familiar.")
    _io("MODEL", f"variational autoencoder 60 -> 32 -> 60, trained on {(vae.get('rows') or {}).get('train', 0):,} "
        "cycles of system statistics")
    _io("IN", "the 60 system statistics from Tier 1 (they include the class mix from Tier 2)")
    fp = inf.fingerprint if inf is not None else None
    if fp is not None:
        thr = client.spec().ood_thresholds
        z = np.asarray(fp.fingerprint)
        top = np.argsort(-np.abs(z))[:5]
        _io("OUT", "a 32-number fingerprint; largest components: "
            + ", ".join(f"z{i}={z[i]:+.2f}" for i in sorted(top[:4])))
        _io("", f"reconstruction error {fp.recon_error:.2f} (alarm above "
            f"{thr.get('recon_error', float('nan')):.2f}); distance to the nearest known pattern "
            f"{fp.mahalanobis:.2f}")
        _io("", f"(alarm above {thr.get('mahalanobis', float('nan')):.2f})")
        _io("", "-> " + ("UNFAMILIAR situation: be careful" if any(fp.ood_flags.values()) else
                         f"familiar situation (matches known pattern #{fp.nearest_cluster})"))
    else:
        _io("OUT", f"no fingerprint this cycle ({row['fp_state']}): the largest window is not full yet")

    _tier(4, "Guard", "Decides how much to trust the models in this cycle. Rules, no model.")
    _io("IN", f"familiar or not (Tier 3), mean confidence {100 * row['mean_confidence']:.0f}% (Tier 2), "
        f"class diversity {row['entropy_bits']:.2f} bits,")
    _io("", "workload-change alarms")
    _io("OUT", f"mode {row['mode']}  (reason: {row['reason']})")
    _io("", "FULL = policy network decides | CLASS_ONLY = fixed class table | BYPASS = do nothing")

    _tier(5, "Policy (MLP)", "Chooses a priority for each workload.")
    _io("MODEL", f"network 38 -> 64 -> 32 -> 4, trained on {(mlp.get('rows') or {}).get('train', 0):,} simulated "
        "'what if this workload")
    _io("", f"had priority X' examples; accuracy {mlp.get('accuracy', float('nan')):.3f}")
    _io("IN", "per workload: the 32-number fingerprint + its class + the confidence (38 numbers)")
    by_actor = {a.actor_id: a for a in (inf.actors if inf is not None else [])}
    prow = []
    for d in decisions:
        a = by_actor.get(d.actor_id)
        net = "-" if a is None or a.priority is None else \
            f"P{a.priority} ({100 * max(a.priority_probabilities):.0f}% sure)"
        prow.append([name(d.actor_id), _cls(d.stable_class), net, _prio(prios.get(d.actor_id, 2))])
    _io("OUT", "a priority per workload (P0 = most urgent ... P3 = background):")
    _table(prow, ["workload", "class", "network's choice", "priority applied"], text_columns=4, indent=12)

    _tier(6, "Actuator", "Hands the priorities to the scheduler.")
    _io("IN", "the priorities from Tier 5")
    _io("OUT", f"{row['n_changed']} priority change(s) sent to mq-deadline this cycle. mq-deadline serves real-time")
    _io("", "requests first, then best-effort, then idle (an idle request waits at most 10 s).")

    _tier(7, "Feedback", "Measures the result and protects workloads from starving.")
    _io("IN", "the requests that finished in this cycle")
    _io("OUT", f"{row['n_completed']} finished, their P99 latency {row['p99_ms_completed']:.1f} ms; "
        f"{row['n_starved']} workload(s) waiting too long")
    _io("", "(a workload that waits too long is promoted one level in the next cycle)")

    spent = sum(float(row[k]) for k in row if k.startswith("ms_"))
    share = res.meta.get("mode_share", {})
    print()
    print(f"  All seven tiers took {spent:.1f} ms of this {cyc_ms:.0f} ms cycle. Over the whole window: "
          f"{len(res.cycles):,} cycles,")
    print("  Guard mode " + ", ".join(f"{m} {100 * share.get(m, 0):.0f}%" for m in ("FULL", "CLASS_ONLY", "BYPASS"))
          + f"; {res.meta.get('priority_changes', 0):,} priority changes; "
          f"{res.meta.get('starvation_promotions', 0):,} starvation promotions.")


def _live(cfg: Config, dataset: str, device: str, seed: int, duration_s: float) -> dict[str, Any]:
    from critiq.inference.hub_local import HubLocalClient
    from critiq.pipeline import reference_class_tags, run_critiq
    from critiq.segments import seeded_segment

    client = HubLocalClient(cfg)
    seg = seeded_segment(cfg, dataset, device, "test", duration_s, seed, "busy", 0.1)
    start_s = float(seg.name.split("@")[1].rstrip("s")) if "@" in seg.name and seg.name[-1] == "s" else 0.0
    keys = seg.actor_map.set_index("actor_id")["actor_key"].astype(str).to_dict()
    print(f"  Live run on shared device {device}: {seg.n_actors} workloads active on a {seg.spindles}-disk array.")
    print(f"  Window = {duration_s / 60:.0f} minutes of the TEST period, starting {start_s / 3600:.1f} h into the "
          "week;")
    print(f"  one of its busiest 10% of windows: {len(seg.events):,} requests.")
    tags = reference_class_tags(cfg, seg, client)

    seen: dict[int, Counter] = {a: Counter() for a in keys}
    prio: dict[int, Counter] = {a: Counter() for a in keys}
    example: dict[str, Any] = {}

    def grab(row: dict[str, Any]) -> None:
        for d in row["decisions"]:
            seen[d.actor_id][d.stable_class] += 1
        for a, p in row["priorities"].items():
            prio[a][p] += 1
        _pick_cycle(row, example)

    results = {}
    for label, policy, hook in (("plain mq-deadline", "baseline", None), ("+ static class map", "static_map", None),
                                ("+ CritiQ", "critiq", grab)):
        t = time.time()
        results[label] = run_critiq(seg, cfg, None if policy == "baseline" else client, policy=policy,
                                    eval_classes=tags, on_cycle=hook)
        print(f"    simulated {label:<20} in {time.time() - t:4.1f} s")
    print()
    if example:
        _tiers(cfg, client, seg, keys, example, results["+ CritiQ"])
    return {"seg": seg, "keys": keys, "seen": seen, "prio": prio, "results": results}


# ------------------------------------------------------------ step 3: output
def _window_result(live: dict[str, Any]) -> None:
    seg, keys, results = live["seg"], live["keys"], live["results"]
    print("  A. The live window above. What CritiQ decided for each workload over the whole window:")
    rows = []
    for a, key in sorted(keys.items()):
        cls, pr = live["seen"][a].most_common(1), live["prio"][a].most_common(1)
        rows.append([key, _cls(cls[0][0]) if cls else "(too quiet to classify)",
                     _prio(pr[0][0]) if pr else _prio(2), f"{int((seg.events['actor_id'] == a).sum()):,}"])
    _table(rows, ["workload", "class (most cycles)", "priority (most cycles)", "requests"], text_columns=3, indent=5)

    base, stat, crit = (per_class_percentiles(results[k].requests, [99]).set_index("class")
                        for k in ("plain mq-deadline", "+ static class map", "+ CritiQ"))
    print()
    print("     99th-percentile latency per request class, in ms. Lower is better: 99% of requests finished")
    print("     within this time.")
    rows = []
    for c in CLASS_ROWS:
        if c not in base.index:
            continue
        b = float(base.at[c, "p99_ms"])
        st = float(stat.at[c, "p99_ms"]) if c in stat.index else float("nan")
        k = float(crit.at[c, "p99_ms"]) if c in crit.index else float("nan")
        rows.append([c.replace("_", "-") if c != "all" else "ALL REQUESTS", f"{int(base.at[c, 'n']):,}",
                     f"{b:.1f}", f"{st:.1f}", _pct(st, b), f"{k:.1f}", _pct(k, b)])
    _table(rows, ["request class", "requests", "plain mq-deadline", "+ static class map", "change", "+ CritiQ",
                  "change"], indent=5)
    print("     plain mq-deadline = the Linux scheduler alone (the baseline). static class map = Tiers 1-2 plus")
    print("     a fixed class-to-priority table. CritiQ = all seven tiers.")


def _saved(cfg: Config) -> None:
    tables = cfg.resolve_path("research") / "results" / "tables"
    sig, runs = tables / "significance.csv", tables / "per_run_latency.csv"
    print()
    if not sig.is_file() or not runs.is_file():
        print("  B. (no saved experiment results yet: run `critiq run-all`)")
        return
    s = pd.read_csv(sig)
    s = s[s["scope"] == "all datasets"].set_index("arm")
    rows = []
    for arm, label in (("critiq", "mq-deadline + CritiQ"), ("static_map", "mq-deadline + static class map")):
        if arm in s.index:
            r = s.loc[arm]
            rows.append([label, f"{r.median_rel_change_pct:+.1f}%", f"{r.mean_rel_change_pct:+.1f}%",
                         f"{int(r.wins)} of {int(r.pairs)}", f"{int(r.losses)} of {int(r.pairs)}",
                         f"{r.wilcoxon_p:.1e}"])
    n = int(s["pairs"].max()) if len(s) else 0
    print(f"  B. One window proves little. The same comparison over all {n} busy windows of the test period")
    print("     (saved experiments). Latency-critical P99 against plain mq-deadline, window by window:")
    _table(rows, ["scheduler", "median change", "mean change", "windows better", "windows worse",
                  "chance of luck (p)"], indent=5)

    df = pd.read_csv(runs)
    df = df[df["experiment"] == "main_comparison"]
    rows = []
    for cls in CLASS_ROWS:
        w = df[df["class"] == cls].pivot_table(index=["segment", "seed"], columns="arm", values="p99_ms")
        if "critiq" not in w or "mq_deadline" not in w:
            continue
        rel = (w["critiq"] / w["mq_deadline"] - 1).dropna() * 100
        cells = [cls.replace("_", "-") if cls != "all" else "ALL REQUESTS", f"{rel.median():+.1f}%",
                 f"{rel.mean():+.1f}%"]
        for other in ("noop", "kyber", "bfq"):
            cells.append(f"{((w[other] / w['mq_deadline'] - 1).dropna() * 100).median():+.0f}%" if other in w else "-")
        rows.append(cells)
    if rows:
        print()
        print("  C. Who gains and who pays. P99 change against plain mq-deadline per request class (median over")
        print("     windows; mean for CritiQ too), and how the other Linux schedulers compare in this simulator:")
        _table(rows, ["request class", "CritiQ median", "CritiQ mean", "noop", "kyber", "bfq"], indent=5)
    print()
    print("  Full report with every table, figure, missed target and limitation:")
    print(f"    {cfg.resolve_path('research') / 'reports' / 'SUMMARY.md'}")


def _stages(cfg: Config) -> None:
    from critiq.run_all import STAGES

    state = _load(cfg.resolve_path("processed").parent / "run_all_state.json")
    done = [st for st in STAGES if state.get(st, {}).get("done") and not state[st].get("skipped")]
    skipped = [st for st in STAGES if state.get(st, {}).get("skipped")]
    print(f"  Pipeline: {len(done)} of {len(STAGES)} stages finished"
          + (f", {len(skipped)} skipped ({', '.join(skipped)})" if skipped else "")
          + f". Models on Hugging Face: {cfg.huggingface.model_repo}")


def run_demo(cfg: Config, dataset: str = "msr", device: str | None = None, seed: int | None = None,
             duration_s: float = 600.0, live: bool = True) -> int:
    """Print the walkthrough; returns a process exit code."""
    logging.getLogger().setLevel(logging.WARNING)
    print("=" * WIDTH)
    print("  CritiQ v2 - learned disk I/O prioritisation, evaluated by trace-driven simulation")
    print("  Problem : several workloads share one disk; an urgent request waits behind bulk work.")
    print("  Idea    : every 500 ms recognise what each workload is doing and tell the Linux mq-deadline")
    print("            scheduler which ones to serve first.")
    print("  Question: do urgent (latency-critical) requests get faster than under plain mq-deadline?")
    print("=" * WIDTH)

    _rule("STEP 1. INPUT: the dataset")
    devices = _dataset(cfg, dataset)

    shown: dict[str, Any] = {}
    if live:
        if not devices:
            print("\n  No traces found; run `critiq run-all` first.")
            return 1
        device = device or ("mix_b" if "mix_b" in devices else devices[0])
        if device not in devices:
            print(f"\n  Unknown device {device!r}; choose one of: {', '.join(devices)}")
            return 2
        _rule("STEP 2. THE PIPELINE, TIER BY TIER (live)")
        shown = _live(cfg, dataset, device, int(seed if seed is not None else cfg.eval.seeds[0]), duration_s)

    _rule("STEP 3. OUTPUT: results against plain mq-deadline")
    if shown:
        _window_result(shown)
    _saved(cfg)
    _stages(cfg)
    print("=" * WIDTH)
    return 0
