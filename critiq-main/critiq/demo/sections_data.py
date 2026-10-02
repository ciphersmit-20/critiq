"""Walkthrough sections 0–3: overview, dataset, shared devices and time split, simulator and baselines."""

from __future__ import annotations

import gzip
from itertools import islice

import numpy as np
import pandas as pd

from critiq.demo import charts
from critiq.demo.context import SERVER_ROLES, Ctx
from critiq.inference.contract import feature_spec as fs

WORKLOAD_COLORS = ("cyan", "magenta", "green", "yellow", "blue", "red")

DIAGRAM = """\
            disk requests from every workload (the recorded trace)
                                   │
   ┌──────────────────────────────▶▼
   │   [1] OBSERVER  ── counts, no model ──────────────────────────────────────────────┐
   │        │ request tokens [n, {L}, 4] + 12 features [n, 12]                    60 system statistics [60]
   │        ▼                                                                         ▼
   │   [2] CLASSIFIER  (Trace Transformer)                              [3] FINGERPRINTER  (beta-VAE)
   │        │ class + confidence per workload                                         │ fingerprint [32] + OOD flag
   │        └───────────────────────────────┬─────────────────────────────────────────┘
   │                                        ▼
   │   [4] GUARD  ── rules ──────────▶  mode: FULL / CLASS_ONLY / BYPASS
   │                                        ▼
   │   [5] POLICY  (MLP)  ───────────▶  priority P0..P3 per workload
   │                                        ▼
   │   [6] ACTUATOR  ────────────────▶  mq-deadline class: real-time / best-effort / idle
   │                                        ▼
   │   [7] FEEDBACK  ────────────────▶  latency per request, starvation promotion
   └──────────────── repeat every {C:.0f} ms ─┘"""


def _bytes(n: float) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(n) >= size:
            return f"{n / size:,.1f} {unit}"
    return f"{n:,.0f} B"


# ------------------------------------------------------------- 0 overview
def overview(ctx: Ctx) -> None:
    from critiq.run_all import STAGES

    ui, cfg = ctx.ui, ctx.cfg
    ui.panel("[bold]CritiQ v2[/] — learned disk I/O prioritisation, evaluated by trace-driven simulation\n\n"
             "[bold]Problem [/]: several workloads share one disk; an urgent request waits behind bulk I/O, and the "
             "Linux\n          mq-deadline scheduler treats them alike.\n"
             f"[bold]Idea    [/]: every {cfg.cycle_ms:.0f} ms recognise what each workload is doing and tell "
             "mq-deadline which to serve first.\n"
             "[bold]Question[/]: do urgent (latency-critical) requests get faster than under plain mq-deadline?",
             title="What this walkthrough shows")
    ui.sub("The seven tiers and what flows between them (each step below opens one block):")
    ui.print(DIAGRAM.format(L=fs.SEQ_LEN, C=float(cfg.cycle_ms)), markup=False)

    state = ctx.stage_state()
    ui.sub("The pipeline that produced everything shown here (`python -m critiq.cli run-all`), from its saved state:")
    purpose = {
        "check": "raw traces present, Hugging Face login", "parse": "raw CSV -> one clean table per volume",
        "devices": "volumes -> shared devices", "calibrate": "fit the disk model, report fidelity",
        "features": "12 features per workload per cycle", "push1": "training sequences -> Hugging Face",
        "train_clf": "train the Trace Transformer (+ RF baseline)",
        "labels": "class tables, system statistics, priority labels", "push2": "stage-2 data -> Hugging Face",
        "train_vae": "train the beta-VAE", "train_mlp": "train the policy MLP",
        "deploy": "REST API on a Hugging Face Space", "pull": "download the exact model files",
        "research": "experiments, tables, figures, SUMMARY.md"}
    rows = []
    for i, stage in enumerate(STAGES, start=1):
        info = state.get(stage, {})
        if info.get("skipped"):
            mark = f"[yellow]{ui.sym('skip')} skipped[/]"
        elif info.get("done"):
            mark = f"[green]{ui.sym('ok')} done[/]"
        else:
            mark = f"[red]{ui.sym('bad')} not run[/]"
        rows.append([str(i), stage, purpose.get(stage, ""), mark, str(info.get("at", ""))])
    ui.table(["#", "stage", "what it produces", "status", "finished"], rows, left=4)
    if state.get("deploy", {}).get("skipped"):
        ui.note("deploy was skipped: Hugging Face needs a paid plan for a Docker Space on this account; "
                "all experiments use the same model weights locally.")
    ui.next("STEP 1 opens the input: the dataset.")


# -------------------------------------------------------------- 1 dataset
def _hourly(ctx: Ctx, volume: str) -> np.ndarray:
    """Requests per hour of one parsed volume (streamed in batches, cached)."""
    import pyarrow.parquet as pq

    from critiq.traces import processed_dir

    src = processed_dir(ctx.cfg, ctx.dataset, volumes=True) / f"{volume}.parquet"
    cache = ctx.cache_dir / f"hourly_{volume}.npy"
    if cache.is_file() and cache.stat().st_mtime >= src.stat().st_mtime:
        return np.load(cache)
    counts = np.zeros(1, dtype=np.int64)
    for batch in pq.ParquetFile(src).iter_batches(batch_size=1_000_000, columns=["ts_us"]):
        hours = (batch.column(0).to_numpy() // 3_600_000_000).astype(np.int64)
        c = np.bincount(hours)
        if len(c) > len(counts):
            counts = np.pad(counts, (0, len(c) - len(counts)))
        counts[: len(c)] += c
    np.save(cache, counts)
    return counts


def dataset(ctx: Ctx) -> None:
    import pyarrow.parquet as pq

    from critiq.traces import processed_dir

    ui, cfg = ctx.ui, ctx.cfg
    raw_dir = cfg.resolve_path("raw") / ctx.dataset
    vol_dir = processed_dir(cfg, ctx.dataset, volumes=True)
    volumes = ctx.volumes()
    ui.io("The input: every disk request that real servers made during one week (MSR Cambridge traces, SNIA IOTTA).",
          f"{len(volumes)} raw trace files (CSV)  {ui.sym('dot')}  one line per request  {ui.sym('dot')}  "
          f"from {raw_dir}",
          ["parse in chunks: check every row, convert 100 ns ticks to microseconds, name each workload "
           "server_disk,", "rebase time to start at 0, write one sorted table per volume (malformed rows are "
           "counted, not hidden)"],
          f"one clean table per volume  {ui.sym('dot')}  columns ts_us, actor, op, offset_bytes, size_bytes, "
          f"resp_us  {ui.sym('dot')}  goes to STEP 2")
    if not volumes:
        ui.missing(vol_dir, "parse")
        return

    rows, tot_req, tot_bad, tot_bytes, tot_file, days = [], 0, 0, 0.0, 0.0, 0.0
    servers = set()
    for name in volumes:
        meta = ctx.json(vol_dir / f"{name}_meta.json")
        amap = pd.read_csv(vol_dir / f"{name}_actor_map.csv", keep_default_na=False)
        raw = next((p for p in (raw_dir / f"{name}.csv", raw_dir / f"{name}.csv.gz") if p.is_file()), None)
        n = int(meta.get("rows_valid", amap["request_count"].sum() if "request_count" in amap else 0))
        reads = int(amap["read_count"].sum()) if "read_count" in amap else 0
        moved = float(amap["total_bytes"].sum()) if "total_bytes" in amap else float("nan")
        key = ", ".join(amap["actor_key"].astype(str))
        servers.add(key.split("_")[0])
        tot_req, tot_bad = tot_req + n, tot_bad + int(meta.get("rows_malformed", 0))
        tot_bytes += 0 if not np.isfinite(moved) else moved
        tot_file += raw.stat().st_size if raw else 0
        days = max(days, float(meta.get("duration_s", 0)) / 86400)
        rows.append([name, key, SERVER_ROLES.get(key.split("_")[0], "-"), _bytes(raw.stat().st_size) if raw else "-",
                     f"{n:,}", f"{100 * reads / n:.0f}%" if n else "-", _bytes(moved) if np.isfinite(moved) else "-"])
    ui.table(["trace file", "workload", "server role", "file size", "requests", "reads", "data moved"], rows, left=3)
    ui.print(f" [bold]TOTAL[/]: {len(volumes)} volumes, {len(servers)} servers {ui.sym('dot')} "
             f"{_bytes(tot_file)} of CSV {ui.sym('dot')} [bold]{tot_req:,} requests[/] {ui.sym('dot')} "
             f"{_bytes(tot_bytes)} moved {ui.sym('dot')} {days:.1f} days {ui.sym('dot')} "
             f"[bold]{tot_bad} malformed rows[/]")

    # the transformation: the same five requests before and after parsing
    name = min(volumes, key=lambda v: (vol_dir / f"{v}.parquet").stat().st_size)
    raw = next((p for p in (raw_dir / f"{name}.csv", raw_dir / f"{name}.csv.gz") if p.is_file()), None)
    ui.sub(f"The transformation, on the first five requests of {name}:")
    if raw is not None:
        opener = gzip.open if raw.suffix == ".gz" else open
        with opener(raw, "rt", encoding="utf-8", errors="replace") as fh:
            lines = [ln.rstrip("\r\n") for ln in islice(fh, 5)]
        ui.print(" raw CSV lines  (Timestamp[100 ns ticks], Hostname, DiskNumber, Type, Offset, Size, ResponseTime):",
                 style="dim")
        for ln in lines:
            ui.print("   " + ln, markup=False, style="yellow")
    else:
        ui.missing(raw_dir / f"{name}.csv")
    first = next(pq.ParquetFile(vol_dir / f"{name}.parquet").iter_batches(batch_size=5)).to_pandas()
    cols = [c for c in ("ts_us", "actor_key", "op", "offset_bytes", "size_bytes", "resp_us") if c in first]
    ui.print(f" {ui.sym('arrow')} the same rows after parsing  (table shape for this volume: "
             f"[{pq.ParquetFile(vol_dir / f'{name}.parquet').metadata.num_rows:,} rows, {len(first.columns)} columns])",
             style="dim")
    ui.table(cols, [[f"{r[c]:,}" if isinstance(r[c], (int, np.integer)) and c != "op"
                     else ("read" if r[c] == 0 else "write") if c == "op"
                     else f"{r[c]:,.1f}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols]
                    for _, r in first.iterrows()], left=0)

    by_server: dict[str, str] = {}
    for v in volumes:
        amap = pd.read_csv(vol_dir / f"{v}_actor_map.csv", keep_default_na=False)
        by_server.setdefault(str(amap["actor_key"].iloc[0]).split("_")[0], v)
    series = {}
    for v in list(by_server.values())[:3]:
        amap = pd.read_csv(vol_dir / f"{v}_actor_map.csv", keep_default_na=False)
        series[str(amap["actor_key"].iloc[0])] = _hourly(ctx, v)
    ui.blank()
    charts.hourly(ctx, series)
    ui.next("one volume alone never competes with anything, so STEP 2 puts volumes together on shared devices.")


# -------------------------------------------------------------- 2 devices
def devices(ctx: Ctx) -> None:
    from critiq.segments import busy_starts
    from critiq.traces import devices_enabled, holdout_traces, load_trace, processed_dir

    ui, cfg = ctx.ui, ctx.cfg
    devs = ctx.devices()
    dev_dir = processed_dir(cfg, ctx.dataset)
    held = holdout_traces(cfg, ctx.dataset)
    sizing = (cfg.get("devices") or {}).get("sizing") or {}
    ui.io("Makes workloads compete: alone, a volume never competes, so there is nothing to prioritise.",
          f"the clean per-volume tables from STEP 1  {ui.sym('dot')}  the device list in configs/default.yaml",
          ["replay several volumes together, at their recorded times, on ONE simulated disk array;",
           "each volume keeps its own byte range; the array gets the fewest disks that keep the "
           f"{sizing.get('load_percentile', 95):g}th-percentile busiest",
           f"{sizing.get('bin_s', 600):g} s window at or below "
           f"{100 * float(sizing.get('target_utilisation', 0.9)):.0f}% utilisation (busy, but not permanently "
           "overloaded)"],
          f"one sorted table per shared device  {ui.sym('dot')}  every later step replays these")
    if not devs:
        ui.missing(dev_dir, "devices")
        return
    rows = []
    for name in devs:
        meta = ctx.json(dev_dir / f"{name}_meta.json")
        amap = pd.read_csv(dev_dir / f"{name}_actor_map.csv", keep_default_na=False)
        use = "[yellow]HELD OUT: test only, never trained on[/]" if name in held else "train / validation / test"
        rows.append([name, ", ".join(amap["actor_key"].astype(str)), f"{int(meta.get('rows_valid', len(amap))):,}",
                     str(meta.get("spindles", 1)), use])
    if devices_enabled(cfg, ctx.dataset):
        ui.table(["shared device", "workloads on it", "requests", "disks", "used for"], rows, left=2)
    else:
        ui.note("no shared devices configured: every parsed trace is its own device")

    sp = cfg.split
    ui.sub("How the week is split (by time, never at random: a random split would leak the future into training):")
    total = ui.width - 8
    from rich.text import Text

    bar, labels = Text("   "), Text("   ")
    for name, share, style in (("train", sp.train, "black on green"), ("validation", sp.val, "black on yellow"),
                               ("test", sp.test, "black on cyan")):
        w = max(4, int(round(total * float(share))))
        seg = f" {name} {100 * float(share):.0f}% "
        bar.append((seg + ui.sym("thin") * w)[:w] if ui.plain else seg.center(w)[:w], style="" if ui.plain else style)
        bar.append("|" if ui.plain else "")
        labels.append(seg.strip().ljust(w + (1 if ui.plain else 0)))
    ui.console.print(bar)
    ui.print(f"   day 0 {ui.sym('thin') * (total - 22)} day 7", style="dim")
    ui.print("   models are trained on the first part, every design choice is checked on the middle part, and all "
             "reported results", style="dim")
    ui.print("   come from the last part plus the held-out device.", style="dim")

    device = ctx.choose_device()
    if device is None:
        return
    snap = ctx.peek_snapshot()
    if snap is not None:
        t0 = int(snap["t0_s"] * 1e6)
    else:
        starts = busy_starts(cfg, ctx.dataset, device, "test", ctx.duration_s, 0.1)
        t0 = int(starts[0]) if len(starts) else 0
    tr = load_trace(cfg, ctx.dataset, device, t0, t0 + 10_000_000)
    ev = tr.events
    ui.sub(f"Do they really overlap? A 10-second slice of {device}, {t0 / 3.6e9:.1f} h into the week "
           f"({len(ev):,} requests):")
    if len(ev):
        counts = ev["actor_key"].astype(str).value_counts()
        color = {k: WORKLOAD_COLORS[i % len(WORKLOAD_COLORS)] for i, k in enumerate(counts.index)}
        ui.print("   requests per workload in these 10 s: " + "   ".join(f"[{color[k]}]{k}[/] {v:,}"
                                                                         for k, v in counts.items()))
        take = ev.iloc[np.unique(np.linspace(0, len(ev) - 1, 14).astype(int))]
        rows = [[f"{(int(r.ts_us) - t0) / 1e6:9.4f} s", f"[{color[str(r.actor_key)]}]{r.actor_key}[/]",
                 "read" if r.op == 0 else "write", f"{int(r.offset_bytes):,}", _bytes(float(r.size_bytes))]
                for r in take.itertuples(index=False)]
        ui.table(["time in slice", "workload", "op", "offset on the device (bytes)", "size"], rows, left=3)
        ui.print(f"   (every {max(1, len(ev) // 14):,}th request shown; table shape of the slice: "
                 f"[{len(ev):,} rows, {len(ev.columns)} columns])", style="dim")
    ui.next("STEP 3 shows the simulated disk and the schedulers the devices are replayed on.")


# ------------------------------------------------------------ 3 simulator
def simulator(ctx: Ctx) -> None:
    from critiq.sim.schedulers.mq_deadline import PRIO_CLASS

    ui, cfg = ctx.ui, ctx.cfg
    h, s = cfg.sim.hdd, cfg.sim
    ui.io("Replays the recorded requests on a model of a disk and a scheduler, so schedulers can be compared fairly.",
          f"a shared device's request stream (STEP 2)  {ui.sym('dot')}  a scheduler  {ui.sym('dot')}  "
          "priorities per workload",
          ["discrete-event simulation: a request arrives, waits in the scheduler's queue, is served by a disk;",
           "the same requests are replayed under every scheduler, on the same simulated device"],
          f"per request: wait, service and total latency, class, priority  {ui.sym('dot')}  goes to every tier "
          "and to the results")
    ui.sub("The disk model (parameters from configs/default.yaml):")
    ui.print("   service time = seek + rotation + transfer", style="bold")
    ui.print(f"   seek      {h.seek_ms_min:g} ms .. {h.seek_ms_max:g} ms, growing with the square root of the "
             "head's travel distance")
    ui.print(f"   rotation  {h.rotational_ms_avg:g} ms on average      transfer  size / {h.transfer_mb_s:g} MB/s")
    ui.print(f"   a request starting within {int(h.sequential_threshold_bytes) // 1024} KB of where the head "
             "stopped is sequential: no seek, no rotation")
    ui.print("   an array of n disks serves up to n requests at once, each on the disk whose head is nearest")

    d, k = s.mq_deadline, s.kyber
    ui.sub("The schedulers compared (approximations of the Linux ones):")
    ui.table(["scheduler", "how it picks the next request", "role here"], [
        ["noop", "first come, first served", "baseline"],
        ["mq-deadline", f"sorted by position, deadlines {d.read_expire_ms:g} / {d.write_expire_ms:g} ms "
                        "(read / write), 3 classes", "[bold cyan]baseline + driven by CritiQ[/]"],
        ["kyber", f"throttles to latency targets ({k.read_target_ms:g} ms reads, "
                  f"{k.write_target_ms:g} ms writes)", "baseline"],
        ["bfq", "weighted fair sharing between workloads", "baseline"]], left=3)

    names = ("real-time (served first)", "best-effort (the default)", "idle (served when nothing else waits)")
    ui.sub("How CritiQ's priorities map onto mq-deadline's classes (read from the scheduler code):")
    ui.table(["CritiQ priority", "mq-deadline class"],
             [[f"P{p}" + ("  (default)" if p == 2 else ""), names[c]] for p, c in enumerate(PRIO_CLASS)], left=2)
    ui.print(f"   a lower-class request that has waited {d.prio_aging_expire_ms / 1000:g} s is served anyway, so "
             "nothing starves;", style="dim")
    ui.print("   with every workload at P2 this is exactly plain mq-deadline.", style="dim")

    cal = ctx.table("calibration", "calibrate")
    if cal is not None and len(cal):
        target = float(s.calibration.target_correlation)
        ui.sub("Honesty check: does the simulated disk match the response times recorded in the traces?")
        ui.table(["volume", "workload", "requests checked", "Pearson correlation", "Spearman", "meets target"],
                 [[r.trace, r.host, f"{int(r.n_requests):,}", f"[yellow]{r.pearson:+.2f}[/]",
                   f"[yellow]{r.spearman:+.2f}[/]",
                   f"[green]{ui.sym('ok')}[/]" if bool(r.meets_target) else f"[yellow]{ui.sym('bad')} no[/]"]
                  for r in cal.itertuples(index=False)], left=2)
        ui.note(f"calibration FAILED on {int((~cal['meets_target'].astype(bool)).sum())} of {len(cal)} volumes: "
                f"correlation {cal['pearson'].min():+.2f} to {cal['pearson'].max():+.2f}, target {target:g}.")
        ui.note("consequence: every result below is a comparison between schedulers on the same simulated device, "
                "not real-world milliseconds.")
    ui.next("STEP 4 starts the cycle: Tier 1 measures what each workload on the device is doing.")
