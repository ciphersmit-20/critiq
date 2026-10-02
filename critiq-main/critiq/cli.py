"""Command-line interface: ``critiq <command>`` (or ``python -m critiq.cli``).

Commands grow with each build phase. Currently available:

* ``critiq data check``  — show which raw traces are present and how to get them;
* ``critiq parse``       — parse raw traces into the unified Parquet schema.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from critiq import __version__
from critiq.config import Config, load_config
from critiq.parsers import PARSERS, ParseAbortError, ParseResult, make_parser
from critiq.schema import DATASETS

logger = logging.getLogger("critiq")

DATA_INSTRUCTIONS: dict[str, str] = {
    "msr": (
        "MSR Cambridge block traces - SNIA IOTTA repository (http://iotta.snia.org), "
        "Block I/O traces > 'MSR Cambridge Traces'. Extract the per-volume CSV files "
        "(e.g. web_0.csv, prxy_0.csv; .csv.gz is also accepted) into {dir}"
    ),
    "fiu": (
        "FIU block traces - SNIA IOTTA repository (http://iotta.snia.org), Block I/O traces > "
        "FIU traces (SRCMap / IODedup). Extract the blkparse text files "
        "(*.blkparse, optionally .gz) into {dir}. Also copy the README next to them."
    ),
    "alibaba": (
        "Alibaba block traces - official release linked from https://github.com/alibaba/block-traces. "
        "Place the CSV file(s) (.csv or .csv.gz) and the README into {dir}. "
        "Use --max-devices / --time-window to parse a subset."
    ),
}


def setup_logging(cfg: Config, verbose: bool = False) -> None:
    """Log to stderr and append to ``research/logs/critiq.log``."""
    log_dir = cfg.resolve_path("research") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_dir / "critiq.log", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)


def _parse_window(text: str | None) -> tuple[float, float] | None:
    if text is None:
        return None
    try:
        a, b = (float(x) for x in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("--time-window must look like START:END (seconds)") from None
    if not 0 <= a < b:
        raise argparse.ArgumentTypeError("--time-window needs 0 <= START < END")
    return a, b


def cmd_data_check(cfg: Config, args: argparse.Namespace) -> int:
    """Report presence of raw trace files per dataset, with acquisition instructions."""
    raw_root = cfg.resolve_path("raw")
    missing = 0
    for ds in DATASETS:
        d = raw_root / ds
        files = PARSERS[ds].discover(d) if d.is_dir() else []
        if files:
            size_gb = sum(f.stat().st_size for f in files) / 1e9
            print(f"[ok]      {ds:8s} {len(files):4d} file(s), {size_gb:.2f} GB in {d}")
        else:
            missing += 1
            print(f"[missing] {ds:8s} no trace files in {d}")
            print("          " + DATA_INSTRUCTIONS[ds].format(dir=d))
    if missing:
        print("\nOnly download from the official sources above; never use unofficial mirrors.")
    return 0


def _print_summary(results: list[ParseResult], failures: list[tuple[str, str]]) -> None:
    if results:
        hdr = (
            f"{'dataset':8s} {'trace':28s} {'rows':>12s} {'malformed':>10s} {'mal%':>7s} "
            f"{'actors':>7s} {'dur_s':>10s} {'sorted':>6s}"
        )
        print("\n" + hdr)
        print("-" * len(hdr))
        for r in results:
            print(
                f"{r.dataset:8s} {r.trace_name[:28]:28s} {r.rows_valid:12d} {r.rows_malformed:10d} "
                f"{100 * r.malformed_fraction:6.3f}% {r.n_actors:7d} {r.duration_s:10.1f} "
                f"{'yes' if r.globally_sorted else 'NO':>6s}"
            )
        print(f"\n{len(results)} trace(s) parsed, {sum(r.rows_valid for r in results):,} requests total.")
    for name, msg in failures:
        print(f"[aborted] {name}: {msg}")


def cmd_parse(cfg: Config, args: argparse.Namespace) -> int:
    """Parse raw traces for one or all datasets."""
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    results: list[ParseResult] = []
    failures: list[tuple[str, str]] = []
    for ds in datasets:
        raw_dir = cfg.resolve_path("raw") / ds
        files = [Path(f) for f in args.files] if args.files else PARSERS[ds].discover(raw_dir)
        if not files:
            print(f"[missing] {ds}: no trace files in {raw_dir}")
            print("          " + DATA_INSTRUCTIONS[ds].format(dir=raw_dir))
            continue
        parser = make_parser(
            ds, cfg,
            max_devices=args.max_devices if ds == "alibaba" else None,
            time_window_s=_parse_window(args.time_window) if ds == "alibaba" else None,
            chunk_rows=args.chunk_rows,
        )
        out_dir = cfg.resolve_path("processed") / ds
        for f in files:
            try:
                results.append(parser.parse(f, out_dir))
            except ParseAbortError as e:
                failures.append((f.name, f"{e} | {e.report['malformed_by_reason']}"))
    _print_summary(results, failures)
    return 1 if failures else 0


def cmd_devices(cfg: Config, args: argparse.Namespace) -> int:
    """Build the shared devices listed under ``devices`` in the config."""
    from critiq.devices import build_devices, device_specs

    n = 0
    for ds in DATASETS:
        if not device_specs(cfg, ds):
            continue
        for m in build_devices(cfg, ds, force=args.force):
            n += 1
            print(f"{ds}/{m['trace_name']}: {m['n_actors']} actors, {m['rows_valid']:,} requests, "
                  f"{m['spindles']} disk(s), volumes {', '.join(m['volumes'])}")
    if not n:
        print("no devices configured (config section `devices`); every parsed trace is its own device")
    return 0


def cmd_calibrate(cfg: Config, args: argparse.Namespace) -> int:
    """Fit and validate the HDD model on MSR hosts (Phase 2)."""
    from critiq.reporting import to_markdown
    from critiq.sim.calibrate import calibrate_msr

    df = calibrate_msr(cfg, args.traces, args.max_requests)
    cols = ["trace", "host", "n_requests", "n_idle", "pearson", "spearman", "meets_target", "note"]
    print(to_markdown(df[cols]))
    print(f"{int(df['meets_target'].sum())}/{len(df)} hosts meet the correlation target.")
    return 0


def cmd_baseline(cfg: Config, args: argparse.Namespace) -> int:
    """P50/P95/P99 for each scheduler on one trace segment (Phase 3)."""
    from critiq.reporting import to_markdown, write_table
    from critiq.sim.engine import RequestArrays
    from critiq.sim.runner import baseline_table
    from critiq.traces import load_trace

    t0 = int(args.start_s * 1e6)
    t1 = int((args.start_s + args.duration_s) * 1e6) if args.duration_s else None
    tr = load_trace(cfg, args.dataset, args.trace, t0, t1)
    ev = tr.events.assign(ts_us=tr.events["ts_us"] - t0)
    df = baseline_table(cfg, RequestArrays.from_frame(ev), tr.n_actors, args.schedulers, tr.span_bytes)
    write_table(df, cfg.resolve_path("research") / "results" / "tables", f"baseline_{args.dataset}_{args.trace}",
                title=f"Baseline latency: {args.dataset}/{args.trace}")
    print(to_markdown(df))
    return 0


def cmd_features(cfg: Config, args: argparse.Namespace) -> int:
    """Per-actor features for every parsed trace (Phase 4)."""
    from critiq.tier1_observer.observer import write_actor_features

    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        try:
            for path in write_actor_features(cfg, ds, args.traces, args.max_cycles):
                print(f"[ok] {path}")
        except FileNotFoundError as e:
            print(f"[missing] {e}")
    return 0


def cmd_labels_dump(cfg: Config, args: argparse.Namespace) -> int:
    """Write FIU process candidates + blank map template (Phase 5)."""
    from critiq.labeling.fiu_process_map import MAP, TEMPLATE, dump_candidates

    path = dump_candidates(cfg)
    print(f"[ok] {path}")
    print(f"Next: the team copies {TEMPLATE} to {MAP} in {path.parent} and fills the class column "
          "(latency_critical, interactive, throughput, maintenance, system). Claude does not fill it.")
    return 0


def cmd_labels_rules(cfg: Config, args: argparse.Namespace) -> int:
    """MSR per-host behaviour-rule sanity report (test-only labels)."""
    import pandas as pd

    from critiq.labeling.behavior_rules import host_sanity_report
    from critiq.reporting import write_table

    d = cfg.resolve_path("features") / "msr"
    files = sorted(d.glob("*_actor.parquet")) if d.is_dir() else []
    if not files:
        print("[missing] no MSR actor features; run `critiq features --dataset msr`")
        return 1
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rep = host_sanity_report(df, cfg.labeling.behavior_rules)
    write_table(rep, cfg.resolve_path("research") / "results" / "tables", "msr_behavior_rules",
                title="MSR behaviour-rule sanity report (test-only labels)")
    print(rep.to_string(index=False))
    return 0


def cmd_labels_priority(cfg: Config, args: argparse.Namespace) -> int:
    """Phase 7: RF classes, system stats with class mix, aux targets, priority labels."""
    import json

    from critiq.inference.hub_local import HubLocalClient
    from critiq.labeling.stage2 import prepare_stage2

    summary = prepare_stage2(cfg, HubLocalClient(cfg), n_jobs=args.jobs, max_cycles=args.max_cycles)
    print(json.dumps(summary, indent=2))
    rep = cfg.resolve_path("labels") / "priority_label_report.json"
    if rep.is_file():
        print(rep.read_text(encoding="utf-8"))
    return 0


def cmd_hub_push(cfg: Config, args: argparse.Namespace) -> int:
    """Stage and push data to the private HF dataset repo."""
    import json

    from critiq.hub.push_data import push_data

    print(json.dumps(push_data(cfg, args.stage, dry_run=args.dry_run), indent=2))
    return 0


def cmd_hub_pull(cfg: Config, args: argparse.Namespace) -> int:
    """Download model weights from the HF model repo."""
    import json

    from critiq.hub.pull_models import pull_models

    print(json.dumps(pull_models(cfg, args.revision, args.from_dir), indent=2))
    return 0


def cmd_labels_relabel(cfg: Config, args: argparse.Namespace) -> int:
    """Re-derive the saved priority labels from their stored branch outcomes."""
    from critiq.labeling.priority_labels import relabel_saved

    rep = relabel_saved(cfg)
    print(json.dumps({k: rep[k] for k in ("n", "label_distribution", "tie_rate", "departs_from_class_map_rate")},
                     indent=2))
    return 0


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    """Run CritiQ (or a baseline) on one trace segment and save it under runs/adhoc/."""
    from critiq.inference.client import make_client
    from critiq.pipeline import reference_class_tags, run_critiq
    from critiq.reporting import to_markdown
    from critiq.runs import save_run
    from critiq.sim.runner import summarize
    from critiq.traces import load_trace

    t0 = int(args.start_s * 1e6)
    tr = load_trace(cfg, args.dataset, args.trace, t0, t0 + int(args.duration_s * 1e6))
    tr.events["ts_us"] -= t0
    client = make_client(cfg, args.mode, vae_variant="vae_plain" if args.ablation == "plain_ae" else "vae",
                         classifier="rf" if args.ablation == "rf_classifier" else "auto")
    tags = reference_class_tags(cfg, tr, client)
    res = run_critiq(tr, cfg, None if args.policy == "baseline" else client, scheduler=args.scheduler,
                     policy=args.policy, ablation=args.ablation, eval_classes=tags)
    path = save_run(cfg, res, "adhoc", {"segment": f"{args.start_s:g}+{args.duration_s:g}s",
                                        "inference_mode": args.mode or cfg.huggingface.inference_mode})
    rec = {k: res.requests[k].to_numpy() for k in ("total_us", "eval_cls")}
    print(to_markdown(summarize(rec, list(cfg.eval.percentiles), by="eval_cls")))
    if not res.cycles.empty:
        print("mode share:", res.meta["mode_share"])
    print(f"[ok] saved {path}")
    return 0


def cmd_demo(cfg: Config, args: argparse.Namespace) -> int:
    """Terminal walkthrough: dataset, every tier on one real cycle (input -> output), results vs mq-deadline."""
    from critiq.demo import run_demo

    return run_demo(cfg, args.dataset, args.device, args.seed, args.duration_s, live=not args.no_live,
                    step=args.step, section=args.section, plain=args.plain, save_figures=args.save_figures,
                    list_sections=args.list)


def cmd_dashboard(cfg: Config, args: argparse.Namespace) -> int:
    """Launch the single-page Streamlit simulation view."""
    import subprocess

    app = cfg.root / "app" / "simulation_dashboard.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port)])


def cmd_run_all(cfg: Config, args: argparse.Namespace) -> int:
    """Run the whole project unattended (resumable)."""
    from critiq.run_all import STAGES, RunAll, StageError

    runner = RunAll(cfg, offline=args.offline, deploy=not args.no_deploy, jobs=args.jobs)
    if args.restart_from:
        runner.reset_from(args.restart_from)
    if args.status:
        for s in STAGES:
            st = runner.state.get(s, {})
            print(f"{'done' if st.get('done') else '....'}  {s:10s} {st.get('at', '')}")
        return 0
    try:
        runner.run(until=args.until)
    except StageError as e:
        print(f"\nSTOPPED - action needed:\n{e}", file=sys.stderr)
        return 3
    print("\nAll requested stages finished. Results: research/reports/SUMMARY.md")
    return 0


CALCULATIONS = ("latency_stats", "significance", "fairness_throughput", "robustness_eval", "overhead",
                "make_tables", "make_figures", "make_summary")


def cmd_experiment(cfg: Config, args: argparse.Namespace) -> int:
    """Run one experiment from research/experiments (or all of them)."""
    import json

    from critiq.experiments import EXPERIMENTS, run_experiment

    names = list(EXPERIMENTS) if args.name == "all" else [args.name]
    for n in names:
        print(json.dumps(run_experiment(cfg, n, mode=args.mode, n_jobs=args.jobs, force=args.force), indent=2))
    return 0


def cmd_calc(cfg: Config, args: argparse.Namespace) -> int:
    """Run calculation scripts from research/calculations (in dependency order for 'all')."""
    import os
    import runpy

    names = list(CALCULATIONS) if args.name == "all" else [args.name]
    if cfg.source:
        os.environ.setdefault("CRITIQ_CONFIG", str(cfg.source))
    os.environ.setdefault("CRITIQ_ROOT", str(cfg.root))
    for n in names:
        path = cfg.resolve_path("research") / "calculations" / f"{n}.py"
        if not path.is_file():
            print(f"error: no calculation script {path}", file=sys.stderr)
            return 2
        print(f"== {n}")
        try:
            runpy.run_path(str(path), run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                return int(e.code)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser."""
    p = argparse.ArgumentParser(prog="critiq", description="CritiQ v2 research tooling")
    p.add_argument("--version", action="version", version=f"critiq {__version__}")
    p.add_argument("--config", type=Path, default=None, help="config YAML (default configs/default.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="raw data utilities")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    data_sub.add_parser("check", help="check raw traces are present").set_defaults(func=cmd_data_check)

    pp = sub.add_parser("parse", help="parse raw traces to Parquet")
    pp.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    pp.add_argument("--files", nargs="+", help="explicit trace files (default: all in data/raw/<dataset>)")
    pp.add_argument("--chunk-rows", type=int, default=None, help="override parsing.chunk_rows")
    pp.add_argument("--max-devices", type=int, default=None, help="alibaba: keep first N devices")
    pp.add_argument("--time-window", default=None, help="alibaba: START:END seconds from trace start")
    pp.set_defaults(func=cmd_parse)

    dv = sub.add_parser("devices", help="build shared devices (several volumes on one disk array)")
    dv.add_argument("--force", action="store_true", help="rebuild devices that already exist")
    dv.set_defaults(func=cmd_devices)

    cp = sub.add_parser("calibrate", help="fit + validate the HDD model on MSR hosts")
    cp.add_argument("--traces", nargs="+", default=None)
    cp.add_argument("--max-requests", type=int, default=None, help="use only the first N requests per host")
    cp.set_defaults(func=cmd_calibrate)

    bp = sub.add_parser("baseline", help="latency percentiles per scheduler on one trace segment")
    bp.add_argument("--dataset", choices=DATASETS, required=True)
    bp.add_argument("--trace", required=True)
    bp.add_argument("--start-s", type=float, default=0.0)
    bp.add_argument("--duration-s", type=float, default=3600.0)
    bp.add_argument("--schedulers", nargs="+", default=["noop", "mq_deadline", "kyber", "bfq"])
    bp.set_defaults(func=cmd_baseline)

    fp = sub.add_parser("features", help="extract per-actor features (Tier 1)")
    fp.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    fp.add_argument("--traces", nargs="+", default=None)
    fp.add_argument("--max-cycles", type=int, default=None)
    fp.set_defaults(func=cmd_features)

    lp = sub.add_parser("labels", help="labelling tools")
    lsub = lp.add_subparsers(dest="labels_command", required=True)
    lsub.add_parser("dump-fiu-processes", help="FIU process candidates for human labelling").set_defaults(
        func=cmd_labels_dump)
    lsub.add_parser("msr-rules", help="MSR behaviour-rule sanity report").set_defaults(func=cmd_labels_rules)
    lsub.add_parser("relabel", help="re-derive saved priority labels for the current cost settings (no simulation)"
                    ).set_defaults(func=cmd_labels_relabel)
    lpp = lsub.add_parser("priority", help="system stats + aux targets + priority labels (needs the classifier)")
    lpp.add_argument("--jobs", type=int, default=-1)
    lpp.add_argument("--max-cycles", type=int, default=None)
    lpp.set_defaults(func=cmd_labels_priority)

    hp = sub.add_parser("hub", help="Hugging Face data push / model pull")
    hsub = hp.add_subparsers(dest="hub_command", required=True)
    hpush = hsub.add_parser("push-data", help="push stage 1 or 2 data to the dataset repo")
    hpush.add_argument("--stage", type=int, choices=[1, 2], required=True)
    hpush.add_argument("--dry-run", action="store_true", help="stage files locally without uploading")
    hpush.set_defaults(func=cmd_hub_push)
    hpull = hsub.add_parser("pull-models", help="download weights from the model repo")
    hpull.add_argument("--revision", default=None, help="override huggingface.model_revision")
    hpull.add_argument("--from-dir", type=Path, default=None, help="register a local model folder instead")
    hpull.set_defaults(func=cmd_hub_pull)

    rp = sub.add_parser("run", help="simulate one trace segment with CritiQ or a baseline")
    rp.add_argument("--dataset", choices=DATASETS, required=True)
    rp.add_argument("--trace", required=True)
    rp.add_argument("--start-s", type=float, default=0.0)
    rp.add_argument("--duration-s", type=float, default=60.0)
    rp.add_argument("--scheduler", default=None, choices=["noop", "mq_deadline", "kyber", "bfq", "priority"],
                    help="default: sim.scheduler from the config")
    rp.add_argument("--policy", default="critiq", choices=["critiq", "static_map", "baseline"])
    rp.add_argument("--ablation", default=None,
                    choices=["no_vae", "plain_ae", "single_window", "no_guard", "no_change_detector",
                             "rf_classifier", "homogeneous_bypass"])
    rp.add_argument("--mode", default=None, choices=["remote", "hub_local"], help="inference mode override")
    rp.set_defaults(func=cmd_run)

    dm = sub.add_parser("demo", help="terminal walkthrough: dataset, every tier input -> output, results")
    dm.add_argument("--dataset", choices=list(DATASETS), default="msr")
    dm.add_argument("--device", default=None, help="shared device to simulate live (default: mix_b)")
    dm.add_argument("--seed", type=int, default=None, help="which busy window (default: the first evaluation seed)")
    dm.add_argument("--duration-s", type=float, default=600.0, help="window length in seconds")
    dm.add_argument("--no-live", action="store_true",
                    help="no simulation: saved results, and the window saved by the last live run")
    dm.add_argument("--step", action="store_true", help="pause after every section (Press Enter to continue)")
    dm.add_argument("--section", default=None, metavar="N", help="show only section N (0-10); also 4-8 or 1,9")
    dm.add_argument("--plain", action="store_true", help="ASCII only, no colour")
    dm.add_argument("--save-figures", action="store_true",
                    help="also write the charts as PNG to research/results/figures/demo/")
    dm.add_argument("--list", action="store_true", help="list the sections and exit")
    dm.set_defaults(func=cmd_demo)

    dp = sub.add_parser("dashboard", help="open the Streamlit simulation view")
    dp.add_argument("--port", type=int, default=8501)
    dp.set_defaults(func=cmd_dashboard)

    ep = sub.add_parser("experiment", help="run an experiment defined in research/experiments")
    ep.add_argument("name", choices=["main_comparison", "typical_load", "ablations", "robustness",
                                     "api_consistency", "tuning", "all"])
    ep.add_argument("--mode", default=None, choices=["remote", "hub_local"])
    ep.add_argument("--jobs", type=int, default=1, help="parallel segments (joblib)")
    ep.add_argument("--force", action="store_true", help="re-run segments that already have results")
    ep.set_defaults(func=cmd_experiment)

    ra = sub.add_parser("run-all", help="everything from raw traces to SUMMARY.md, unattended and resumable")
    ra.add_argument("--offline", action="store_true", help="no Hugging Face: train and run locally only")
    ra.add_argument("--no-deploy", action="store_true", help="skip deploying the Space API")
    ra.add_argument("--jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    ra.add_argument("--until", choices=["check", "parse", "calibrate", "features", "push1", "train_rf", "labels",
                                        "push2", "train_vae", "train_mlp", "deploy", "pull", "research"])
    ra.add_argument("--restart-from", default=None, help="forget progress from this stage on and redo it")
    ra.add_argument("--status", action="store_true", help="show which stages are done")
    ra.set_defaults(func=cmd_run_all)

    calc = sub.add_parser("calc", help="run a calculation script from research/calculations")
    calc.add_argument("name", choices=[*CALCULATIONS, "all"])
    calc.set_defaults(func=cmd_calc)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``critiq`` console script."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles are often cp1252
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg, args.verbose)
    try:
        return int(args.func(cfg, args))
    except argparse.ArgumentTypeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
