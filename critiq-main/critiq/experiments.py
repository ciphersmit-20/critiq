"""Run the experiments defined in ``research/experiments/*.yaml`` (spec Section 15.1).

``critiq experiment <name>`` builds every (segment, seed) of the experiment,
runs every arm on it and saves each run under
``research/results/runs/<experiment>/<run_id>/``. All arms of one segment are
evaluated on the same reference class tags. Finished runs are skipped unless
``force`` is set, so long experiments can be resumed. Segments run in
parallel with joblib (each worker loads its own model client).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from joblib import Parallel, delayed

from critiq.api_consistency import compare_clients
from critiq.config import Config
from critiq.inference.client import make_client
from critiq.pipeline import reference_class_tags, run_critiq
from critiq.reporting import write_json, write_table
from critiq.runs import make_run_id, runs_root, save_run
from critiq.segments import (
    actors_with_class,
    busiest_actor,
    filter_actors,
    first_seconds,
    merge,
    seeded_segment,
    splice,
)
from critiq.traces import Trace, holdout_traces, list_traces

logger = logging.getLogger(__name__)

CLASS_IDS = {"latency_critical": 0, "interactive": 1, "throughput": 2, "maintenance": 3, "system": 4}


@dataclass
class Job:
    """One segment of one experiment, to be run under every arm."""

    experiment: str
    test: str
    kind: str
    dataset: str
    traces: list[str]
    seed: int
    params: dict[str, Any] = field(default_factory=dict)


def experiments_dir(cfg: Config) -> Path:
    return cfg.resolve_path("research") / "experiments"


def load_experiment(cfg: Config, name: str) -> dict[str, Any]:
    p = experiments_dir(cfg) / f"{name}.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"no experiment definition {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _seeds(cfg: Config, spec: dict[str, Any]) -> list[int]:
    s = spec.get("seeds", "eval")
    return [int(x) for x in (cfg.eval.seeds if s == "eval" else s)]


def _traces(cfg: Config, dataset: str, which: Any) -> list[str]:
    names = list_traces(cfg, dataset)
    if which in (None, "all"):
        return names
    if which == "first":
        return names[:1]
    if which == "holdout":
        return sorted(holdout_traces(cfg, dataset))
    return [t for t in which if t in names]


def plan(cfg: Config, name: str) -> list[Job]:
    """Expand an experiment definition into jobs (skipping datasets that are not parsed)."""
    spec = load_experiment(cfg, name)
    seeds = _seeds(cfg, spec)
    jobs: list[Job] = []
    for seg in spec.get("segments", []):
        for tr in _traces(cfg, seg["dataset"], seg.get("traces")):
            for s in seeds:
                jobs.append(Job(name, "segment", "segment", seg["dataset"], [tr], s, dict(seg)))
    for t in spec.get("tests", []):
        kind = t["kind"]
        if kind == "calibration":
            continue
        if kind == "mix":
            names = list_traces(cfg, t["dataset"])
            lo, hi = t.get("n_traces", [5, 10])
            for s in seeds:
                if len(names) >= 2:
                    rng = np.random.default_rng(s)
                    n = int(min(len(names), rng.integers(lo, hi + 1)))
                    pick = sorted(rng.choice(names, size=n, replace=False).tolist())
                    jobs.append(Job(name, t["name"], kind, t["dataset"], pick, s, dict(t)))
            continue
        datasets = t["dataset"] if isinstance(t["dataset"], list) else [t["dataset"]]
        for ds in datasets:
            for tr in _traces(cfg, ds, t.get("traces")):
                for s in (seeds[:1] if kind == "cold_start" else seeds):
                    jobs.append(Job(name, t["name"], kind, ds, [tr], s, dict(t)))
    return jobs


def build_trace(cfg: Config, job: Job, client: Any) -> tuple[Trace | None, str]:
    """The segment a job runs on, or ``(None, reason)`` when the test cannot be built."""
    p, ds, tr, s = job.params, job.dataset, job.traces[0], job.seed
    period = p.get("period", "test")
    if job.kind == "segment":
        return seeded_segment(cfg, ds, tr, period, float(p["segment_s"]), s, p.get("pick", "random"),
                              float(p.get("busy_fraction", 0.1))), ""
    if job.kind == "cold_start":
        return first_seconds(cfg, ds, tr, period, float(p.get("seconds", 10))), ""
    if job.kind == "homogeneous":
        seg = seeded_segment(cfg, ds, tr, period, float(p["segment_s"]), s)
        return (filter_actors(seg, [busiest_actor(seg)], "~homog"), "") if len(seg.events) else (None, "empty")
    if job.kind == "all_critical":
        seg = seeded_segment(cfg, ds, tr, period, float(p["segment_s"]), s)
        keys = actors_with_class(seg, reference_class_tags(cfg, seg, client), CLASS_IDS["latency_critical"])
        return (filter_actors(seg, keys, "~critical"), "") if keys else (None, "no latency-critical actors")
    if job.kind == "shift":
        base = seeded_segment(cfg, ds, tr, period, float(p["segment_s"]), s)
        src = seeded_segment(cfg, ds, tr, period, float(p["segment_s"]), s + 1000)
        keys = actors_with_class(src, reference_class_tags(cfg, src, client), CLASS_IDS[p.get("shift_class",
                                                                                               "maintenance")])
        if not keys:
            return None, f"no {p.get('shift_class', 'maintenance')} actors to splice"
        return splice(base, filter_actors(src, keys, ""), float(p.get("at_s", 60))), ""
    if job.kind == "mix":
        parts = [seeded_segment(cfg, ds, t, period, float(p["segment_s"]), s) for t in job.traces]
        return merge([x for x in parts if len(x.events)], f"mix{len(job.traces)}"), ""
    raise ValueError(f"unknown test kind {job.kind!r}")


def run_job(cfg: Config, job: Job, arms: list[dict[str, Any]], mode: str | None,
            force: bool) -> list[str]:
    """Run every arm on one job's segment (worker process entry point)."""
    clients: dict[str, Any] = {}

    def client_for(ablation: str | None) -> Any:
        variant = "vae_plain" if ablation == "plain_ae" else "vae"
        classifier = "rf" if ablation == "rf_classifier" else "auto"
        if (variant, classifier) not in clients:
            clients[(variant, classifier)] = make_client(cfg, mode, vae_variant=variant, classifier=classifier)
        return clients[(variant, classifier)]

    trace, why = build_trace(cfg, job, client_for(None))
    if trace is None or not len(trace.events):
        logger.warning("%s/%s seed %d skipped: %s", job.test, job.traces, job.seed, why or "empty segment")
        return []
    segment = f"{job.test}:{trace.name}"
    tags = None
    saved = []
    for arm in arms:
        meta = {"dataset": trace.dataset, "trace": "+".join(job.traces), "segment": segment,
                "scheduler": arm["scheduler"], "policy": arm["policy"], "ablation": arm.get("ablation"),
                "seed": job.seed}
        out = runs_root(cfg) / job.experiment / make_run_id(meta)
        if (out / "run.json").is_file() and not force:
            saved.append(str(out))
            continue
        if tags is None:
            tags = reference_class_tags(cfg, trace, client_for(None))
        client = None if arm["policy"] == "baseline" else client_for(arm.get("ablation"))
        res = run_critiq(trace, cfg, client, scheduler=arm["scheduler"], policy=arm["policy"],
                         ablation=arm.get("ablation"), eval_classes=tags)
        res.meta["trace"] = meta["trace"]
        saved.append(str(save_run(cfg, res, job.experiment, {
            "arm": arm["name"], "test": job.test, "segment": segment, "seed": job.seed,
            "inference_mode": mode or str(cfg.huggingface.inference_mode),
        })))
    return saved


def run_api_consistency(cfg: Config, spec: dict[str, Any]) -> dict[str, Any]:
    """Remote vs hub_local decision comparison; writes a table and a JSON summary."""
    from critiq.inference.contract import InferenceUnavailable
    from critiq.inference.hub_local import HubLocalClient
    from critiq.inference.remote import RemoteClient

    out = cfg.resolve_path("research") / "results"
    try:
        remote, local = RemoteClient.from_config(cfg), HubLocalClient(cfg)
        remote.health()
    except InferenceUnavailable as e:
        summary = {"skipped": f"Space or local models unavailable: {e}"}
        write_json(summary, out / "tables" / "api_consistency_summary.json")
        logger.warning("api_consistency skipped: %s", e)
        return summary
    rows, tables = [], []
    for seg in spec.get("segments", []):
        for tr in _traces(cfg, seg["dataset"], seg.get("traces")):
            for s in _seeds(cfg, spec):
                trace = seeded_segment(cfg, seg["dataset"], tr, seg.get("period", "test"), float(seg["segment_s"]), s,
                                       seg.get("pick", "random"), float(seg.get("busy_fraction", 0.1)))
                table, summ = compare_clients(trace, cfg, remote, local)
                table["segment"] = trace.name
                tables.append(table)
                rows.append({"segment": trace.name, "seed": s, **summ})
    import pandas as pd

    df = pd.DataFrame(rows)
    write_table(df, out / "tables", "api_consistency", title="Remote vs hub_local decisions")
    if tables:
        pd.concat(tables, ignore_index=True).drop(columns=["classes_remote", "classes_local", "priorities_remote",
                                                           "priorities_local"]).to_parquet(
            runs_root(cfg) / "api_consistency_cycles.parquet", index=False)
    summary = {"segments": len(df), "cycles": int(df["cycles"].sum()) if len(df) else 0,
               "identical": bool(df["identical"].all()) if len(df) else False}
    write_json(summary, out / "tables" / "api_consistency_summary.json")
    return summary


def run_experiment(cfg: Config, name: str, mode: str | None = None, n_jobs: int = 1,
                   force: bool = False) -> dict[str, Any]:
    """Run one named experiment; returns a small summary."""
    spec = load_experiment(cfg, name)
    if name == "api_consistency":
        return run_api_consistency(cfg, spec)
    jobs = plan(cfg, name)
    if not jobs:
        logger.warning("%s: nothing to run (no parsed traces for its datasets?)", name)
        return {"experiment": name, "jobs": 0, "runs": 0}
    calls = [delayed(run_job)(cfg, j, spec["arms"], mode, force) for j in jobs]
    results = Parallel(n_jobs=n_jobs)(calls) if n_jobs != 1 else [c[0](*c[1], **c[2]) for c in calls]
    runs = [r for rs in results for r in rs]
    logger.info("%s: %d jobs, %d runs", name, len(jobs), len(runs))
    return {"experiment": name, "jobs": len(jobs), "runs": len(runs)}


EXPERIMENTS: tuple[str, ...] = ("main_comparison", "typical_load", "ablations", "robustness", "api_consistency")
# "tuning" (validation-period windows, for design decisions) is run by name only, never by "all".
