"""The CritiQ cycle loop: Tiers 1–7 every ``cycle_ms`` over a simulated trace.

``run_critiq`` replays a trace segment through the simulator. Every cycle:

1. **Observer** — advance the simulator to the cycle end; 12 features per
   eligible actor and the 60 system statistics (class mix from the stabilized
   classes actors held when each request arrived).
2. **Inference** — one ``infer_cycle`` call (remote API or hub_local weights):
   class/confidence per actor (Trace Transformer over the actor's request
   tokens), VAE fingerprint + OOD scores, MLP priority.
3. **Classifier** — stabilizer on the raw classes; the new stabilized
   classes tag each actor's *future* arrivals (so the class mix at runtime is
   built exactly like the training data).
4. **Fingerprinter** — ready / not ready / OOD.
5. **Guard** — FULL / CLASS_ONLY / BYPASS with a logged reason.
6. **Policy** — priorities for the mode; P0-share cap; starvation promotion.
7. **Actuator + Feedback** — apply changed priorities; per-cycle records;
   OOD buffer.

``policy`` selects what drives priorities: ``"critiq"`` (the full system),
``"static_map"`` (always CLASS_ONLY: the static class map) or ``"baseline"``
(no CritiQ at all). ``scheduler`` defaults to ``sim.scheduler``. ``ablation`` is one of :data:`ABLATIONS`
(``rf_classifier`` needs a client built with ``classifier="rf"``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import (
    FINGERPRINT_DIM,
    ActorFeatures,
    CycleInference,
    InferenceClient,
    InferenceUnavailable,
)
from critiq.sim.engine import DEFAULT_PRIORITY, RequestArrays
from critiq.sim.runner import build_engine
from critiq.tier1_observer.observer import Observer, extract_actor_features, tokens_fn
from critiq.tier2_classifier.classifier import Classifier, classify_actor_table
from critiq.tier3_fingerprinter.fingerprinter import Fingerprinter, FingerprintStatus
from critiq.tier4_guard.diversity import class_entropy_bits
from critiq.tier4_guard.guard import Guard, GuardInputs, Mode
from critiq.tier5_policy.policy import Policy
from critiq.tier6_actuator.sim_actuator import SimActuator
from critiq.tier7_feedback.feedback import Feedback
from critiq.traces import Trace

logger = logging.getLogger(__name__)

ABLATIONS: tuple[str, ...] = ("no_vae", "plain_ae", "single_window", "no_guard", "no_change_detector",
                              "rf_classifier", "homogeneous_bypass")
POLICIES: tuple[str, ...] = ("critiq", "static_map", "baseline")
TIERS: tuple[str, ...] = ("t1_observer", "inference", "t2_classifier", "t3_fingerprinter", "t4_guard",
                          "t5_policy", "t6_actuator", "t7_feedback")


@dataclass
class RunResult:
    """Outputs of one simulated run."""

    requests: pd.DataFrame
    cycles: pd.DataFrame
    meta: dict[str, Any]
    ood: pd.DataFrame = field(default_factory=pd.DataFrame)


def _local(client: InferenceClient) -> Any:
    """The client (or its local fallback) that can classify whole tables in-process, if any."""
    if hasattr(client, "classify_matrix"):
        return client
    fb = getattr(client, "clf_fallback", None)
    return fb if fb is not None and hasattr(fb, "classify_matrix") else None


def needs_tokens(client: InferenceClient) -> bool:
    """Does the client's classifier read request tokens (Trace Transformer)?"""
    local = _local(client)
    if local is not None:
        return bool(local.needs_tokens)
    try:
        return client.spec().extra.get("classifier") == "seq"
    except InferenceUnavailable:
        return False


def _proba_fn(client: InferenceClient) -> Callable[[np.ndarray, np.ndarray | None], np.ndarray]:
    local = _local(client)
    if local is not None:
        return local.classify_matrix

    def via_api(X: np.ndarray, tokens: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros((len(X), 5))
        for lo in range(0, len(X), 500):
            acts = [ActorFeatures(i, X[i], None if tokens is None else tokens[i])
                    for i in range(lo, min(lo + 500, len(X)))]
            for a in client.classify(acts):
                out[a.actor_id] = a.probabilities
        return out

    return via_api


def reference_class_tags(cfg: Config, trace: Trace, client: InferenceClient) -> np.ndarray:
    """Evaluation class per request, identical for every scheduler compared.

    Classes come from a replay at default priorities, classified + stabilized; each
    request gets its actor's stabilized class as of the end of the previous
    cycle (-1 before the actor's first classification).
    """
    af = extract_actor_features(cfg, trace)
    n = len(trace.events)
    tags = np.full(n, -1, dtype=np.int8)
    if af.empty:
        return tags
    cls = classify_actor_table(cfg, _proba_fn(client), af,
                               tokens_fn(cfg, trace) if needs_tokens(client) else None)
    cyc = int(cfg.cycle_ms * 1000)
    ts = trace.events["ts_us"].to_numpy(np.int64)
    actor = trace.events["actor_id"].to_numpy(np.int64)
    req_cycle = ts // cyc
    for a, g in cls.groupby("actor_id", sort=True):
        m = actor == int(a)
        c_a = g["cycle_idx"].to_numpy(np.int64)
        s_a = g["stab_class"].to_numpy(np.int8)
        idx = np.searchsorted(c_a, req_cycle[m], side="left") - 1
        tags[m] = np.where(idx >= 0, s_a[np.maximum(idx, 0)], -1)
    return tags


def _records_frame(engine: Any, eval_cls: np.ndarray | None) -> pd.DataFrame:
    rec = engine.records()
    df = pd.DataFrame(rec)
    df["eval_cls"] = eval_cls if eval_cls is not None else rec["cls"]
    return df


def run_critiq(
    trace: Trace,
    cfg: Config,
    client: InferenceClient | None = None,
    scheduler: str | None = None,
    policy: str = "critiq",
    ablation: str | None = None,
    eval_classes: np.ndarray | None = None,
    max_cycles: int | None = None,
    on_cycle: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Simulate ``trace`` under ``scheduler`` with CritiQ (or a baseline) driving priorities."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if ablation is not None and ablation not in ABLATIONS:
        raise ValueError(f"ablation must be one of {ABLATIONS}")
    scheduler = scheduler or str(cfg.sim.scheduler)
    req = RequestArrays.from_frame(trace.events)
    engine = build_engine(cfg, req, scheduler, trace.n_actors, trace.span_bytes, trace.spindles)
    meta: dict[str, Any] = {
        "dataset": trace.dataset, "trace": trace.name, "scheduler": scheduler, "policy": policy,
        "ablation": ablation, "config_hash": cfg.hash(), "n_requests": len(req), "n_actors": trace.n_actors,
    }
    if policy == "baseline":
        t = time.perf_counter()
        engine.run()
        meta.update(sim_seconds=time.perf_counter() - t, model_revision=None)
        return RunResult(_records_frame(engine, eval_classes), pd.DataFrame(), meta)
    if client is None:
        raise ValueError(f"policy {policy!r} needs an inference client")

    try:
        spec = client.spec()
        thresholds, revision = spec.ood_thresholds, spec.model_revision
        vae_variant = spec.extra.get("vae_variant", "vae")
    except InferenceUnavailable:
        thresholds, revision, vae_variant = {}, "unavailable", "unknown"
    if ablation == "plain_ae" and vae_variant != "vae_plain":
        raise ValueError("ablation plain_ae needs a hub_local client built with vae_variant='vae_plain'")
    with_tokens = needs_tokens(client)
    if ablation == "rf_classifier" and with_tokens:
        raise ValueError("ablation rf_classifier needs a hub_local client built with classifier='rf'")
    meta.update(model_revision=revision, vae_variant=vae_variant)

    cyc = int(cfg.cycle_ms * 1000)
    observer = Observer(cfg, req, trace.n_actors, trace.meta, engine)
    classifier = Classifier(cfg)
    fingerprinter = Fingerprinter(thresholds, ood_enabled=ablation != "no_vae")
    guard = Guard(cfg, enabled=ablation != "no_guard", change_detector=ablation != "no_change_detector",
                  homogeneous_mode="bypass" if ablation == "homogeneous_bypass" else None,
                  force_mode=Mode.CLASS_ONLY if policy == "static_map" else None)
    pol = Policy(cfg)
    actuator = SimActuator(engine)
    feedback = Feedback(cfg)
    use_vae = policy == "critiq" and ablation != "no_vae"
    n_windows = len(cfg.features.system_windows)

    rows: list[dict[str, Any]] = []
    n_cyc = (int(req.ts[-1]) // cyc + 1 + int(np.ceil(observer.window_s * 1e6 / cyc))) if len(req) else 0
    if max_cycles:
        n_cyc = min(n_cyc, max_cycles)
    c, prev_i = 0, 0
    last_seen = np.full(trace.n_actors, -(10 ** 9), dtype=np.int64)  # last cycle in which each actor issued I/O
    t_run = time.perf_counter()
    while c < n_cyc:
        t_end = (c + 1) * cyc
        tim: dict[str, float] = {}
        t0 = time.perf_counter()
        engine.advance_to(t_end)
        ids, feats = observer.actor_features(t_end)
        stats = observer.system_stats(t_end)
        if ablation == "single_window":
            stats[: 20 * (n_windows - 1)] = 0.0
        ready = observer.ready()
        arrivals = slice(prev_i, engine.i)
        n_arr = engine.i - prev_i
        sizes = req.size[arrivals]
        signals = {
            "iops": n_arr / (cyc / 1e6),
            "mean_size_log2": float(np.log2(sizes.mean())) if n_arr else float("nan"),
            "read_share": float((req.op[arrivals] == 0).mean()) if n_arr else float("nan"),
        }
        if n_arr:
            last_seen[np.unique(req.actor[arrivals])] = c
        n_present = int((last_seen > c - guard.entropy_cycles).sum())
        prev_i = engine.i
        toks = observer.actor_tokens(t_end, ids) if with_tokens and len(ids) else [None] * len(ids)
        actors = [ActorFeatures(int(a), f, t) for a, f, t in zip(ids, feats, toks, strict=True)]
        tim["t1_observer"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        inf: CycleInference | None
        try:
            inf = client.infer_cycle(c, stats if (use_vae and ready) else None, actors)
            rf_available = True
        except InferenceUnavailable as e:
            inf, rf_available = None, False
            logger.debug("cycle %d: no model available (%s)", c, e)
        inference_ok = inf is not None and inf.source != "fallback_clf"
        mlp_override: dict[int, int] = {}
        if ablation == "no_vae" and inf is not None and inf.actors and inference_ok:
            try:
                mlp_override = client.policy([0.0] * FINGERPRINT_DIM,
                                             [(a.actor_id, a.cls, a.confidence) for a in inf.actors])
            except InferenceUnavailable:
                mlp_override = {}
        tim["inference"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        decisions = classifier.update(c, inf.actors if inf else [])
        for d in decisions:
            engine.set_class(d.actor_id, d.stable_class)
        tim["t2_classifier"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if ablation == "no_vae":
            fp = FingerprintStatus("ready" if ready else "not_ready")
        else:
            fp = fingerprinter.evaluate(ready, inf.fingerprint if inf else None)
        tim["t3_fingerprinter"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        has_policy = bool(mlp_override) or bool(inf and any(a.priority is not None for a in inf.actors))
        entropy = class_entropy_bits([d.stable_class for d in decisions]) if decisions else 0.0
        mean_conf = float(np.mean([d.confidence for d in decisions])) if decisions else 1.0
        g = guard.step(GuardInputs(c, engine.i, rf_available, inference_ok, fp, mean_conf, entropy,
                                   has_policy, signals, len(decisions), n_present))
        if g.flush:
            observer.flush()
        tim["t4_guard"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        known = [int(a) for a in np.flatnonzero(engine.actor_prio != DEFAULT_PRIORITY)]
        prios = pol.decide(g.mode, decisions, inf, known, mlp_override)
        prios, capped = guard.enforce_p0_share(prios) if g.mode != Mode.BYPASS else (prios, False)
        tim["t5_policy"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        starved = feedback.starved_actors(engine, t_end)
        if starved and g.mode != Mode.BYPASS:
            prios = feedback.promote(prios, engine, starved)
        n_changed = actuator.apply(prios)
        tim["t6_actuator"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        n_done, p99_ms = feedback.cycle_latency(engine, t_end - cyc, t_end)
        if fp.ood:
            feedback.record_ood(c, stats, fp.recon_error, fp.mahalanobis)
        tim["t7_feedback"] = time.perf_counter() - t0

        row: dict[str, Any] = {
            "cycle_idx": c, "t_end_us": t_end, "mode": g.mode.name, "target_mode": g.target.name,
            "reason": g.reason, "n_actors": len(decisions), "n_arrivals": n_arr, "n_completed": n_done,
            "p99_ms_completed": p99_ms, "queue_depth": engine.queue_depth(), "n_changed": n_changed,
            "n_starved": len(starved), "p0_capped": capped, "entropy_bits": entropy, "mean_confidence": mean_conf,
            "fp_state": fp.state, "ood": fp.ood, "recon_error": fp.recon_error, "mahalanobis": fp.mahalanobis,
            "pred_p99_log": fp.pred_p99_log, "inference_source": inf.source if inf else "none",
            "inference_ms": inf.latency_ms if inf else float("nan"),
            "p0_share": (sum(1 for p in prios.values() if p == 0) / len(prios)) if prios else 0.0,
            "change_alarm": ",".join(g.alarm_signals),
        }
        row.update({f"ms_{k}": v * 1000 for k, v in tim.items()})
        rows.append(row)
        if on_cycle is not None:
            # the Tier 1 outputs and raw model outputs are passed along for displays (dashboard, demo)
            on_cycle({**row, "decisions": decisions, "priorities": prios, "actors": actors,
                      "system_stats": stats, "inference": inf})

        # jump over idle stretches (nothing arrives, nothing waits, windows empty)
        nxt = c + 1
        if engine.i < engine.n and observer.window_empty(t_end + cyc) and not len(engine.scheduler) \
                and not engine.busy:
            nxt = max(nxt, int(req.ts[engine.i]) // cyc)
            prev_i = engine.i
        c = nxt

    engine.run()
    cycles = pd.DataFrame(rows)
    meta.update(
        n_cycles=len(cycles), sim_seconds=time.perf_counter() - t_run,
        mode_share=cycles["mode"].value_counts(normalize=True).to_dict() if len(cycles) else {},
        priority_changes=actuator.total_changes, starvation_promotions=feedback.promotions_total,
        ood_buffer_rows=len(feedback.ood),
    )
    ood = pd.DataFrame(list(feedback.ood))
    return RunResult(_records_frame(engine, eval_classes), cycles, meta, ood)
