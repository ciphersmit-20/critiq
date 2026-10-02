"""Tiers 3–7 unit tests and end-to-end pipeline runs on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from critiq.hub.pull_models import pull_models
from critiq.inference.contract import FingerprintResult
from critiq.inference.hub_local import HubLocalClient
from critiq.pipeline import ABLATIONS, reference_class_tags, run_critiq
from critiq.tier2_classifier.classifier import ClassDecision
from critiq.tier3_fingerprinter.fingerprinter import Fingerprinter, FingerprintStatus
from critiq.tier4_guard.diversity import class_entropy_bits
from critiq.tier4_guard.guard import Guard, GuardInputs, Mode
from critiq.tier4_guard.page_hinkley import MultiSignalDetector, PageHinkley
from critiq.tier5_policy.policy import Policy
from critiq.tier6_actuator.live_actuator import LiveActuator
from critiq.traces import load_trace
from tests.helpers import make_models, make_processed_trace

READY = FingerprintStatus("ready")


def inputs(**kw) -> GuardInputs:
    base = dict(cycle_idx=0, n_seen=10_000, rf_available=True, inference_ok=True, fingerprint=READY,
                mean_confidence=0.9, entropy_bits=1.5, has_policy=True, signals={}, n_actors=3)
    base.update(kw)
    return GuardInputs(**base)


# ------------------------------------------------------------------- guard
def test_guard_cold_start_then_full_after_hysteresis(cfg) -> None:
    g = Guard(cfg, change_detector=False)
    assert g.step(inputs(n_seen=10)).mode == Mode.CLASS_ONLY
    modes = [g.step(inputs()).mode for _ in range(3)]
    assert modes == [Mode.CLASS_ONLY, Mode.CLASS_ONLY, Mode.FULL]  # hysteresis_cycles = 3


def test_guard_drops_immediately_and_bypass_rules(cfg) -> None:
    g = Guard(cfg, change_detector=False)
    for _ in range(3):
        g.step(inputs())
    assert g.mode == Mode.FULL
    ood = FingerprintStatus("ready", ood=True)
    d = g.step(inputs(fingerprint=ood, mean_confidence=0.3))
    assert d.mode == Mode.BYPASS and "out-of-distribution" in d.reason
    assert g.step(inputs(fingerprint=ood, mean_confidence=0.9)).target == Mode.CLASS_ONLY
    assert g.step(inputs(rf_available=False)).mode == Mode.BYPASS
    g2 = Guard(cfg, change_detector=False)
    for _ in range(4):
        g2.step(inputs(entropy_bits=0.1))
    d = g2.step(inputs(entropy_bits=0.1))
    assert d.mode == Mode.CLASS_ONLY and "homogeneous" in d.reason  # default: the class map, not BYPASS
    assert g2.step(inputs(entropy_bits=0.1, n_present=3)).mode == Mode.CLASS_ONLY
    d = g2.step(inputs(entropy_bits=0.1, n_present=1))  # alone on the device: nothing to prioritise
    assert d.mode == Mode.BYPASS and "single actor" in d.reason
    g3 = Guard(cfg, homogeneous_mode="bypass")
    for _ in range(int(cfg.guard.entropy_bypass_cycles)):
        d = g3.step(inputs(entropy_bits=0.1))
    assert d.mode == Mode.BYPASS and "homogeneous" in d.reason
    assert g2.step(inputs(inference_ok=False)).target == Mode.CLASS_ONLY


def test_guard_change_alarm_flushes_and_holds(cfg) -> None:
    g = Guard(cfg)
    rng = np.random.default_rng(0)
    decisions = []
    for i in range(200):
        level = 100.0 if i < 100 else 5000.0
        decisions.append(g.step(inputs(signals={"iops": level + rng.normal(0, 5), "mean_size_log2": 12.0,
                                               "read_share": 0.5})))
    alarms = [i for i, d in enumerate(decisions) if d.flush]
    assert alarms and alarms[0] >= 100
    after = decisions[alarms[0]:alarms[0] + 3]
    assert all(d.mode == Mode.CLASS_ONLY for d in after) and "hold" in after[1].reason


def test_p0_share_cap(cfg) -> None:
    g = Guard(cfg)
    capped, did = g.enforce_p0_share({1: 0, 2: 0, 3: 0, 4: 2})
    assert did and capped == {1: 1, 2: 1, 3: 1, 4: 2}
    same, did = g.enforce_p0_share({1: 0, 2: 2, 3: 3})
    assert not did and same == {1: 0, 2: 2, 3: 3}


def test_page_hinkley_rare_on_noise_and_fires_on_shift() -> None:
    rng = np.random.default_rng(1)
    ph = PageHinkley(delta=0.005, threshold=50.0)
    false_alarms = sum(ph.update(x) for x in rng.normal(0, 1, 20_000))
    assert false_alarms <= 20  # about 1 per 1,500 stationary cycles with the spec's delta/threshold
    det = MultiSignalDetector(["a", "b"])
    fired = [det.update({"a": 0.0 + rng.normal(0, 1) + (8 if i > 300 else 0), "b": 1.0}) for i in range(600)]
    first = next(i for i, f in enumerate(fired) if f)
    assert 300 < first < 400 and fired[first] == ["a"]


def test_entropy() -> None:
    assert class_entropy_bits([0, 0, 0]) == 0.0
    assert class_entropy_bits([0, 1]) == pytest.approx(1.0)
    assert class_entropy_bits([0, 1], [99, 1]) < 0.1
    assert class_entropy_bits([]) == 0.0


def test_fingerprinter_states() -> None:
    f = Fingerprinter({"recon_error": 1.0, "mahalanobis": 5.0})
    assert f.evaluate(False, None).state == "not_ready"
    assert f.evaluate(True, None).state == "unavailable"
    fp = FingerprintResult([0.0] * 32, 2.0, 1.0, 0, 0.1, {})
    s = f.evaluate(True, fp)
    assert s.ready and s.ood and s.flags == {"recon": True, "mahalanobis": False}


def test_policy_modes(cfg) -> None:
    p = Policy(cfg)
    ds = [ClassDecision(1, 0, 0.9, 0.5, 0, False), ClassDecision(2, 4, 0.9, 0.5, 4, False)]
    assert p.decide(Mode.CLASS_ONLY, ds, None, []) == {1: 0, 2: 3}
    assert p.decide(Mode.BYPASS, ds, None, [7, 9]) == {7: 2, 9: 2}
    assert p.decide(Mode.FULL, ds, None, [], mlp_override={1: 1}) == {1: 0, 2: 3}  # no inference -> map


def test_live_actuator_is_track_b_stub() -> None:
    with pytest.raises(NotImplementedError, match="Track B: live mode"):
        LiveActuator()


# ---------------------------------------------------------- end to end
@pytest.fixture
def setup(tmp_path, cfg):
    make_processed_trace(cfg, "msr", "m1", n=8000, duration_s=40.0, seed=4)
    pull_models(cfg, from_dir=make_models(tmp_path / "snapshot"))
    return cfg, load_trace(cfg, "msr", "m1")


def test_run_baseline_static_and_critiq(setup) -> None:
    cfg, tr = setup
    client = HubLocalClient(cfg)
    tags = reference_class_tags(cfg, tr, client)
    assert len(tags) == len(tr.events) and (tags >= 0).mean() > 0.5
    base = run_critiq(tr, cfg, policy="baseline", eval_classes=tags)
    assert base.requests["total_us"].notna().all() and base.cycles.empty
    static = run_critiq(tr, cfg, client, policy="static_map", eval_classes=tags)
    assert set(static.cycles["mode"]) <= {"CLASS_ONLY", "BYPASS"}
    full = run_critiq(tr, cfg, client, policy="critiq", eval_classes=tags)
    assert full.requests["total_us"].notna().all()
    assert "FULL" in set(full.cycles["mode"])
    assert full.meta["model_revision"] == "local:snapshot"
    assert {f"ms_{t}" for t in ("t1_observer", "inference", "t4_guard")} <= set(full.cycles.columns)
    assert (full.requests["eval_cls"].to_numpy() == tags).all()


@pytest.mark.parametrize("ablation", [a for a in ABLATIONS if a != "plain_ae"])
def test_ablations_run(setup, ablation) -> None:
    cfg, tr = setup
    res = run_critiq(tr, cfg, HubLocalClient(cfg), policy="critiq", ablation=ablation, max_cycles=40)
    assert len(res.cycles) > 0 and res.meta["ablation"] == ablation


def test_plain_ae_needs_matching_client(setup) -> None:
    cfg, tr = setup
    with pytest.raises(ValueError, match="vae_plain"):
        run_critiq(tr, cfg, HubLocalClient(cfg), ablation="plain_ae", max_cycles=5)
    res = run_critiq(tr, cfg, HubLocalClient(cfg, vae_variant="vae_plain"), ablation="plain_ae", max_cycles=20)
    assert res.meta["vae_variant"] == "vae_plain"


def test_demo_prints_a_live_comparison_and_handles_missing_results(setup, capsys) -> None:
    from critiq.demo import run_demo

    cfg, _ = setup
    assert run_demo(cfg, device="m1", duration_s=20.0) == 0
    out = capsys.readouterr().out
    for part in ("STEP 1. INPUT", "STEP 2. THE PIPELINE", "STEP 3. OUTPUT", "Tier 1: Observer",
                 "Tier 2: Classifier", "Tier 3: Fingerprinter", "Tier 4: Guard", "Tier 5: Policy",
                 "Tier 6: Actuator", "Tier 7: Feedback", "plain mq-deadline", "+ CritiQ"):
        assert part in out, part
    assert "no saved experiment results yet" in out  # nothing in research/ for this temporary project
    assert run_demo(cfg, device="nope") == 2
    assert run_demo(cfg, live=False) == 0
