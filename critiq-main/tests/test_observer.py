"""Tier 1 feature tests and the model-code contract (vendored copy == Colab copy)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from critiq.inference.contract import ACTOR_FEATURES, SYSTEM_STATS, feature_spec
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.schedulers import NoopScheduler
from critiq.tier1_observer.observer import Observer, extract_actor_features, extract_system_stats, time_of_day_fn
from critiq.tier2_classifier.stabilizer import Stabilizer
from critiq.traces import Trace

MAIN = Path(__file__).resolve().parents[1]
COLAB_MODELS = MAIN.parent / "critiq-colab" / "critiq_models"
VENDOR = MAIN / "critiq" / "inference" / "_vendor" / "critiq_models"


def make_trace(ts, actor, op, offset, size, meta=None) -> Trace:
    n_act = int(max(actor)) + 1
    ev = pd.DataFrame({
        "ts_us": np.asarray(ts, np.int64), "actor_id": np.asarray(actor, np.int32),
        "actor_key": [f"a{a}" for a in actor], "op": np.asarray(op, np.int8),
        "offset_bytes": np.asarray(offset, np.int64), "size_bytes": np.asarray(size, np.int32),
        "proc_name": "", "resp_us": np.nan, "dataset": "msr", "trace_name": "t",
    })
    amap = pd.DataFrame({"actor_id": range(n_act), "actor_key": [f"a{a}" for a in range(n_act)]})
    m = {"duration_s": float(ts[-1]) / 1e6, "timestamp_epoch": "unknown", "base_ts_us_abs": 0}
    m.update(meta or {})
    return Trace("msr", "t", ev, amap, m)


def observer_at(cfg, trace: Trace, t_end: float) -> Observer:
    req = RequestArrays.from_frame(trace.events)
    eng = Engine(req, _Const(), NoopScheduler(), n_actors=trace.n_actors)
    obs = Observer(cfg, req, trace.n_actors, trace.meta, eng)
    eng.advance_to(t_end)
    return obs


class _Const:
    n_servers = 1

    def service_us(self, op, offset, size):
        return 10.0

    def get_state(self):
        return None

    def set_state(self, s):
        return None


# -------------------------------------------------------------- contract
def test_vendored_model_code_matches_colab_copy() -> None:
    if not COLAB_MODELS.is_dir():
        pytest.skip("critiq-colab not checked out next to critiq-main")
    for name in ("__init__.py", "architectures.py", "feature_spec.py", "io.py", "runtime.py"):
        a = hashlib.sha256((COLAB_MODELS / name).read_bytes()).hexdigest()
        b = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        assert a == b, f"{name} differs: run `python tools/sync_vendor.py`"


def test_feature_spec_matches_config(cfg) -> None:
    assert list(cfg.features.system_windows) == list(feature_spec.SYSTEM_WINDOWS)
    assert list(cfg.features.size_hist_bins_log2) == list(feature_spec.SIZE_HIST_BINS_LOG2)
    assert list(cfg.classes) == list(feature_spec.CLASSES)
    assert len(ACTOR_FEATURES) == 12 and len(SYSTEM_STATS) == 60 and len(feature_spec.POLICY_FEATURES) == 38


# ---------------------------------------------------------- actor features
def test_sequential_stream_seq_score_one(cfg) -> None:
    n = 100
    ts = np.arange(n) * 1000
    tr = make_trace(ts, [0] * n, [0] * n, np.arange(n) * 4096, [4096] * n)
    obs = observer_at(cfg, tr, 100_000)
    ids, f = obs.actor_features(100_000)
    assert ids.tolist() == [0]
    assert f[0, ACTOR_FEATURES.index("seq_score")] == 1.0


def test_random_stream_seq_score_low(cfg) -> None:
    rng = np.random.default_rng(0)
    n = 200
    ts = np.arange(n) * 1000
    tr = make_trace(ts, [0] * n, [0] * n, rng.integers(0, 1 << 20, n) * 4096, [4096] * n)
    obs = observer_at(cfg, tr, 200_000)
    _, f = obs.actor_features(200_000)
    assert f[0, ACTOR_FEATURES.index("seq_score")] < 0.1


def test_rates_and_ratios_match_hand_computation(cfg) -> None:
    # actor 0: 10 requests in the last second: 6 reads of 8 KiB, 4 writes of 4 KiB, every 100 ms
    ts = np.arange(10) * 100_000 + 50_000
    op = [0, 0, 1, 0, 1, 0, 0, 1, 0, 1]
    size = [8192 if o == 0 else 4096 for o in op]
    offs = np.arange(10) * 1_000_000
    tr = make_trace(ts, [0] * 10, op, offs, size)
    t_end = 1_000_000
    obs = observer_at(cfg, tr, t_end)
    ids, f = obs.actor_features(t_end)
    row = dict(zip(ACTOR_FEATURES, f[0], strict=True))
    assert row["read_ratio"] == pytest.approx(0.6)
    assert row["iops"] == pytest.approx(10.0)
    assert row["mbps"] == pytest.approx((6 * 8192 + 4 * 4096) / 1e6)
    assert row["small_write_share"] == pytest.approx(0.4)
    assert row["mean_size_log2"] == pytest.approx(np.log2((6 * 8192 + 4 * 4096) / 10))
    assert row["gap_mean_us"] == pytest.approx(100_000)
    assert row["gap_cv"] == pytest.approx(0.0)
    assert row["offset_spread"] == pytest.approx(9_000_000 / (9_000_000 + 4096))
    assert row["seq_score"] == 0.0
    assert row["time_of_day"] == 0.0


def test_min_requests_filter(cfg) -> None:
    ts = np.arange(12) * 10_000
    actor = [0] * 8 + [1] * 4
    tr = make_trace(ts, actor, [0] * 12, np.arange(12) * 4096, [4096] * 12)
    ids, _ = observer_at(cfg, tr, 200_000).actor_features(200_000)
    assert ids.tolist() == [0]


def test_time_of_day_msr_filetime() -> None:
    # 2007-02-22 17:00:00 UTC expressed as FILETIME microseconds
    base = 12816637200000000
    tod = time_of_day_fn({"timestamp_epoch": "windows_filetime_1601_utc", "base_ts_us_abs": base})
    assert tod(0) == pytest.approx(17 / 24)
    assert time_of_day_fn({"timestamp_epoch": "unverified", "base_ts_us_abs": 5})(123) == 0.0


# ------------------------------------------------------------ system stats
def test_system_stats_has_60_values_and_valid_fractions(cfg) -> None:
    rng = np.random.default_rng(1)
    n = 400
    ts = np.cumsum(rng.integers(100, 2000, n))
    tr = make_trace(ts, rng.integers(0, 3, n), rng.integers(0, 2, n), rng.integers(0, 1 << 30, n),
                    rng.choice([4096, 65536, 2 << 20], n))
    obs = observer_at(cfg, tr, float(ts[-1]) + 1)
    s = obs.system_stats(float(ts[-1]) + 1)
    assert s.shape == (60,)
    for w in range(3):
        block = s[w * 20:(w + 1) * 20]
        assert block[:8].sum() == pytest.approx(1.0)
        assert block[15:20].sum() == 0.0  # no classes assigned yet
    assert obs.ready()
    obs.flush()
    assert not obs.ready()
    assert (obs.system_stats(float(ts[-1]) + 1) == 0).all()


def test_class_mix_uses_class_at_arrival(cfg) -> None:
    n = 32
    ts = np.arange(n) * 1000
    tr = make_trace(ts, [0] * n, [0] * n, np.arange(n) * 4096, [4096] * n)
    req = RequestArrays.from_frame(tr.events)
    eng = Engine(req, _Const(), NoopScheduler(), n_actors=1)
    obs = Observer(cfg, req, 1, tr.meta, eng)
    eng.advance_to(16_000)       # first 16 requests: class unknown
    eng.set_class(0, 2)
    eng.advance_to(32_000)       # next 16: class 2
    s = obs.system_stats(32_000)
    w16, w64 = s[0:20], s[20:40]
    assert w16[15 + 2] == 1.0
    assert w64[15 + 2] == pytest.approx(0.5)


# ---------------------------------------------------------- extraction
def test_extract_actor_and_system_tables(cfg) -> None:
    rng = np.random.default_rng(2)
    n = 3000
    ts = np.sort(rng.integers(0, 20_000_000, n))
    tr = make_trace(ts, rng.integers(0, 4, n), rng.integers(0, 2, n), rng.integers(0, 1 << 30, n),
                    rng.choice([4096, 65536], n))
    af = extract_actor_features(cfg, tr)
    assert list(af.columns[4:16]) == list(ACTOR_FEATURES)
    assert set(af["split"]) == {"train", "val", "test"}
    assert (af.groupby("cycle_idx")["actor_id"].nunique() <= 4).all()
    stab = af[["cycle_idx", "actor_id"]].assign(stab_class=af["actor_id"] % 5)
    sf = extract_system_stats(cfg, tr, stab, clf_revision="abc123")
    assert list(sf.columns[4:64]) == list(SYSTEM_STATS)
    assert (sf["clf_revision"] == "abc123").all()
    assert sf["aux_target"].notna().mean() > 0.8
    later = sf[sf["cycle_idx"] > af["cycle_idx"].min() + 10]
    assert later[[c for c in SYSTEM_STATS if "class_mix" in c]].to_numpy().sum() > 0


# ------------------------------------------------------------- stabilizer
def test_stabilizer_needs_two_consecutive_wins() -> None:
    st = Stabilizer(consecutive_wins=2, instant_switch_confidence=0.8)
    assert st.update(0, [7], [1], [0.5])[0].tolist() == [1]      # first seen: adopt
    cls, ch = st.update(1, [7], [2], [0.5])
    assert cls.tolist() == [1] and not ch[0]
    cls, ch = st.update(2, [7], [2], [0.5])
    assert cls.tolist() == [2] and ch[0]


def test_stabilizer_instant_switch_and_broken_streak() -> None:
    st = Stabilizer()
    st.update(0, [1], [0], [0.9])
    assert st.update(1, [1], [3], [0.95])[0].tolist() == [3]     # confident: instant
    st.update(2, [1], [4], [0.5])
    assert st.update(4, [1], [4], [0.5])[0].tolist() == [3]      # absent in cycle 3: streak broken
    assert st.update(5, [1], [4], [0.5])[0].tolist() == [4]
