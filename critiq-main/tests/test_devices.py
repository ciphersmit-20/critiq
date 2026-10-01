"""Shared devices: several parsed volumes on one simulated disk array."""

from __future__ import annotations

import numpy as np
import yaml

from critiq.config import DEFAULT_CONFIG_PATH, load_config
from critiq.devices import build_devices
from critiq.sim.device import HDDModel
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.schedulers import make_scheduler
from critiq.traces import list_traces, load_trace
from tests.helpers import make_processed_trace


def _volume(cfg, name: str, key: str, seed: int) -> None:
    make_processed_trace(cfg, "msr", name, n=3000, duration_s=20.0, n_actors=1, seed=seed)
    d = cfg.resolve_path("processed") / "msr"
    # distinct actor key per volume, as real MSR volumes have
    amap = (d / f"{name}_actor_map.csv").read_text(encoding="utf-8").replace("host0_0", key)
    (d / f"{name}_actor_map.csv").write_text(amap, encoding="utf-8")


def test_device_merges_volumes_in_time_order_with_separate_offsets(tmp_path) -> None:
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["devices"]["msr"] = {"dev1": ["v1", "v2"]}
    data["split"]["holdout_traces"] = {"msr": ["dev1"]}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(tmp_path / "cfg.yaml", root=tmp_path)
    _volume(cfg, "v1", "a_0", 1)
    _volume(cfg, "v2", "b_0", 2)
    assert list_traces(cfg, "msr", volumes=True) == ["v1", "v2"]
    meta = build_devices(cfg, "msr")[0]
    assert list_traces(cfg, "msr") == ["dev1"]
    tr = load_trace(cfg, "msr", "dev1")
    ev = tr.events
    assert len(ev) == 6000 and tr.n_actors == 2 and meta["n_actors"] == 2
    assert (np.diff(ev["ts_us"].to_numpy()) >= 0).all()
    assert sorted(tr.actor_map["actor_key"]) == ["a_0", "b_0"]
    v1 = load_trace(cfg, "msr", "v1", volumes=True).events
    a, b = ev[ev["actor_id"] == 0], ev[ev["actor_id"] == 1]
    assert np.array_equal(a["offset_bytes"].to_numpy(), v1["offset_bytes"].to_numpy())
    assert b["offset_bytes"].min() > (a["offset_bytes"] + a["size_bytes"]).max()  # own byte range
    assert tr.spindles == meta["spindles"] >= 1
    assert build_devices(cfg, "msr")[0] == meta  # second call reuses the built device


def test_hdd_array_serves_in_parallel_and_restores_all_heads() -> None:
    hdd = HDDModel(span_bytes=1 << 30, n_servers=2)
    far = 1 << 29
    t_first = hdd.service_us(0, far, 4096)
    assert hdd.service_us(0, 0, 4096) < t_first  # the second disk's head is still at 0: no long seek
    state = hdd.get_state()
    hdd.service_us(0, 123 << 20, 4096)
    hdd.set_state(state)
    assert hdd.get_state() == state


def test_mq_deadline_serves_realtime_class_first_and_ages_idle(cfg) -> None:
    n = 40
    req = RequestArrays(ts=np.zeros(n, np.int64), actor=np.array([0, 1] * (n // 2), np.int32),
                        op=np.zeros(n, np.int8), offset=np.arange(n, dtype=np.int64) * (1 << 24),
                        size=np.full(n, 4096, np.int64))
    eng = Engine(req, HDDModel(span_bytes=1 << 30), make_scheduler("mq_deadline", cfg.sim), n_actors=2)
    eng.set_priority(0, 3)  # idle class
    eng.set_priority(1, 0)  # real-time class
    eng.run()
    start = eng.start_us
    # request 0 (idle class) is dispatched alone at t=0; after that every real-time request goes first
    assert start[1::2].max() <= start[2::2].min()

    plain = Engine(req, HDDModel(span_bytes=1 << 30), make_scheduler("mq_deadline", cfg.sim), n_actors=2)
    plain.run()
    assert plain.start_us[1::2].max() > plain.start_us[2::2].min()  # without priorities they interleave


def test_busy_segments_come_from_the_busiest_windows(cfg) -> None:
    from critiq.segments import busy_starts, load_profile, seeded_segment

    make_processed_trace(cfg, "msr", "m1", n=20000, duration_s=400.0, seed=5)
    counts = load_profile(cfg, "msr", "m1", 20.0)
    assert counts.sum() == 20000
    starts = busy_starts(cfg, "msr", "m1", "train", 20.0, 0.25)
    bins = (starts // 20_000_000).astype(int)
    lo, hi = 0, int(400 * 0.7) // 20  # windows of the train period
    assert len(bins) == 4 and bins.max() < hi
    assert counts[bins].min() >= np.sort(counts[lo:hi])[-4]
    picked = {seeded_segment(cfg, "msr", "m1", "train", 20.0, s, "busy", 0.25).name for s in range(42, 46)}
    assert len(picked) == 4  # consecutive seeds take different busy windows
    assert seeded_segment(cfg, "msr", "m1", "train", 20.0, 42, "busy", 0.25).name in picked
