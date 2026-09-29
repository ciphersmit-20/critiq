"""Simulator tests: device models, schedulers, engine snapshot/restore, calibration."""

from __future__ import annotations

import time

import numpy as np
import pytest

from critiq.sim.calibrate import fit_hdd, idle_arrival_mask
from critiq.sim.device import HDDModel, SSDModel
from critiq.sim.engine import Engine, RequestArrays
from critiq.sim.schedulers import (
    BFQScheduler,
    KyberScheduler,
    MQDeadlineScheduler,
    NoopScheduler,
    PriorityScheduler,
    make_scheduler,
)


class ConstDevice:
    """Every request takes ``svc`` µs; one server."""

    def __init__(self, svc: float = 1000.0, n_servers: int = 1) -> None:
        self.svc = svc
        self.n_servers = n_servers

    def service_us(self, op: int, offset: int, size: int) -> float:
        return self.svc

    def get_state(self) -> None:
        return None

    def set_state(self, s: None) -> None:
        return None


def reqs(ts, actor=None, op=None, offset=None, size=None) -> RequestArrays:
    n = len(ts)
    return RequestArrays(
        ts=np.asarray(ts, np.int64),
        actor=np.asarray(actor if actor is not None else np.zeros(n), np.int32),
        op=np.asarray(op if op is not None else np.zeros(n), np.int8),
        offset=np.asarray(offset if offset is not None else np.arange(n) * 4096, np.int64),
        size=np.asarray(size if size is not None else np.full(n, 4096), np.int64),
    )


def dispatch_order(eng: Engine) -> list[int]:
    return list(np.argsort(eng.start_us, kind="stable"))


# ------------------------------------------------------------------ devices
def test_hdd_sequential_is_cheaper_than_random() -> None:
    hdd = HDDModel(span_bytes=1 << 30)
    t_first = hdd.service_us(0, 0, 4096)
    t_seq = hdd.service_us(0, 4096, 4096)
    t_rand = hdd.service_us(0, 1 << 29, 4096)
    assert t_seq == pytest.approx(4096 / 120e6 * 1e6)
    assert t_first == t_seq  # head starts at 0
    assert t_rand > t_seq + hdd.rotational_ms_avg * 1000


def test_hdd_seek_bounds() -> None:
    hdd = HDDModel(span_bytes=1 << 30, sequential_threshold_bytes=0)
    hdd.head = 0
    far = hdd.positioning_us(1 << 30)
    hdd.head = 0
    near = hdd.positioning_us(1)
    assert far == pytest.approx((8.0 + 4.17) * 1000)
    assert near == pytest.approx((0.5 + 7.5 * np.sqrt(1 / (1 << 30)) + 4.17) * 1000)


def test_ssd_channels_run_in_parallel() -> None:
    ssd = SSDModel(channels=4)
    eng = Engine(reqs([0, 0, 0, 0, 0]), ssd, NoopScheduler())
    eng.run()
    svc = ssd.service_us(0, 0, 4096)
    assert np.allclose(eng.start_us[:4], 0) and eng.start_us[4] == pytest.approx(svc)


# --------------------------------------------------------------- schedulers
def test_noop_is_fifo() -> None:
    eng = Engine(reqs([0, 10, 20, 30], actor=[0, 1, 2, 3]), ConstDevice(), NoopScheduler(), n_actors=4)
    eng.actor_prio[:] = [3, 2, 1, 0]
    eng.run()
    assert dispatch_order(eng) == [0, 1, 2, 3]
    assert eng.finish_us[3] == pytest.approx(4000)


def test_priority_strict_order() -> None:
    # request 0 occupies the device; 1..3 queue behind it with different priorities
    eng = Engine(reqs([0, 10, 20, 30], actor=[0, 1, 2, 3]), ConstDevice(), PriorityScheduler(500), n_actors=4)
    eng.actor_prio[:] = [2, 3, 1, 0]
    eng.run()
    assert dispatch_order(eng) == [0, 3, 2, 1]
    assert (eng.prio[[1, 2, 3]] == [3, 1, 0]).all()


def test_priority_starvation_promotion() -> None:
    # one P3 request waits while a stream of P0 requests arrives; it must be served
    # once it has waited 3 x promote interval (P3 -> P0), not after all P0 work.
    promote_ms = 5.0
    n0 = 60
    ts = [0, 1] + [2 + i for i in range(n0)]
    actor = [0, 1] + [0] * n0
    eng = Engine(reqs(ts, actor=actor), ConstDevice(1000.0), PriorityScheduler(promote_ms), n_actors=2)
    eng.actor_prio[:] = [0, 3]
    eng.run()
    wait_ms = (eng.start_us[1] - eng.ts[1]) / 1000
    assert 3 * promote_ms <= wait_ms <= 3 * promote_ms + 2
    assert eng.start_us[1] < np.nanmax(eng.start_us)


def test_mq_deadline_sector_order_within_batch() -> None:
    offs = [0, 900 * 4096, 100 * 4096, 500 * 4096, 300 * 4096]
    eng = Engine(reqs([0, 1, 2, 3, 4], offset=offs), ConstDevice(), MQDeadlineScheduler(), n_actors=1)
    eng.run()
    # request 0 dispatched immediately; the rest in ascending sector order after it
    assert dispatch_order(eng) == [0, 2, 4, 3, 1]


def test_mq_deadline_expiry_jumps_to_fifo_head() -> None:
    # a far-away read at t=1 would be passed over by a sequential stream, but its
    # 5 ms deadline expires and the next batch must start from it.
    n = 40
    ts = [0, 1] + [2 + i for i in range(n)]
    offs = [0, 10**12] + [(i + 1) * 4096 for i in range(n)]
    sched = MQDeadlineScheduler(read_expire_ms=5, fifo_batch=4)
    eng = Engine(reqs(ts, offset=offs), ConstDevice(1000.0), sched, n_actors=1)
    eng.run()
    wait_ms = (eng.start_us[1] - eng.ts[1]) / 1000
    assert wait_ms <= 5 + 4 + 1  # expiry + at most one batch in progress
    assert eng.start_us[1] < eng.start_us[-1]


def test_mq_deadline_writes_not_starved() -> None:
    n = 50
    ts = list(range(n + 1))
    op = [0] * n + [1]
    sched = MQDeadlineScheduler(fifo_batch=2, writes_starved=2)
    eng = Engine(reqs(ts, op=op), ConstDevice(), sched, n_actors=1)
    eng.run()
    assert eng.start_us[n] < np.nanmax(eng.start_us[:n])


def test_kyber_throttles_writes_when_reads_miss_target() -> None:
    # reads and large writes arrive together on a slow device: read latency blows
    # the 2 ms target, so the "other" domain depth must shrink.
    n = 400
    ts = np.repeat(np.arange(n // 2) * 1000, 2)
    op = np.tile([0, 1], n // 2)
    size = np.where(op == 1, 1 << 20, 4096)
    sched = KyberScheduler(window_ms=10)
    eng = Engine(reqs(ts, op=op, size=size), ConstDevice(3000.0), sched, n_actors=1)
    eng.advance_to(150_000)  # mid-overload (depths recover once the load ends)
    assert eng.scheduler.depth[2] < eng.scheduler.max_depth[2]
    eng.run()
    assert np.isfinite(eng.finish_us).all()


def test_bfq_weights_share_service() -> None:
    # two always-backlogged actors: P0 (800) vs P2 (100) -> ~8:1 service ratio
    n = 900
    ts = np.zeros(2 * n, np.int64)
    actor = np.tile([0, 1], n)
    sched = BFQScheduler(max_budget_requests=8)
    eng = Engine(reqs(ts, actor=actor), ConstDevice(), sched, n_actors=2)
    eng.actor_prio[:] = [0, 2]
    eng.advance_to(450 * 1000)
    served = np.bincount(eng.actor[np.isfinite(eng.start_us)], minlength=2)
    ratio = served[0] / served[1]
    assert 6.0 <= ratio <= 10.0


def test_bfq_idle_class_only_when_nothing_else_waits() -> None:
    ts = [0, 0, 0, 5000, 5000]
    actor = [0, 1, 0, 0, 1]
    eng = Engine(reqs(ts, actor=actor), ConstDevice(), BFQScheduler(), n_actors=2)
    eng.actor_prio[:] = [2, 3]
    eng.run()
    order = dispatch_order(eng)
    assert order.index(1) > order.index(2)  # idle-class request waits for actor 0's backlog
    assert order.index(4) > order.index(3)


def test_bfq_priority_change_mid_run() -> None:
    ts = np.zeros(40, np.int64)
    actor = np.tile([0, 1], 20)
    eng = Engine(reqs(ts, actor=actor), ConstDevice(), BFQScheduler(max_budget_requests=4), n_actors=2)
    eng.actor_prio[:] = [2, 3]
    eng.advance_to(5000)
    eng.set_priority(1, 0)
    eng.run()
    assert np.isfinite(eng.finish_us).all()


@pytest.mark.parametrize("name", ["noop", "mq_deadline", "kyber", "bfq", "priority"])
def test_all_requests_complete_and_are_conserved(name, cfg) -> None:
    rng = np.random.default_rng(0)
    n = 2000
    ts = np.sort(rng.integers(0, 2_000_000, n))
    r = reqs(ts, actor=rng.integers(0, 5, n), op=rng.integers(0, 2, n),
             offset=rng.integers(0, 1 << 30, n), size=rng.choice([4096, 65536], n))
    eng = Engine(r, HDDModel(span_bytes=1 << 30), make_scheduler(name, cfg.sim), n_actors=5)
    eng.actor_prio[:] = [0, 1, 2, 3, 2]
    eng.run()
    assert np.isfinite(eng.finish_us).all()
    assert (eng.start_us >= eng.ts).all()
    # single server: service intervals never overlap
    order = np.argsort(eng.start_us)
    assert (eng.start_us[order][1:] >= eng.finish_us[order][:-1] - 1e-6).all()
    assert eng.outstanding == 0 and eng.done


# ------------------------------------------------------------------ engine
@pytest.mark.parametrize("name", ["noop", "mq_deadline", "kyber", "bfq", "priority"])
def test_snapshot_restore_is_deterministic(name, cfg) -> None:
    rng = np.random.default_rng(1)
    n = 3000
    ts = np.sort(rng.integers(0, 3_000_000, n))
    r = reqs(ts, actor=rng.integers(0, 4, n), op=rng.integers(0, 2, n),
             offset=rng.integers(0, 1 << 30, n), size=rng.choice([4096, 131072], n))
    eng = Engine(r, HDDModel(span_bytes=1 << 30), make_scheduler(name, cfg.sim), n_actors=4)
    eng.advance_to(1_000_000)
    snap = eng.snapshot()
    eng.set_priority(0, 0)
    eng.run()
    first = eng.finish_us.copy()
    eng.restore(snap)
    eng.set_priority(1, 3)  # a different future
    eng.advance_to(2_000_000)
    eng.restore(snap)
    eng.set_priority(0, 0)
    eng.run()
    np.testing.assert_array_equal(first, eng.finish_us)


def test_engine_throughput_at_least_1m_per_minute(cfg) -> None:
    n = 200_000
    rng = np.random.default_rng(2)
    ts = np.cumsum(rng.integers(50, 150, n))
    r = reqs(ts, actor=rng.integers(0, 8, n), offset=rng.integers(0, 1 << 30, n))
    eng = Engine(r, ConstDevice(60.0), NoopScheduler(), n_actors=8)
    t = time.perf_counter()
    eng.run()
    rate_per_min = n / (time.perf_counter() - t) * 60
    assert rate_per_min >= 1_000_000, f"{rate_per_min:,.0f} requests/minute"


def test_unsorted_input_rejected() -> None:
    with pytest.raises(ValueError):
        Engine(reqs([10, 5]), ConstDevice(), NoopScheduler())


# ------------------------------------------------------------- calibration
def test_idle_arrival_mask() -> None:
    ts = np.array([0, 10, 50, 55, 200.0])
    resp = np.array([20, 20, 10, 100, 5.0])
    assert idle_arrival_mask(ts, resp).tolist() == [True, False, True, False, True]


def test_fit_recovers_known_parameters() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    span = 1 << 34
    truth = HDDModel(seek_ms_min=1.0, seek_ms_max=9.0, rotational_ms_avg=4.17, transfer_mb_s=100.0,
                     sequential_threshold_bytes=65536, span_bytes=span)
    off = rng.integers(0, span, n)
    seq = rng.random(n) < 0.3
    size = rng.choice([4096, 65536, 262144], n)
    for i in range(1, n):
        if seq[i]:
            off[i] = off[i - 1] + size[i - 1]
    resp = np.array([truth.service_us(0, int(o), int(s)) for o, s in zip(off, size, strict=True)])
    model, r2 = fit_hdd(off, size, resp, np.ones(n, bool), 4.17, 65536, span)
    assert r2 > 0.999
    assert model.seek_ms_min == pytest.approx(1.0, abs=0.05)
    assert model.seek_ms_max == pytest.approx(9.0, abs=0.1)
    assert model.transfer_mb_s == pytest.approx(100.0, rel=0.02)
