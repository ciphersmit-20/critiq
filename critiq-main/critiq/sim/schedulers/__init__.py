"""Scheduler implementations (approximations of the Linux block schedulers)."""

from __future__ import annotations

from typing import Any

from critiq.sim.schedulers.base import Scheduler
from critiq.sim.schedulers.bfq import BFQScheduler
from critiq.sim.schedulers.kyber import KyberScheduler
from critiq.sim.schedulers.mq_deadline import MQDeadlineScheduler
from critiq.sim.schedulers.noop import NoopScheduler
from critiq.sim.schedulers.priority import PriorityScheduler

SCHEDULERS: tuple[str, ...] = ("noop", "mq_deadline", "kyber", "bfq", "priority")


def make_scheduler(name: str, sim_cfg: Any) -> Scheduler:
    """Build scheduler ``name`` with parameters from the ``sim`` config section."""
    if name == "noop":
        return NoopScheduler()
    if name == "priority":
        return PriorityScheduler(float(sim_cfg["starvation_promote_ms"]))
    if name == "mq_deadline":
        c = sim_cfg["mq_deadline"]
        return MQDeadlineScheduler(
            float(c["read_expire_ms"]), float(c["write_expire_ms"]), int(c["writes_starved"]), int(c["fifo_batch"]),
            float(c.get("prio_aging_expire_ms", 10000)),
        )
    if name == "kyber":
        c = sim_cfg["kyber"]
        return KyberScheduler(
            float(c["read_target_ms"]), float(c["write_target_ms"]), tuple(c["initial_depths"]),
            float(c["window_ms"]), int(c["sync_write_max_bytes"]),
        )
    if name == "bfq":
        c = sim_cfg["bfq"]
        return BFQScheduler(
            {int(k): float(v) for k, v in c["weights"].items()}, int(c["max_budget_requests"]),
            float(c["boost_idle_ms"]), float(c["boost_factor"]), float(c["boost_duration_ms"]),
        )
    raise ValueError(f"unknown scheduler {name!r}; expected one of {SCHEDULERS}")


__all__ = [
    "SCHEDULERS", "BFQScheduler", "KyberScheduler", "MQDeadlineScheduler", "NoopScheduler",
    "PriorityScheduler", "Scheduler", "make_scheduler",
]
