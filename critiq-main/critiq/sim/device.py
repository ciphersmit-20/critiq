"""Disk service-time models (spec Section 11).

* :class:`HDDModel` — seek (√distance, scaled between ``seek_ms_min`` and
  ``seek_ms_max``) + average rotational delay + size / transfer rate. A request
  that starts within ``sequential_threshold_bytes`` of where the head stopped is
  sequential: no seek and no rotational delay.
* :class:`SSDModel` — per-op base latency + size / bandwidth, served by
  ``channels`` independent servers.

Models are deterministic (average rotation, no noise) so identical inputs give
identical simulations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from critiq.schema import OP_WRITE


class DeviceModel(Protocol):
    """Interface used by the simulation engine."""

    n_servers: int

    def service_us(self, op: int, offset: int, size: int) -> float:
        """Service time of one request; may update internal state (head position)."""
        ...

    def get_state(self) -> Any:
        """Opaque state for snapshot/restore."""
        ...

    def set_state(self, state: Any) -> None:
        """Restore state produced by :meth:`get_state`."""
        ...


@dataclass
class HDDModel:
    """Single-actuator rotating disk."""

    seek_ms_min: float = 0.5
    seek_ms_max: float = 8.0
    rotational_ms_avg: float = 4.17
    transfer_mb_s: float = 120.0
    sequential_threshold_bytes: int = 65536
    span_bytes: int = 1 << 40  # distance at which seek reaches seek_ms_max
    head: int = 0
    n_servers: int = 1

    def is_sequential(self, offset: int) -> bool:
        return abs(offset - self.head) <= self.sequential_threshold_bytes

    def positioning_us(self, offset: int) -> float:
        """Seek + rotation time to reach ``offset`` from the current head position."""
        dist = abs(offset - self.head)
        if dist <= self.sequential_threshold_bytes:
            return 0.0
        frac = min(1.0, math.sqrt(dist / self.span_bytes))
        seek_ms = self.seek_ms_min + (self.seek_ms_max - self.seek_ms_min) * frac
        return (seek_ms + self.rotational_ms_avg) * 1000.0

    def service_us(self, op: int, offset: int, size: int) -> float:
        t = self.positioning_us(offset) + size / (self.transfer_mb_s * 1e6) * 1e6
        self.head = offset + size
        return t

    def get_state(self) -> int:
        return self.head

    def set_state(self, state: int) -> None:
        self.head = int(state)


@dataclass
class SSDModel:
    """Flash device with parallel channels and no positioning cost."""

    base_us_read: float = 80.0
    base_us_write: float = 30.0
    bandwidth_mb_s: float = 500.0
    channels: int = 4

    @property
    def n_servers(self) -> int:
        return self.channels

    def service_us(self, op: int, offset: int, size: int) -> float:
        base = self.base_us_write if op == OP_WRITE else self.base_us_read
        return base + size / (self.bandwidth_mb_s * 1e6) * 1e6

    def get_state(self) -> None:
        return None

    def set_state(self, state: None) -> None:
        return None


def make_device(sim_cfg: Any, span_bytes: int | None = None, profile: str | None = None) -> DeviceModel:
    """Build the device named by ``sim.device_profile`` (or ``profile``) from config.

    Args:
        sim_cfg: the ``sim`` config section (mapping-like).
        span_bytes: largest offset seen in the trace; scales HDD seek distance.
        profile: override for ``sim.device_profile``.
    """
    prof = profile or sim_cfg["device_profile"]
    if prof == "hdd":
        h = sim_cfg["hdd"]
        return HDDModel(
            seek_ms_min=float(h["seek_ms_min"]),
            seek_ms_max=float(h["seek_ms_max"]),
            rotational_ms_avg=float(h["rotational_ms_avg"]),
            transfer_mb_s=float(h["transfer_mb_s"]),
            sequential_threshold_bytes=int(h["sequential_threshold_bytes"]),
            span_bytes=max(int(span_bytes or (1 << 40)), 1),
        )
    if prof == "ssd":
        s = sim_cfg["ssd"]
        return SSDModel(
            base_us_read=float(s["base_us_read"]),
            base_us_write=float(s["base_us_write"]),
            bandwidth_mb_s=float(s["bandwidth_mb_s"]),
            channels=int(s["channels"]),
        )
    raise ValueError(f"unknown device profile {prof!r}")
