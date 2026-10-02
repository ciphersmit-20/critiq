"""Tier 4 Guard: choose FULL / CLASS_ONLY / BYPASS every cycle (spec Section 12).

Rules, checked in order (the first that applies sets the *target* mode):

1. no model available at all                         → BYPASS
2. fewer than ``cold_start_requests`` seen             → CLASS_ONLY (cold start)
3. Page-Hinkley alarm on iops / mean size / read share → CLASS_ONLY for
   ``change_rf_only_cycles`` cycles, and the Observer's windows are flushed
4. class entropy < ``entropy_bypass_bits`` for ``entropy_bypass_cycles`` cycles (all active
   actors in one class) → ``guard.homogeneous_mode``: CLASS_ONLY by default. With priority
   classes the class map gives same-class actors the same priority, so it changes nothing
   among them, while BYPASS would also drop the standing demotion of background actors that
   are only momentarily quiet. ``homogeneous_mode: bypass`` (ablation ``homogeneous_bypass``)
   restores the original rule. If only **one** actor has used the device during those cycles
   the Guard always bypasses: priorities could then only reorder that actor's own requests
   (its class changes over time), which can only hurt.
5. inference unavailable but the RF still answers      → CLASS_ONLY
6. fingerprint not ready / not available               → CLASS_ONLY
7. out-of-distribution fingerprint                     → BYPASS if mean RF
   confidence < ``low_confidence``, else CLASS_ONLY
8. no MLP priorities available                         → CLASS_ONLY
9. otherwise                                           → FULL

Hysteresis: moving to a *more aggressive* mode (BYPASS → CLASS_ONLY → FULL) needs
the target for ``hysteresis_cycles`` consecutive cycles; moving to a less
aggressive mode is immediate.

Safety cap: if more than ``p0_share_limit`` of the actors would be P0, all P0
actors are demoted to P1 (:meth:`Guard.enforce_p0_share`).

Ablations: ``no_guard`` skips rules 2–8 (FULL whenever MLP priorities exist);
``no_change_detector`` disables rule 3.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import IntEnum

from critiq.config import Config
from critiq.tier3_fingerprinter.fingerprinter import FingerprintStatus
from critiq.tier4_guard.page_hinkley import MultiSignalDetector

logger = logging.getLogger(__name__)


class Mode(IntEnum):
    """Ordered by aggressiveness."""

    BYPASS = 0
    CLASS_ONLY = 1
    FULL = 2


@dataclass
class GuardInputs:
    """What the Guard looks at in one cycle."""

    cycle_idx: int
    n_seen: int
    rf_available: bool
    inference_ok: bool
    fingerprint: FingerprintStatus
    mean_confidence: float
    entropy_bits: float
    has_policy: bool
    signals: dict[str, float]
    n_actors: int
    n_present: int | None = None  # actors with any request in the last entropy_bypass_cycles cycles


@dataclass
class GuardDecision:
    mode: Mode
    reason: str
    target: Mode
    flush: bool = False
    alarm_signals: tuple[str, ...] = ()


class Guard:
    """Mode state machine with hysteresis."""

    def __init__(self, cfg: Config, enabled: bool = True, change_detector: bool = True,
                 force_mode: Mode | None = None, homogeneous_mode: str | None = None) -> None:
        g = cfg.guard
        hm = (homogeneous_mode or str(g.get("homogeneous_mode", "bypass"))).lower()
        if hm not in ("bypass", "class_only"):
            raise ValueError(f"guard.homogeneous_mode must be bypass|class_only, got {hm!r}")
        self.homogeneous_mode = Mode.BYPASS if hm == "bypass" else Mode.CLASS_ONLY
        self.cold_start = int(g.cold_start_requests)
        self.entropy_bits = float(g.entropy_bypass_bits)
        self.entropy_cycles = int(g.entropy_bypass_cycles)
        self.low_conf = float(g.low_confidence)
        self.p0_limit = float(g.p0_share_limit)
        self.hysteresis = int(g.hysteresis_cycles)
        self.hold_cycles = int(g.change_rf_only_cycles)
        ph = g.page_hinkley
        self.detector = MultiSignalDetector(list(ph.signals), float(ph.delta), float(ph.threshold)) \
            if change_detector else None
        self.enabled = enabled
        self.force_mode = force_mode
        self.mode = Mode.CLASS_ONLY
        self.low_entropy_streak = 0
        self.hold = 0
        self.pending: Mode | None = None
        self.pending_count = 0

    def _target(self, x: GuardInputs) -> tuple[Mode, str, bool, tuple[str, ...]]:
        if not x.rf_available:
            return Mode.BYPASS, "no model available", False, ()
        if self.force_mode is not None:
            return self.force_mode, "forced", False, ()
        if not self.enabled:
            ok = x.has_policy and x.fingerprint.ready
            if ok:
                return Mode.FULL, "guard disabled", False, ()
            return Mode.CLASS_ONLY, "guard disabled; no policy", False, ()
        fired: tuple[str, ...] = ()
        if self.detector is not None:
            fired = tuple(self.detector.update(x.signals))
        if x.n_actors > 0:
            self.low_entropy_streak = self.low_entropy_streak + 1 if x.entropy_bits < self.entropy_bits else 0
        if x.n_seen < self.cold_start:
            return Mode.CLASS_ONLY, "cold start", False, fired
        if fired:
            self.hold = self.hold_cycles
            return Mode.CLASS_ONLY, f"change detected ({', '.join(fired)})", True, fired
        if self.hold > 0:
            self.hold -= 1
            return Mode.CLASS_ONLY, "post-change hold", False, fired
        if self.low_entropy_streak >= self.entropy_cycles:
            if x.n_present is not None and x.n_present <= 1:
                return Mode.BYPASS, "single actor on the device", False, fired
            return self.homogeneous_mode, "homogeneous workload (low class entropy)", False, fired
        if not x.inference_ok:
            return Mode.CLASS_ONLY, "inference unavailable; local RF", False, fired
        if not x.fingerprint.ready:
            return Mode.CLASS_ONLY, f"fingerprint {x.fingerprint.state}", False, fired
        if x.fingerprint.ood:
            if x.mean_confidence < self.low_conf:
                return Mode.BYPASS, "out-of-distribution and low RF confidence", False, fired
            return Mode.CLASS_ONLY, "out-of-distribution", False, fired
        if not x.has_policy:
            return Mode.CLASS_ONLY, "no policy output", False, fired
        return Mode.FULL, "in distribution", False, fired

    def step(self, x: GuardInputs) -> GuardDecision:
        """Decide this cycle's mode."""
        target, reason, flush, fired = self._target(x)
        if target <= self.mode or self.force_mode is not None or not self.enabled:
            self.mode, self.pending, self.pending_count = target, None, 0
        else:
            if self.pending == target:
                self.pending_count += 1
            else:
                self.pending, self.pending_count = target, 1
            if self.pending_count >= self.hysteresis:
                self.mode, self.pending, self.pending_count = target, None, 0
            else:
                reason = f"{reason}; hysteresis {self.pending_count}/{self.hysteresis} (staying {self.mode.name})"
        return GuardDecision(self.mode, reason, target, flush, fired)

    def enforce_p0_share(self, priorities: dict[int, int]) -> tuple[dict[int, int], bool]:
        """Demote every P0 to P1 when P0 actors exceed the share limit."""
        if not priorities:
            return priorities, False
        share = sum(1 for p in priorities.values() if p == 0) / len(priorities)
        if share > self.p0_limit:
            return {a: (1 if p == 0 else p) for a, p in priorities.items()}, True
        return priorities, False
