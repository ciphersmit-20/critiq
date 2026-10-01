"""Tier 5 Policy: turn the Guard's mode into per-actor priorities.

* FULL    → the MLP's priority for each actor (from the inference client); an
  actor without an MLP answer falls back to the fixed class map.
* CLASS_ONLY → ``class_map[stabilized class]`` (latency-critical → P0,
  interactive → P1, throughput → P2, maintenance and system → P3).
* BYPASS  → CritiQ steps aside: every actor returns to the default priority
  (P2), i.e. the plain baseline scheduler's behaviour.

Actors absent from this cycle keep whatever priority they had.
"""

from __future__ import annotations

from critiq.config import Config
from critiq.inference.contract import CycleInference
from critiq.sim.engine import DEFAULT_PRIORITY
from critiq.tier2_classifier.classifier import ClassDecision
from critiq.tier4_guard.guard import Mode


class Policy:
    """Mode → priorities."""

    def __init__(self, cfg: Config) -> None:
        self.rf_map = {int(k): int(v) for k, v in cfg.class_map.items()}

    def rf_priority(self, stable_class: int) -> int:
        return self.rf_map.get(int(stable_class), DEFAULT_PRIORITY)

    def decide(
        self, mode: Mode, decisions: list[ClassDecision], inference: CycleInference | None,
        known_actors: list[int], mlp_override: dict[int, int] | None = None,
    ) -> dict[int, int]:
        """Priorities to apply; ``known_actors`` are reset to default in BYPASS."""
        if mode == Mode.BYPASS:
            return {int(a): DEFAULT_PRIORITY for a in known_actors}
        if mode == Mode.CLASS_ONLY or inference is None:
            return {d.actor_id: self.rf_priority(d.stable_class) for d in decisions}
        mlp = dict(mlp_override or {})
        if not mlp:
            mlp = {a.actor_id: a.priority for a in inference.actors if a.priority is not None}
        return {d.actor_id: int(mlp[d.actor_id]) if d.actor_id in mlp else self.rf_priority(d.stable_class)
                for d in decisions}
