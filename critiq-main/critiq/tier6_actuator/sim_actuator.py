"""Tier 6 Actuator for the simulator: apply only priorities that changed."""

from __future__ import annotations

from critiq.sim.engine import Engine


class SimActuator:
    """Pushes priority changes into the simulation engine's scheduler."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.total_changes = 0

    def apply(self, priorities: dict[int, int]) -> int:
        """Apply ``{actor_id: priority}``; returns the number of actors whose priority changed."""
        n = 0
        for a, p in priorities.items():
            if int(self.engine.actor_prio[a]) != int(p):
                self.engine.set_priority(int(a), int(p))
                n += 1
        self.total_changes += n
        return n
