"""Tier 2 stabilizer: damp class flapping (spec Section 12).

An actor's stabilized class changes only when

* the Random Forest predicts a different class with confidence above
  ``instant_switch_confidence`` (switch immediately), or
* the same different class wins ``consecutive_wins`` cycles in a row
  (cycles in which the actor is absent break the streak).

The first classification of an actor is adopted immediately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class _ActorState:
    current: int
    candidate: int = -1
    streak: int = 0
    last_cycle: int = -2


@dataclass
class Stabilizer:
    """Per-actor class hysteresis."""

    consecutive_wins: int = 2
    instant_switch_confidence: float = 0.8
    state: dict[int, _ActorState] = field(default_factory=dict)

    def update(
        self, cycle_idx: int, actor_ids: np.ndarray | list[int], raw_cls: np.ndarray | list[int],
        confidence: np.ndarray | list[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Feed one cycle's raw predictions; returns (stabilized classes, changed flags)."""
        n = len(actor_ids)
        out = np.empty(n, dtype=np.int8)
        changed = np.zeros(n, dtype=bool)
        for i in range(n):
            a, c, conf = int(actor_ids[i]), int(raw_cls[i]), float(confidence[i])
            st = self.state.get(a)
            if st is None:
                self.state[a] = _ActorState(current=c, last_cycle=cycle_idx)
                out[i], changed[i] = c, True
                continue
            if c == st.current:
                st.candidate, st.streak = -1, 0
            elif conf > self.instant_switch_confidence:
                st.current, st.candidate, st.streak = c, -1, 0
                changed[i] = True
            else:
                if c == st.candidate and st.last_cycle == cycle_idx - 1:
                    st.streak += 1
                else:
                    st.candidate, st.streak = c, 1
                if st.streak >= self.consecutive_wins:
                    st.current, st.candidate, st.streak = c, -1, 0
                    changed[i] = True
            st.last_cycle = cycle_idx
            out[i] = st.current
        return out, changed

    def current(self, actor_id: int) -> int:
        """Stabilized class of an actor, or -1 if never classified."""
        st = self.state.get(int(actor_id))
        return st.current if st else -1

    def classes(self) -> dict[int, int]:
        return {a: s.current for a, s in self.state.items()}
