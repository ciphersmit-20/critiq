"""Tier 6 Actuator for a live Linux host — **Track B, not implemented in this build**.

Planned mapping (documented so Track B can start from it):

========  ===========================  ==========================
Priority  ``ioprio_set`` class/level    cgroup v2 ``io.weight``
========  ===========================  ==========================
P0        IOPRIO_CLASS_BE, level 0      high weight (e.g. 800)
P1        IOPRIO_CLASS_BE, level 2      400
P2        IOPRIO_CLASS_BE, level 4      100 (default)
P3        IOPRIO_CLASS_IDLE             1
========  ===========================  ==========================

Actors are threads (TIDs); ``ioprio_set(IOPRIO_WHO_PROCESS, tid, ...)`` is
called only for actors whose priority changed. BFQ must be the active
scheduler for ``io.weight`` and the idle class to take effect.
"""

from __future__ import annotations

TRACK_B = "Track B: live mode"


class LiveActuator:
    """Placeholder for the live daemon's actuator (Track B)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(TRACK_B)

    def apply(self, priorities: dict[int, int]) -> int:
        raise NotImplementedError(TRACK_B)
