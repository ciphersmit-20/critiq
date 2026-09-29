"""Tier 2 Classifier: RF output (from the inference client) + stabilizer.

No training here — the Random Forest is trained in Colab (notebook 01) and
served through :mod:`critiq.inference`.

* :class:`Classifier` is the runtime tier: it takes the client's per-actor
  raw classes and returns stabilized classes with a ``changed`` flag.
* :func:`classify_actor_table` is the offline equivalent over a Phase 4 actor
  feature table (batch RF + the same stabilizer in cycle order), used to build
  the class-mix statistics and priority labels (spec Sections 10.3, 10.5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import ACTOR_FEATURES, ActorInference
from critiq.tier2_classifier.stabilizer import Stabilizer


@dataclass
class ClassDecision:
    """One actor's Tier 2 result for a cycle."""

    actor_id: int
    raw_class: int
    confidence: float
    margin: float
    stable_class: int
    changed: bool


class Classifier:
    """Runtime Tier 2."""

    def __init__(self, cfg: Config) -> None:
        self.stabilizer = Stabilizer(
            int(cfg.stabilizer.consecutive_wins), float(cfg.stabilizer.instant_switch_confidence)
        )

    def update(self, cycle_idx: int, inferences: list[ActorInference]) -> list[ClassDecision]:
        if not inferences:
            return []
        ids = [a.actor_id for a in inferences]
        stab, changed = self.stabilizer.update(
            cycle_idx, ids, [a.cls for a in inferences], [a.confidence for a in inferences]
        )
        return [
            ClassDecision(a.actor_id, a.cls, a.confidence, a.margin, int(s), bool(c))
            for a, s, c in zip(inferences, stab, changed, strict=True)
        ]


def classify_actor_table(cfg: Config, proba_fn, df: pd.DataFrame) -> pd.DataFrame:  # noqa: ANN001
    """Add ``rf_class``, ``rf_confidence``, ``rf_margin`` and ``stab_class`` to an actor table.

    Args:
        proba_fn: callable mapping an (n, 12) feature matrix to (n, 5) probabilities
            (e.g. :meth:`HubLocalClient.classify_matrix`).
        df: one trace's actor features (``cycle_idx``, ``actor_id``, 12 features).
    """
    out = df.sort_values(["cycle_idx", "actor_id"], kind="stable").reset_index(drop=True)
    proba = np.asarray(proba_fn(out[list(ACTOR_FEATURES)].to_numpy(np.float64)))
    order = np.argsort(-proba, axis=1, kind="stable")
    rows = np.arange(len(out))
    top = proba[rows, order[:, 0]] if len(out) else np.empty(0)
    second = proba[rows, order[:, 1]] if len(out) else np.empty(0)
    out["rf_class"] = order[:, 0].astype(np.int8) if len(out) else np.empty(0, np.int8)
    out["rf_confidence"] = top
    out["rf_margin"] = top - second
    st = Stabilizer(int(cfg.stabilizer.consecutive_wins), float(cfg.stabilizer.instant_switch_confidence))
    stab = np.empty(len(out), dtype=np.int8)
    cyc = out["cycle_idx"].to_numpy()
    bounds = np.flatnonzero(np.diff(cyc)) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(out)], strict=True):
        if hi <= lo:
            continue
        s, _ = st.update(int(cyc[lo]), out["actor_id"].to_numpy()[lo:hi], out["rf_class"].to_numpy()[lo:hi],
                         out["rf_confidence"].to_numpy()[lo:hi])
        stab[lo:hi] = s
    out["stab_class"] = stab
    return out
