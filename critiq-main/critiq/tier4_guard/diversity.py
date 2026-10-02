"""Class diversity of the active actors (Tier 4 input).

Entropy (bits) of the stabilized-class distribution over this cycle's
eligible actors, each actor counting once. A homogeneous workload (all active
actors in one class) has entropy 0 bits: prioritising cannot help, so the Guard
bypasses.

Actors are deliberately not weighted by IOPS: on a shared device one busy actor
often does most of the I/O while a small latency-critical one competes with it,
which is exactly when priorities matter. (The first real runs weighted by IOPS
and bypassed in 42% of the busiest cycles for that reason.)
"""

from __future__ import annotations

import numpy as np


def class_entropy_bits(classes: np.ndarray | list[int], weights: np.ndarray | list[float] | None = None,
                       n_classes: int = 5) -> float:
    """Shannon entropy in bits of the (weighted) class histogram; 0 for no actors."""
    c = np.asarray(classes, dtype=np.int64)
    if c.size == 0:
        return 0.0
    w = np.ones(c.size) if weights is None else np.asarray(weights, dtype=np.float64)
    m = c >= 0
    hist = np.bincount(c[m], weights=w[m], minlength=n_classes)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())
