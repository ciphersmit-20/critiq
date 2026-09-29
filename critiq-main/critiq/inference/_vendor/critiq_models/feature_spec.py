"""Single source of truth for feature names and order (spec Sections 7 and 8).

* 12 per-actor features (Tier 1 → Random Forest input)
* 60 system statistics = 20 per window × windows {16, 64, 256} requests
  (Tier 1 → beta-VAE input)
* 38 policy features = 32-dim fingerprint + 5-way RF class one-hot + RF confidence
  (Tier 3 + Tier 2 → policy MLP input)

``critiq-main`` vendors an identical copy of this file; a test compares hashes.
"""

from __future__ import annotations

from typing import Any

SPEC_VERSION = "2.0.0"

CLASSES: tuple[str, ...] = ("latency_critical", "interactive", "throughput", "maintenance", "system")
N_CLASSES = len(CLASSES)
PRIORITIES: tuple[str, ...] = ("P0", "P1", "P2", "P3")
N_PRIORITIES = len(PRIORITIES)

ACTOR_FEATURES: tuple[str, ...] = (
    "read_ratio",
    "mean_size_log2",
    "size_cv",
    "seq_score",
    "gap_mean_us",
    "gap_cv",
    "iops",
    "mbps",
    "small_write_share",
    "offset_spread",
    "queue_depth",
    "time_of_day",
)

SYSTEM_WINDOWS: tuple[int, ...] = (16, 64, 256)
SIZE_HIST_BINS_LOG2: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 20)

PER_WINDOW_STATS: tuple[str, ...] = (
    *(f"size_hist_{i}" for i in range(len(SIZE_HIST_BINS_LOG2))),
    "read_share",
    "seq_score_mean",
    "log1p_gap_mean_us",
    "gap_cv",
    "iops",
    "log1p_mbps",
    "queue_depth_mean",
    *(f"class_mix_{c}" for c in range(N_CLASSES)),
)

SYSTEM_STATS: tuple[str, ...] = tuple(f"w{w}_{s}" for w in SYSTEM_WINDOWS for s in PER_WINDOW_STATS)

FINGERPRINT_DIM = 32

POLICY_FEATURES: tuple[str, ...] = (
    *(f"fp_{i}" for i in range(FINGERPRINT_DIM)),
    *(f"class_onehot_{c}" for c in range(N_CLASSES)),
    "rf_confidence",
)

assert len(ACTOR_FEATURES) == 12
assert len(PER_WINDOW_STATS) == 20
assert len(SYSTEM_STATS) == 60
assert len(POLICY_FEATURES) == 38


def as_dict() -> dict[str, Any]:
    """JSON-serialisable description (written as ``feature_spec.json``)."""
    return {
        "spec_version": SPEC_VERSION,
        "classes": list(CLASSES),
        "priorities": list(PRIORITIES),
        "actor_features": list(ACTOR_FEATURES),
        "system_windows": list(SYSTEM_WINDOWS),
        "size_hist_bins_log2": list(SIZE_HIST_BINS_LOG2),
        "system_stats": list(SYSTEM_STATS),
        "fingerprint_dim": FINGERPRINT_DIM,
        "policy_features": list(POLICY_FEATURES),
    }


def policy_input(fingerprint: Any, rf_class: int, rf_confidence: float) -> list[float]:
    """Build one 38-long policy feature vector (same code in training and serving)."""
    fp = [float(v) for v in fingerprint]
    if len(fp) != FINGERPRINT_DIM:
        raise ValueError(f"fingerprint must have {FINGERPRINT_DIM} values, got {len(fp)}")
    onehot = [1.0 if c == int(rf_class) else 0.0 for c in range(N_CLASSES)]
    return fp + onehot + [float(rf_confidence)]
