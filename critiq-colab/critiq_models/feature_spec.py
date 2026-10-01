"""Single source of truth for feature names and order (spec Sections 7 and 8).

* request tokens (Tier 1 → Trace Transformer input): each request of an actor is
  four small integers — operation, size bucket, offset-jump bucket, gap bucket —
  and the classifier reads the actor's last ``SEQ_LEN`` requests of the window
* 12 per-actor features (Tier 1 → behaviour-rule labels, Guard signals, and the
  Random Forest kept as a baseline classifier)
* 60 system statistics = 20 per window × windows {16, 64, 256} requests
  (Tier 1 → beta-VAE input)
* 38 policy features = 32-dim fingerprint + 5-way class one-hot + classifier
  confidence (Tier 3 + Tier 2 → policy MLP input)

``critiq-main`` vendors an identical copy of this file; a test compares hashes.
"""

from __future__ import annotations

from typing import Any

SPEC_VERSION = "3.0.0"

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

# ---- request tokens (Trace Transformer input) ------------------------------
SEQ_LEN = 32                                  # requests per sequence (left-padded)
TOKEN_FIELDS: tuple[str, ...] = ("op", "size", "jump", "gap")
SIZE_LOG2_MIN, SIZE_LOG2_MAX = 9, 20          # size id = clip(floor(log2(bytes)), 9, 20) - 9
JUMP_EDGES_LOG2: tuple[int, ...] = (16, 20, 24, 28, 32)
# jump id: 0 = the actor's first request, 1 = sequential (starts where the previous one ended),
# 2..7 = forward jump of at most 2^16, 2^20, 2^24, 2^28, 2^32, more bytes; 8..13 = the same, backward
GAP_EDGES_US: tuple[int, ...] = (100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000)
# gap id: 0 = the actor's first request, 1..7 = time since its previous request (<100 µs ... >=10 s)
TOKEN_VOCAB: tuple[int, ...] = (
    2, SIZE_LOG2_MAX - SIZE_LOG2_MIN + 1, 2 + 2 * (len(JUMP_EDGES_LOG2) + 1), 1 + len(GAP_EDGES_US) + 1,
)
# Padding uses id == vocabulary size in every field (so each embedding table has one extra row).
TOKEN_PAD: tuple[int, ...] = TOKEN_VOCAB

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
    "clf_confidence",
)

assert TOKEN_VOCAB == (2, 12, 14, 8)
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
        "tokens": token_spec(),
    }


def token_spec() -> dict[str, Any]:
    """The request-token definition (stored with the sequence classifier and the dataset)."""
    return {
        "seq_len": SEQ_LEN, "fields": list(TOKEN_FIELDS), "vocab": list(TOKEN_VOCAB),
        "size_log2_min": SIZE_LOG2_MIN, "size_log2_max": SIZE_LOG2_MAX,
        "jump_edges_log2": list(JUMP_EDGES_LOG2), "gap_edges_us": list(GAP_EDGES_US),
    }


def policy_input(fingerprint: Any, clf_class: int, clf_confidence: float) -> list[float]:
    """Build one 38-long policy feature vector (same code in training and serving)."""
    fp = [float(v) for v in fingerprint]
    if len(fp) != FINGERPRINT_DIM:
        raise ValueError(f"fingerprint must have {FINGERPRINT_DIM} values, got {len(fp)}")
    onehot = [1.0 if c == int(clf_class) else 0.0 for c in range(N_CLASSES)]
    return fp + onehot + [float(clf_confidence)]
