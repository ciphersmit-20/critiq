"""Inference contract shared by the remote (HF Space) and hub_local clients.

Model code (architectures, feature spec, save/load helpers) is *vendored* from
``critiq-colab/critiq_models`` into ``critiq/inference/_vendor/critiq_models``
so training, serving and local inference use identical code; a test compares
file hashes. This module re-exports it and defines the data exchanged per cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from critiq.inference._vendor.critiq_models import feature_spec
from critiq.inference._vendor.critiq_models.feature_spec import (
    ACTOR_FEATURES,
    CLASSES,
    FINGERPRINT_DIM,
    N_CLASSES,
    N_PRIORITIES,
    POLICY_FEATURES,
    SPEC_VERSION,
    SYSTEM_STATS,
    SYSTEM_WINDOWS,
    policy_input,
)

__all__ = [
    "ACTOR_FEATURES", "CLASSES", "FINGERPRINT_DIM", "N_CLASSES", "N_PRIORITIES", "POLICY_FEATURES",
    "SPEC_VERSION", "SYSTEM_STATS", "SYSTEM_WINDOWS", "ActorFeatures", "ActorInference", "CycleInference",
    "FingerprintResult", "InferenceClient", "InferenceUnavailable", "ModelSpec", "feature_spec", "policy_input",
]


class InferenceUnavailable(RuntimeError):
    """The model backend could not answer (network failure, missing weights...)."""


@dataclass
class ActorFeatures:
    """One actor's 12 Tier-1 features for the current cycle."""

    actor_id: int
    features: np.ndarray  # shape (12,), order = ACTOR_FEATURES


@dataclass
class ActorInference:
    """Per-actor model outputs for one cycle."""

    actor_id: int
    cls: int
    confidence: float
    margin: float
    probabilities: list[float]
    priority: int | None = None
    priority_probabilities: list[float] | None = None


@dataclass
class FingerprintResult:
    """beta-VAE outputs for one cycle's system statistics."""

    fingerprint: list[float]
    recon_error: float
    mahalanobis: float
    nearest_cluster: int
    pred_p99_log: float
    ood_flags: dict[str, bool] = field(default_factory=dict)


@dataclass
class CycleInference:
    """Everything the models say about one 500 ms cycle."""

    cycle_idx: int
    actors: list[ActorInference]
    fingerprint: FingerprintResult | None
    model_revision: str
    latency_ms: float = 0.0
    source: str = ""


@dataclass
class ModelSpec:
    """What ``/v1/spec`` reports: feature orders, classes, thresholds, versions."""

    spec_version: str
    model_revision: str
    actor_features: list[str]
    system_stats: list[str]
    policy_features: list[str]
    classes: list[str]
    ood_thresholds: dict[str, float]
    components: dict[str, bool]
    extra: dict[str, Any] = field(default_factory=dict)


class InferenceClient(Protocol):
    """Implemented by :class:`~critiq.inference.remote.RemoteClient` and
    :class:`~critiq.inference.hub_local.HubLocalClient`."""

    def infer_cycle(
        self, cycle_idx: int, system_stats: np.ndarray | None, actors: list[ActorFeatures]
    ) -> CycleInference: ...

    def classify(self, actors: list[ActorFeatures]) -> list[ActorInference]: ...

    def spec(self) -> ModelSpec: ...


def classify_outputs(proba: np.ndarray, actor_ids: list[int]) -> list[ActorInference]:
    """Turn an (n, 5) probability matrix into per-actor class/confidence/margin."""
    out: list[ActorInference] = []
    for aid, p in zip(actor_ids, np.asarray(proba, dtype=np.float64), strict=True):
        order = np.argsort(-p, kind="stable")
        top, second = float(p[order[0]]), float(p[order[1]]) if len(p) > 1 else 0.0
        out.append(ActorInference(int(aid), int(order[0]), top, top - second, [float(v) for v in p]))
    return out
