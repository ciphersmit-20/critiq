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
    PRIORITIES,
    SPEC_VERSION,
    SYSTEM_STATS,
    SYSTEM_WINDOWS,
    policy_input,
)

__all__ = [
    "ACTOR_FEATURES", "CLASSES", "FINGERPRINT_DIM", "N_CLASSES", "N_PRIORITIES", "POLICY_FEATURES", "PRIORITIES",
    "SPEC_VERSION", "SYSTEM_STATS", "SYSTEM_WINDOWS", "ActorFeatures", "ActorInference", "CycleInference",
    "FingerprintResult", "InferenceClient", "InferenceUnavailable", "ModelSpec", "actors_payload", "cycle_from_dict",
    "feature_spec", "policy_input", "spec_from_dict",
]


class InferenceUnavailable(RuntimeError):
    """The model backend could not answer (network failure, missing weights...)."""


@dataclass
class ActorFeatures:
    """One actor's Tier-1 output for the current cycle."""

    actor_id: int
    features: np.ndarray  # shape (12,), order = ACTOR_FEATURES
    tokens: np.ndarray | None = None  # shape (SEQ_LEN, 4): the Trace Transformer's input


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

    def policy(self, fingerprint: list[float], decisions: list[tuple[int, int, float]]) -> dict[int, int]: ...

    def spec(self) -> ModelSpec: ...


def cycle_from_dict(d: dict[str, Any], latency_ms: float = 0.0, source: str = "") -> CycleInference:
    """Build a :class:`CycleInference` from the API / ModelBundle JSON shape."""
    fp = d.get("fingerprint")
    fpr = None
    if fp:
        fpr = FingerprintResult(
            fingerprint=[float(v) for v in fp["fingerprint"]], recon_error=float(fp["recon_error"]),
            mahalanobis=float(fp["mahalanobis"]), nearest_cluster=int(fp["nearest_cluster"]),
            pred_p99_log=float(fp["pred_p99_log"]), ood_flags={k: bool(v) for k, v in fp["ood_flags"].items()},
        )
    actors = [
        ActorInference(
            actor_id=int(a["actor_id"]), cls=int(a["class"]), confidence=float(a["confidence"]),
            margin=float(a["margin"]), probabilities=[float(v) for v in a["probabilities"]],
            priority=None if a.get("priority") is None else int(a["priority"]),
            priority_probabilities=None if a.get("priority_probabilities") is None
            else [float(v) for v in a["priority_probabilities"]],
        )
        for a in d.get("actors", [])
    ]
    return CycleInference(int(d["cycle_idx"]), actors, fpr, str(d.get("model_revision", "")), latency_ms, source)


def spec_from_dict(d: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        spec_version=str(d["spec_version"]), model_revision=str(d["model_revision"]),
        actor_features=list(d["actor_features"]), system_stats=list(d["system_stats"]),
        policy_features=list(d["policy_features"]), classes=list(d["classes"]),
        ood_thresholds={k: float(v) for k, v in d.get("ood_thresholds", {}).items()},
        components={k: bool(v) for k, v in d.get("components", {}).items()},
        extra={k: v for k, v in d.items() if k not in ModelSpec.__dataclass_fields__},
    )


def actors_payload(actors: list[ActorFeatures]) -> list[dict[str, Any]]:
    """JSON shape of the actor list sent to the API / ModelBundle."""
    return [{"actor_id": int(a.actor_id), "features": [float(v) for v in a.features],
             "tokens": None if a.tokens is None else np.asarray(a.tokens).astype(int).tolist()} for a in actors]
