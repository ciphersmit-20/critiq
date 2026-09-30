"""Choosing an inference client, with an RF-only fallback for remote failures.

``make_client(cfg)`` returns the client named by ``huggingface.inference_mode``.
In ``remote`` mode it is wrapped in :class:`ResilientClient`: when the Space
cannot answer, the locally pulled RF (if any) classifies the actors and the
result is marked ``source="fallback_rf"`` with no fingerprint/policy, so the
Guard switches to RF-ONLY (or BYPASS if no RF is available at all).
"""

from __future__ import annotations

import logging

import numpy as np

from critiq.config import Config
from critiq.inference.contract import (
    ActorFeatures,
    ActorInference,
    CycleInference,
    InferenceClient,
    InferenceUnavailable,
    ModelSpec,
)
from critiq.inference.hub_local import HubLocalClient
from critiq.inference.remote import RemoteClient

logger = logging.getLogger(__name__)


class ResilientClient:
    """Primary client plus an optional local RF used when the primary fails."""

    def __init__(self, primary: InferenceClient, rf_fallback: HubLocalClient | None) -> None:
        self.primary = primary
        self.rf_fallback = rf_fallback
        self.failures = 0

    def infer_cycle(
        self, cycle_idx: int, system_stats: np.ndarray | None, actors: list[ActorFeatures]
    ) -> CycleInference:
        try:
            return self.primary.infer_cycle(cycle_idx, system_stats, actors)
        except InferenceUnavailable as e:
            self.failures += 1
            logger.warning("cycle %d: inference unavailable (%s)", cycle_idx, e)
            if self.rf_fallback is None or not self.rf_fallback.components.get("rf"):
                raise
            acts = self.rf_fallback.classify(actors) if actors else []
            return CycleInference(cycle_idx, acts, None, self.rf_fallback.revision, 0.0, source="fallback_rf")

    def classify(self, actors: list[ActorFeatures]) -> list[ActorInference]:
        try:
            return self.primary.classify(actors)
        except InferenceUnavailable:
            if self.rf_fallback is None:
                raise
            return self.rf_fallback.classify(actors)

    def policy(self, fingerprint: list[float], decisions: list[tuple[int, int, float]]) -> dict[int, int]:
        return self.primary.policy(fingerprint, decisions)

    def spec(self) -> ModelSpec:
        try:
            return self.primary.spec()
        except InferenceUnavailable:
            if self.rf_fallback is None:
                raise
            return self.rf_fallback.spec()


def make_client(cfg: Config, mode: str | None = None, vae_variant: str = "vae") -> InferenceClient:
    """Client for ``mode`` (default ``huggingface.inference_mode``)."""
    m = mode or str(cfg.huggingface.inference_mode)
    if m == "hub_local":
        return HubLocalClient(cfg, vae_variant=vae_variant)
    if m == "remote":
        try:
            local: HubLocalClient | None = HubLocalClient(cfg)
        except InferenceUnavailable:
            local = None
        return ResilientClient(RemoteClient.from_config(cfg), local)
    raise ValueError(f"unknown inference mode {m!r}")
