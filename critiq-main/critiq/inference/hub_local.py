"""``hub_local`` inference: the Hugging Face model-repo weights, run in-process.

Weights come from ``critiq hub pull-models`` (``data/models/current.json``).
Execution uses the vendored :class:`ModelBundle` — the very code the HF Space
runs — so decisions match the remote API.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from critiq.config import Config
from critiq.hub.pull_models import current_models
from critiq.inference._vendor.critiq_models.runtime import MissingComponent, ModelBundle
from critiq.inference.contract import (
    ActorFeatures,
    ActorInference,
    CycleInference,
    FingerprintResult,
    InferenceUnavailable,
    ModelSpec,
    actors_payload,
    cycle_from_dict,
    spec_from_dict,
)


class HubLocalClient:
    """Implements :class:`~critiq.inference.contract.InferenceClient` with local weights."""

    def __init__(self, cfg: Config | None = None, model_dir: str | Path | None = None,
                 revision: str | None = None, vae_variant: str = "vae", classifier: str = "auto") -> None:
        if model_dir is None:
            if cfg is None:
                raise ValueError("give cfg or model_dir")
            info = current_models(cfg)
            if info is None:
                raise InferenceUnavailable("no models pulled; run `critiq hub pull-models` first")
            model_dir, revision = info["path"], info["commit"]
        self.bundle = ModelBundle(Path(model_dir), revision or "unknown", vae_subdir=vae_variant,
                                  classifier=classifier)

    @property
    def revision(self) -> str:
        return self.bundle.revision

    @property
    def components(self) -> dict[str, bool]:
        return self.bundle.components

    @property
    def needs_tokens(self) -> bool:
        """The classifier in use reads request tokens (Trace Transformer) rather than the 12 features."""
        return self.bundle.needs_tokens

    def classify_matrix(self, features: np.ndarray, tokens: np.ndarray | None = None) -> np.ndarray:
        """Batch class probabilities for (n, 12) features / (n, SEQ_LEN, 4) tokens (offline labelling)."""
        try:
            return self.bundle.classify_proba(features, tokens)
        except MissingComponent as e:
            raise InferenceUnavailable(f"missing component {e}") from e

    def classify(self, actors: list[ActorFeatures]) -> list[ActorInference]:
        d = {"cycle_idx": 0, "actors": self.bundle.classify(actors_payload(actors)) if actors else []}
        for a in d["actors"]:
            a["priority"] = None
        return cycle_from_dict(d).actors

    def fingerprint(self, system_stats: np.ndarray) -> FingerprintResult:
        try:
            d = {"cycle_idx": 0, "actors": [], "fingerprint": self.bundle.fingerprint(system_stats)}
        except MissingComponent as e:
            raise InferenceUnavailable(f"missing component {e}") from e
        fp = cycle_from_dict(d).fingerprint
        assert fp is not None
        return fp

    def infer_cycle(
        self, cycle_idx: int, system_stats: np.ndarray | None, actors: list[ActorFeatures]
    ) -> CycleInference:
        if not self.bundle.has_classifier:
            raise InferenceUnavailable("classifier not available locally")
        t = time.perf_counter()
        d = self.bundle.infer_cycle(cycle_idx, None if system_stats is None else list(system_stats),
                                    actors_payload(actors))
        return cycle_from_dict(d, (time.perf_counter() - t) * 1000, source="hub_local")

    def spec(self) -> ModelSpec:
        return spec_from_dict(self.bundle.spec())

    def policy(self, fingerprint: list[float], decisions: list[tuple[int, int, float]]) -> dict[int, int]:
        """MLP priority for ``(actor_id, class, confidence)`` triples under ``fingerprint``."""
        try:
            out = self.bundle.policy(list(fingerprint), [{"actor_id": a, "class": c, "confidence": p}
                                                         for a, c, p in decisions])
        except MissingComponent as e:
            raise InferenceUnavailable(f"missing component {e}") from e
        return {int(o["actor_id"]): int(o["priority"]) for o in out}
