"""``remote`` inference: calls the Hugging Face Space REST API.

``POST {space_url}/v1/infer_cycle`` with timeout, retries and exponential
backoff. Any failure after the last retry raises
:class:`~critiq.inference.contract.InferenceUnavailable`, which the Guard
turns into CLASS-ONLY (if the RF is available locally) or BYPASS.
If a token is available (``HF_TOKEN`` or ``hf auth login``) it is sent as a bearer
token (needed for private Spaces).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
import requests

from critiq.config import Config
from critiq.inference.contract import (
    ActorFeatures,
    ActorInference,
    CycleInference,
    InferenceUnavailable,
    ModelSpec,
    actors_payload,
    cycle_from_dict,
    spec_from_dict,
)

logger = logging.getLogger(__name__)


class RemoteClient:
    """Implements :class:`~critiq.inference.contract.InferenceClient` over HTTP."""

    def __init__(self, base_url: str, timeout_s: float = 10.0, max_retries: int = 3,
                 backoff_s: float = 0.5, session: requests.Session | None = None) -> None:
        if "<" in base_url:
            raise InferenceUnavailable("huggingface.space_url is still a placeholder")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max(1, max_retries)
        self.backoff_s = backoff_s
        self.session = session or requests.Session()
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            from huggingface_hub import get_token

            token = (get_token() or "").strip()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.latencies_ms: list[float] = []

    @classmethod
    def from_config(cls, cfg: Config) -> RemoteClient:
        hf = cfg.huggingface
        return cls(str(hf.space_url), float(hf.request_timeout_s), int(hf.max_retries))

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = self.session.request(method, self.base_url + path, json=payload, timeout=self.timeout_s)
                if r.status_code == 200:
                    return r.json()
                if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    raise InferenceUnavailable(f"{path}: HTTP {r.status_code}: {r.text[:200]}")
                last = RuntimeError(f"HTTP {r.status_code}")
            except requests.RequestException as e:
                last = e
            if attempt + 1 < self.max_retries:
                time.sleep(self.backoff_s * (2**attempt))
        raise InferenceUnavailable(f"{path} failed after {self.max_retries} attempts: {last}")

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")

    def spec(self) -> ModelSpec:
        return spec_from_dict(self._call("GET", "/v1/spec"))

    def classify(self, actors: list[ActorFeatures]) -> list[ActorInference]:
        d = self._call("POST", "/v1/classify", {"actors": actors_payload(actors)})
        for a in d["actors"]:
            a.setdefault("priority", None)
        return cycle_from_dict({"cycle_idx": 0, **d}).actors

    def infer_cycle(
        self, cycle_idx: int, system_stats: np.ndarray | None, actors: list[ActorFeatures]
    ) -> CycleInference:
        payload = {
            "cycle_idx": int(cycle_idx),
            "system_stats": None if system_stats is None else [float(v) for v in system_stats],
            "actors": actors_payload(actors),
        }
        t = time.perf_counter()
        d = self._call("POST", "/v1/infer_cycle", payload)
        ms = (time.perf_counter() - t) * 1000
        self.latencies_ms.append(ms)
        return cycle_from_dict(d, ms, source="remote")

    def policy(self, fingerprint: list[float], decisions: list[tuple[int, int, float]]) -> dict[int, int]:
        """``POST /v1/policy`` for ``(actor_id, class, confidence)`` triples."""
        d = self._call("POST", "/v1/policy", {
            "fingerprint": [float(v) for v in fingerprint],
            "actors": [{"actor_id": int(a), "class": int(c), "confidence": float(p)} for a, c, p in decisions],
        })
        return {int(o["actor_id"]): int(o["priority"]) for o in d["actors"]}
