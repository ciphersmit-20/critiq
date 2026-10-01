"""Model execution shared by the HF Space API and ``hub_local`` inference.

:class:`ModelBundle` loads whatever components exist in a model-repo snapshot
(``seq/``, ``rf/``, ``vae/`` or ``vae_plain/``, ``mlp/``) and answers the same questions
the API does, returning plain JSON-serialisable dicts. Because the Space and
the local client both call this code with the same weights, their decisions
are identical (checked by the ``api_consistency`` experiment).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .feature_spec import (
    ACTOR_FEATURES,
    CLASSES,
    FINGERPRINT_DIM,
    N_CLASSES,
    POLICY_FEATURES,
    SEQ_LEN,
    SPEC_VERSION,
    SYSTEM_STATS,
    TOKEN_FIELDS,
    policy_input,
    token_spec,
)
from .io import load_json, load_kmeans, load_rf, load_scaler, load_torch, mahalanobis_to_clusters


class MissingComponent(RuntimeError):
    """A requested model component is not present in the snapshot."""


class ModelBundle:
    """Loaded classifier(s), beta-VAE and policy MLP plus their scalers, clusters and thresholds.

    The Tier-2 classifier is the Trace Transformer (``seq/``) when present,
    otherwise the Random Forest (``rf/``). ``classifier="rf"`` forces the Random
    Forest (the baseline-classifier ablation); ``"seq"`` insists on the Transformer.
    """

    BATCH = 4096

    def __init__(self, root: str | Path, revision: str = "unknown", vae_subdir: str = "vae",
                 classifier: str = "auto") -> None:
        self.root = Path(root)
        self.revision = revision
        self.vae_subdir = vae_subdir
        self.rf = self.seq = self.vae = self.mlp = None
        self.rf_col: np.ndarray | None = None
        if (self.root / "seq" / "model.safetensors").is_file():
            import torch

            self.torch = torch
            self.seq, self.seq_config = load_torch("seq", self.root / "seq")
            if self.seq_config.get("tokens", token_spec()) != token_spec():
                raise ValueError("seq/config.json token definition does not match feature_spec")
        if (self.root / "rf" / "model.skops").is_file():
            self.rf, self.rf_config = load_rf(self.root / "rf")
            feats = self.rf_config.get("feature_order", list(ACTOR_FEATURES))
            if list(feats) != list(ACTOR_FEATURES):
                raise ValueError("rf/config.json feature_order does not match ACTOR_FEATURES")
            self.rf_col = np.asarray([int(c) for c in self.rf.classes_], dtype=np.int64)
        vdir = self.root / vae_subdir
        if (vdir / "model.safetensors").is_file():
            import torch

            self.torch = torch
            self.vae, self.vae_config = load_torch("vae", vdir)
            self.mean, self.std = load_scaler(vdir / "scaler.json")
            self.centers, self.cov = load_kmeans(vdir / "kmeans.json")
            self.thresholds = {k: float(v) for k, v in load_json(vdir / "ood_thresholds.json").items()}
        if (self.root / "mlp" / "model.safetensors").is_file():
            import torch

            self.torch = torch
            self.mlp, self.mlp_config = load_torch("mlp", self.root / "mlp")
        if classifier not in ("auto", "seq", "rf"):
            raise ValueError(f"classifier must be auto|seq|rf, got {classifier!r}")
        self.classifier = classifier if classifier != "auto" else ("seq" if self.seq is not None else "rf")

    # ------------------------------------------------------------- info
    @property
    def components(self) -> dict[str, bool]:
        return {"seq": self.seq is not None, "rf": self.rf is not None, "vae": self.vae is not None,
                "mlp": self.mlp is not None}

    @property
    def has_classifier(self) -> bool:
        """The selected Tier-2 classifier is loaded."""
        return (self.seq if self.classifier == "seq" else self.rf) is not None

    @property
    def needs_tokens(self) -> bool:
        """The selected classifier reads request tokens (not the 12 features)."""
        return self.classifier == "seq"

    def spec(self) -> dict[str, Any]:
        return {
            "spec_version": SPEC_VERSION,
            "model_revision": self.revision,
            "actor_features": list(ACTOR_FEATURES),
            "system_stats": list(SYSTEM_STATS),
            "policy_features": list(POLICY_FEATURES),
            "classes": list(CLASSES),
            "ood_thresholds": dict(getattr(self, "thresholds", {})),
            "components": self.components,
            "vae_variant": self.vae_subdir,
            "classifier": self.classifier,
            "tokens": token_spec(),
        }

    # ------------------------------------------------------ classifier
    def classify_proba(self, features: np.ndarray, tokens: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities ``(n, 5)`` from the selected classifier.

        The Trace Transformer reads ``tokens`` ``(n, SEQ_LEN, 4)``; the Random
        Forest reads ``features`` ``(n, 12)`` (classes it never saw get 0).
        """
        if self.classifier == "seq":
            if self.seq is None:
                raise MissingComponent("seq")
            if tokens is None:
                raise ValueError("the sequence classifier needs request tokens for every actor")
            t = np.asarray(tokens).reshape(-1, SEQ_LEN, len(TOKEN_FIELDS))
            out = np.zeros((len(t), N_CLASSES))
            for lo in range(0, len(t), self.BATCH):
                batch = self.torch.as_tensor(t[lo:lo + self.BATCH].astype(np.int64))
                out[lo:lo + self.BATCH] = self.seq.predict_proba(batch).numpy()
            return out
        if self.rf is None:
            raise MissingComponent("rf")
        x = np.asarray(features, dtype=np.float64).reshape(-1, len(ACTOR_FEATURES))
        out = np.zeros((len(x), N_CLASSES))
        if len(x):
            out[:, self.rf_col] = self.rf.predict_proba(x)
        return out

    @staticmethod
    def class_outputs(actor_ids: list[int], proba: np.ndarray) -> list[dict[str, Any]]:
        res = []
        for aid, p in zip(actor_ids, proba, strict=True):
            order = np.argsort(-p, kind="stable")
            top, second = float(p[order[0]]), float(p[order[1]])
            res.append({"actor_id": int(aid), "class": int(order[0]), "confidence": top,
                        "margin": top - second, "probabilities": [float(v) for v in p]})
        return res

    def classify(self, actors: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ids = [int(a["actor_id"]) for a in actors]
        feats = np.asarray([a["features"] for a in actors], dtype=np.float64).reshape(-1, len(ACTOR_FEATURES))
        tokens = None
        if self.needs_tokens:
            if any(a.get("tokens") is None for a in actors):
                raise ValueError("the sequence classifier needs `tokens` for every actor")
            tokens = np.asarray([self.pad_tokens(a["tokens"]) for a in actors], dtype=np.int64)
        return self.class_outputs(ids, self.classify_proba(feats, tokens))

    @staticmethod
    def pad_tokens(rows: Any) -> np.ndarray:
        """Left-pad one actor's token rows to ``(SEQ_LEN, 4)``; rejects malformed input."""
        from .feature_spec import TOKEN_PAD, TOKEN_VOCAB

        t = np.asarray(rows, dtype=np.int64).reshape(-1, len(TOKEN_FIELDS))
        if len(t) > SEQ_LEN:
            raise ValueError(f"at most {SEQ_LEN} token rows per actor, got {len(t)}")
        if len(t) and ((t < 0).any() or (t > np.asarray(TOKEN_VOCAB)).any()):
            raise ValueError("token id outside the vocabulary")
        out = np.tile(np.asarray(TOKEN_PAD, dtype=np.int64), (SEQ_LEN, 1))
        if len(t):
            out[SEQ_LEN - len(t):] = t
        return out

    # ------------------------------------------------------------- VAE
    def fingerprint(self, system_stats: Any) -> dict[str, Any]:
        if self.vae is None:
            raise MissingComponent(self.vae_subdir)
        s = np.asarray(system_stats, dtype=np.float64).reshape(1, len(SYSTEM_STATS))
        x = self.torch.tensor((s - self.mean) / self.std, dtype=self.torch.float32)
        out = self.vae.infer(x)
        mu = out["mu"].numpy().astype(np.float64)
        maha, nearest = mahalanobis_to_clusters(mu, self.centers, self.cov)
        recon = float(out["recon_error"][0])
        flags = {
            "recon": recon > self.thresholds.get("recon_error", np.inf),
            "mahalanobis": float(maha[0]) > self.thresholds.get("mahalanobis", np.inf),
        }
        flags["any"] = flags["recon"] or flags["mahalanobis"]
        return {
            "fingerprint": [float(v) for v in mu[0]],
            "recon_error": recon,
            "mahalanobis": float(maha[0]),
            "nearest_cluster": int(nearest[0]),
            "pred_p99_log": float(out["pred_p99_log"][0]),
            "ood_flags": flags,
        }

    # ------------------------------------------------------------- MLP
    def policy(self, fingerprint: list[float], actors: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``actors``: ``[{actor_id, class, confidence}]`` → priority + probabilities per actor."""
        if self.mlp is None:
            raise MissingComponent("mlp")
        if len(fingerprint) != FINGERPRINT_DIM:
            raise ValueError(f"fingerprint must have {FINGERPRINT_DIM} values")
        if not actors:
            return []
        x = np.asarray([policy_input(fingerprint, a["class"], a["confidence"]) for a in actors], dtype=np.float32)
        probs = self.mlp.predict_proba(self.torch.tensor(x)).numpy()
        return [{"actor_id": int(a["actor_id"]), "priority": int(np.argmax(p)),
                 "probabilities": [float(v) for v in p]} for a, p in zip(actors, probs, strict=True)]

    # ------------------------------------------------------ whole cycle
    def infer_cycle(
        self, cycle_idx: int, system_stats: Any | None, actors: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Classify every actor; fingerprint the system; MLP priority for every actor.

        The policy uses each actor's *raw* class and confidence from this
        cycle (the same inputs the priority labels were built with). Mode
        decisions (FULL / CLASS-ONLY / BYPASS) are never made here.
        """
        cls = self.classify(actors) if actors else []
        fp = None
        if system_stats is not None and self.vae is not None:
            fp = self.fingerprint(system_stats)
        if fp is not None and self.mlp is not None and cls:
            pol = {p["actor_id"]: p for p in self.policy(fp["fingerprint"], cls)}
            for c in cls:
                c["priority"] = pol[c["actor_id"]]["priority"]
                c["priority_probabilities"] = pol[c["actor_id"]]["probabilities"]
        else:
            for c in cls:
                c["priority"] = None
                c["priority_probabilities"] = None
        return {"cycle_idx": int(cycle_idx), "model_revision": self.revision, "actors": cls, "fingerprint": fp}
