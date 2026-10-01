"""Save/load helpers: safetensors for torch models, skops for the Random Forest,
plain JSON for configs, scalers, clusters and thresholds. No pickle.

Model repo layout (one subfolder per component)::

    seq/model.safetensors  seq/config.json  seq/metrics.json   (Trace Transformer: the classifier)
    rf/model.skops  rf/config.json  rf/metrics.json            (Random Forest: baseline classifier)
    vae/model.safetensors  vae/config.json  vae/scaler.json  vae/kmeans.json
    vae/ood_thresholds.json  vae/metrics.json
    vae_plain/...   (same files; ablation variant, beta=0 and no aux loss)
    mlp/model.safetensors  mlp/config.json  mlp/metrics.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SAFE_SKOPS_PREFIXES: tuple[str, ...] = ("sklearn.", "numpy.", "builtins.")


def save_json(obj: Any, path: str | Path) -> None:
    """Write JSON with sorted keys; NaN/inf become null."""

    def clean(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, (float, np.floating)):
            f = float(x)
            return None if (math.isnan(f) or math.isinf(f)) else f
        return x

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(obj), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ torch
def save_torch(model: Any, directory: str | Path, config: dict[str, Any]) -> None:
    """Write ``model.safetensors`` and ``config.json`` into ``directory``."""
    from safetensors.torch import save_file

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(d / "model.safetensors"))
    save_json(config, d / "config.json")


def load_torch(kind: str, directory: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load a ``seq``, ``vae`` or ``mlp`` model saved by :func:`save_torch` (eval mode, CPU)."""
    from safetensors.torch import load_file

    from .architectures import build_model

    d = Path(directory)
    config = load_json(d / "config.json")
    model = build_model(kind, config)
    model.load_state_dict(load_file(str(d / "model.safetensors"), device="cpu"))
    model.eval()
    return model, config


# ---------------------------------------------------------------- sklearn
def save_rf(model: Any, directory: str | Path, config: dict[str, Any]) -> None:
    """Write ``model.skops`` and ``config.json`` into ``directory``."""
    import skops.io as sio

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    sio.dump(model, d / "model.skops")
    save_json(config, d / "config.json")


def load_rf(directory: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load the Random Forest, trusting only scikit-learn / NumPy types.

    Raises:
        ValueError: if the file references any other (untrusted) type.
    """
    import skops.io as sio

    d = Path(directory)
    path = d / "model.skops"
    untrusted = sio.get_untrusted_types(file=path)
    bad = [t for t in untrusted if not t.startswith(SAFE_SKOPS_PREFIXES)]
    if bad:
        raise ValueError(f"refusing to load {path}: unexpected types {bad}")
    model = sio.load(path, trusted=untrusted)
    return model, load_json(d / "config.json")


# ------------------------------------------------------------ VAE extras
def save_scaler(mean: np.ndarray, std: np.ndarray, path: str | Path) -> None:
    save_json({"mean": np.asarray(mean, float), "std": np.asarray(std, float)}, path)


def load_scaler(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    d = load_json(path)
    mean = np.asarray(d["mean"], dtype=np.float64)
    std = np.asarray(d["std"], dtype=np.float64)
    return mean, np.where(std > 0, std, 1.0)


def save_kmeans(centers: np.ndarray, covariances: np.ndarray, path: str | Path) -> None:
    save_json({"centers": np.asarray(centers, float), "covariances": np.asarray(covariances, float)}, path)


def load_kmeans(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    d = load_json(path)
    return np.asarray(d["centers"], dtype=np.float64), np.asarray(d["covariances"], dtype=np.float64)


def mahalanobis_to_clusters(
    z: np.ndarray, centers: np.ndarray, covariances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mahalanobis distance from each row of ``z`` to its nearest cluster.

    Returns:
        ``(distance, nearest_cluster)`` arrays of length ``len(z)``.
    """
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    inv = np.stack([np.linalg.pinv(c) for c in covariances])
    d2 = np.empty((len(z), len(centers)))
    for k, (mu, ic) in enumerate(zip(centers, inv, strict=True)):
        diff = z - mu
        d2[:, k] = np.einsum("ij,jk,ik->i", diff, ic, diff)
    nearest = d2.argmin(axis=1)
    return np.sqrt(np.maximum(d2[np.arange(len(z)), nearest], 0.0)), nearest
