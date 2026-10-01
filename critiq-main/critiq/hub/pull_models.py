"""Download trained models from the Hugging Face model repo (spec Section 10.7).

``critiq hub pull-models`` downloads ``model_repo@model_revision`` into
``data/models/<commit>/``, records the resolved commit in
``data/models/current.json`` and copies each component's ``metrics.json`` to
``research/results/model_reports/<component>_metrics.json``.

``--from-dir`` registers an already-downloaded (or locally produced) model
folder instead, which keeps offline runs and tests possible.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from critiq.config import Config
from critiq.hub.push_data import repo_id

logger = logging.getLogger(__name__)

COMPONENTS = ("seq", "rf", "vae", "vae_plain", "mlp")


def models_root(cfg: Config) -> Path:
    return cfg.resolve_path("processed").parent / "models"


def _register(cfg: Config, path: Path, commit: str, requested: str) -> dict[str, Any]:
    present = {c: (path / c).is_dir() for c in COMPONENTS}
    info = {"path": str(path.resolve()), "commit": commit, "requested_revision": requested, "components": present}
    root = models_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    (root / "current.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    reports = cfg.resolve_path("research") / "results" / "model_reports"
    reports.mkdir(parents=True, exist_ok=True)
    for c in COMPONENTS:
        m = path / c / "metrics.json"
        if m.is_file():
            shutil.copyfile(m, reports / f"{c}_metrics.json")
    logger.info("models at %s (commit %s): %s", path, commit, present)
    return info


def pull_models(cfg: Config, revision: str | None = None, from_dir: Path | None = None) -> dict[str, Any]:
    """Download (or register) model weights; returns the ``current.json`` contents."""
    rev = revision or str(cfg.huggingface.model_revision)
    if from_dir is not None:
        return _register(cfg, Path(from_dir), commit=f"local:{Path(from_dir).name}", requested=rev)
    import os

    from huggingface_hub import HfApi, snapshot_download

    rid = repo_id(cfg, "model_repo")
    from huggingface_hub import get_token

    token = os.environ.get("HF_TOKEN") or get_token() or None
    commit = HfApi(token=token).model_info(rid, revision=rev).sha
    dest = models_root(cfg) / str(commit)
    snapshot_download(rid, revision=commit, local_dir=str(dest), token=token)
    return _register(cfg, dest, commit=str(commit), requested=rev)


def current_models(cfg: Config) -> dict[str, Any] | None:
    """Contents of ``data/models/current.json`` or ``None`` if nothing was pulled."""
    p = models_root(cfg) / "current.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
