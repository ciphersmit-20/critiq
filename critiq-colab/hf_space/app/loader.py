"""Load model artifacts at startup from ``MODEL_REPO@MODEL_REVISION``.

Environment variables (set as Space variables/secrets by notebook 04):

* ``MODEL_REPO``        — e.g. ``user/critiq-v2-models`` (required unless MODEL_DIR is set)
* ``MODEL_REVISION``    — branch or commit (default ``main``); resolved to a commit hash
* ``HF_TOKEN``          — secret, needed when the model repo is private
* ``REQUIRED_COMPONENTS`` — comma list, default ``seq,vae,mlp``; startup fails if any is missing
* ``MODEL_DIR``         — local folder instead of downloading (used by tests)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .critiq_models.runtime import ModelBundle

logger = logging.getLogger("critiq.space")


class StartupError(RuntimeError):
    """Required model artifacts are missing."""


def load_bundle() -> tuple[ModelBundle, str]:
    """Return ``(bundle, model_repo)``; raises :class:`StartupError` on missing components."""
    required = [c for c in os.environ.get("REQUIRED_COMPONENTS", "seq,vae,mlp").split(",") if c]
    local = os.environ.get("MODEL_DIR")
    if local:
        path, revision, repo = Path(local), f"local:{Path(local).name}", "local"
    else:
        from huggingface_hub import HfApi, snapshot_download

        repo = os.environ.get("MODEL_REPO", "")
        if not repo:
            raise StartupError("MODEL_REPO is not set")
        token = os.environ.get("HF_TOKEN") or None
        revision = HfApi(token=token).model_info(repo, revision=os.environ.get("MODEL_REVISION", "main")).sha
        path = Path(snapshot_download(repo, revision=revision, token=token))
    bundle = ModelBundle(path, revision=str(revision))
    missing = [c for c in required if not bundle.components.get(c)]
    if missing:
        raise StartupError(f"missing model components in {repo}@{revision}: {missing}")
    logger.info("loaded %s@%s: %s", repo, revision, bundle.components)
    return bundle, repo
