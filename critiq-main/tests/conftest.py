"""Shared pytest fixtures. Tiny synthetic fixtures only — never used for results."""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import pytest

from critiq.config import Config, load_config
from tests.helpers import PER_VOLUME, make_models

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Default config with all relative paths rooted in a temp directory."""
    return load_config(root=tmp_path, overrides=PER_VOLUME)


COLAB = Path(__file__).resolve().parents[2] / "critiq-colab"


@pytest.fixture
def space(tmp_path, monkeypatch, request):
    if not (COLAB / "hf_space").is_dir():
        pytest.skip("critiq-colab not present")
    root = tmp_path / "space"
    shutil.copytree(COLAB / "hf_space", root)
    shutil.copytree(COLAB / "critiq_models", root / "app" / "critiq_models")
    models = make_models(tmp_path / "models", with_seq=getattr(request, "param", "rf") == "seq")
    monkeypatch.setenv("MODEL_DIR", str(models))
    monkeypatch.setenv("REQUIRED_COMPONENTS", f"{getattr(request, 'param', 'rf')},vae,mlp")
    monkeypatch.delenv("PRIVATE_SPACE", raising=False)
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.syspath_prepend(str(root))
    for m in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        del sys.modules[m]
    main = importlib.import_module("app.main")
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        yield client, models
    for m in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        del sys.modules[m]
