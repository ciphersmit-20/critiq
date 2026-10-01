"""Shared pytest fixtures. Tiny synthetic fixtures only — never used for results."""

from __future__ import annotations

from pathlib import Path

import pytest

from critiq.config import Config, load_config
from tests.helpers import PER_VOLUME

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Default config with all relative paths rooted in a temp directory."""
    return load_config(root=tmp_path, overrides=PER_VOLUME)
