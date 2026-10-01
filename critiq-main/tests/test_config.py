"""Tests for configuration loading, validation and hashing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from critiq.config import DEFAULT_CONFIG_PATH, ConfigError, config_hash, load_config
from tests.helpers import PER_VOLUME


def test_default_config_loads(cfg) -> None:
    assert cfg.seed == 42
    assert cfg.cycle_ms == 500
    assert cfg.parsing.chunk_rows == 1_000_000
    assert cfg.rf_only_map[4] == 3
    assert list(cfg.classes) == ["latency_critical", "interactive", "throughput", "maintenance", "system"]


def test_hash_is_stable_and_order_independent(cfg) -> None:
    assert cfg.hash() == load_config(overrides=PER_VOLUME).hash()
    d = cfg.to_dict()
    reordered = dict(reversed(list(d.items())))
    assert config_hash(reordered) == cfg.hash()


def test_override_changes_hash(cfg) -> None:
    other = load_config(overrides={"seed": 7})
    assert other.seed == 7
    assert other.hash() != cfg.hash()


def test_resolve_path_is_rooted(cfg, tmp_path: Path) -> None:
    assert cfg.resolve_path("raw") == tmp_path / "data" / "raw"


def test_config_is_read_only_copy(cfg) -> None:
    seeds = cfg.eval.seeds
    seeds.append(999)
    assert 999 not in cfg.eval.seeds


@pytest.mark.parametrize(
    "override, message",
    [
        ({"split": {"train": 0.8}}, "split"),
        ({"rf_only_map": {5: 1}}, "rf_only_map"),
        ({"rf_only_map": {4: 7}}, "rf_only_map"),
        ({"parsing": {"max_malformed_fraction": 1.5}}, "max_malformed_fraction"),
        ({"huggingface": {"inference_mode": "cloud"}}, "inference_mode"),
        ({"cost": {"class_weights": {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.0, 4: 0.0}}}, "class_weights"),
    ],
)
def test_invalid_values_rejected(override, message) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=override)


def test_missing_section_rejected(tmp_path: Path) -> None:
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    del data["guard"]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="guard"):
        load_config(p)
