"""Configuration loading, validation and hashing.

The YAML file in ``configs/default.yaml`` is the single source of run settings.
It is loaded into a read-only :class:`Config` that supports both attribute
access (``cfg.parsing.chunk_rows``) and mapping access (``cfg["parsing"]``).
Every run records :meth:`Config.hash` so results can be traced to settings.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"

REQUIRED_SECTIONS: tuple[str, ...] = (
    "seed", "cycle_ms", "huggingface", "paths", "parsing", "features", "classes",
    "split", "stabilizer", "guard", "class_map", "feedback", "sim", "cost", "labeling", "eval",
)


class ConfigError(ValueError):
    """Raised when a configuration file is missing keys or has invalid values."""


class ConfigNode(Mapping[str, Any]):
    """Read-only, attribute-accessible view over a nested mapping."""

    def __init__(self, data: Mapping[Any, Any], path: str = "") -> None:
        self._data: dict[Any, Any] = dict(data)
        self._path = path

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"config key '{self._path}{name}' not found") from None

    def __getitem__(self, key: Any) -> Any:
        value = self._data[key]
        if isinstance(value, Mapping):
            return ConfigNode(value, f"{self._path}{key}.")
        return copy.deepcopy(value) if isinstance(value, list) else value

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"ConfigNode({self._path or '<root>'}, keys={list(self._data)})"

    def to_dict(self) -> dict[Any, Any]:
        """Return a deep copy of the underlying data as plain Python objects."""
        return copy.deepcopy(self._data)


class Config(ConfigNode):
    """Top-level configuration with path resolution and a stable content hash."""

    def __init__(self, data: Mapping[str, Any], source: Path | None, root: Path) -> None:
        super().__init__(data)
        self.source = source
        self.root = root

    def resolve_path(self, key: str) -> Path:
        """Resolve ``paths.<key>`` relative to the project root."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else (self.root / p)

    def hash(self) -> str:
        """Return a 12-hex-digit SHA-256 of the canonical JSON form of the config."""
        return config_hash(self.to_dict())

    def hash_of(self, *sections: str) -> str:
        """Hash of only the named top-level sections (for caches that depend on part of the config)."""
        data = self.to_dict()
        return config_hash({k: data.get(k) for k in sections})


def config_hash(data: Mapping[str, Any]) -> str:
    """Hash a config mapping deterministically (key order does not matter)."""
    canonical = json.dumps(_stringify_keys(data), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _stringify_keys(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_keys(v) for v in obj]
    return obj


def _deep_merge(base: dict[Any, Any], override: Mapping[Any, Any]) -> dict[Any, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
) -> Config:
    """Load, merge overrides into, and validate a YAML configuration.

    Args:
        path: YAML file; defaults to ``configs/default.yaml``.
        overrides: nested mapping deep-merged over the file contents.
        root: directory that relative ``paths.*`` resolve against
            (defaults to the ``critiq-main`` project root).

    Raises:
        ConfigError: if the file is missing or validation fails.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise ConfigError(f"config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"config file {cfg_path} does not contain a mapping")
    if overrides:
        data = _deep_merge(data, overrides)
    validate_config(data)
    cfg = Config(data, cfg_path, Path(root) if root is not None else PROJECT_ROOT)
    logger.debug("loaded config %s (hash %s)", cfg_path, cfg.hash())
    return cfg


def validate_config(data: Mapping[str, Any]) -> None:
    """Check required sections and the value constraints that affect results.

    Raises:
        ConfigError: listing every problem found.
    """
    errors: list[str] = []
    missing = [s for s in REQUIRED_SECTIONS if s not in data]
    if missing:
        raise ConfigError(f"missing config sections: {missing}")

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    check(isinstance(data["seed"], int), "seed must be an integer")
    check(isinstance(data["cycle_ms"], (int, float)) and data["cycle_ms"] > 0, "cycle_ms must be > 0")

    hf = data["huggingface"]
    check(hf.get("inference_mode") in ("remote", "hub_local"), "huggingface.inference_mode must be remote|hub_local")

    parsing = data["parsing"]
    check(
        isinstance(parsing.get("chunk_rows"), int) and parsing["chunk_rows"] > 0,
        "parsing.chunk_rows must be a positive int",
    )
    mmf = parsing.get("max_malformed_fraction")
    check(isinstance(mmf, (int, float)) and 0 <= mmf < 1, "parsing.max_malformed_fraction must be in [0, 1)")
    check(
        parsing.get("alibaba_timestamp_unit", "us") in ("ns", "us", "ms", "s"),
        "parsing.alibaba_timestamp_unit must be ns|us|ms|s",
    )

    feats = data["features"]
    check(len(feats.get("system_windows", [])) == 3, "features.system_windows must have 3 entries (60 stats = 20 x 3)")
    check(len(feats.get("size_hist_bins_log2", [])) == 8, "features.size_hist_bins_log2 must have 8 entries")
    bins = feats.get("size_hist_bins_log2", [])
    check(list(bins) == sorted(bins), "features.size_hist_bins_log2 must be ascending")

    check(len(data["classes"]) == 5, "classes must list exactly 5 classes")
    check(data["labeling"].get("label_source", "fiu_process_map") in ("fiu_process_map", "msr_behavior_rules"),
          "labeling.label_source must be fiu_process_map | msr_behavior_rules")
    check(0 <= float(data["split"].get("holdout_fraction", 0.2)) < 1, "split.holdout_fraction must be in [0, 1)")

    split = data["split"]
    total = sum(float(split.get(k, 0)) for k in ("train", "val", "test"))
    check(math.isclose(total, 1.0, abs_tol=1e-9), f"split train+val+test must sum to 1 (got {total})")

    rf_map = data["class_map"]
    check(set(rf_map) == {0, 1, 2, 3, 4}, "class_map must have keys 0..4")
    check(all(v in (0, 1, 2, 3) for v in rf_map.values()), "class_map values must be priorities 0..3")

    check(data["sim"].get("device_profile") in ("hdd", "ssd"), "sim.device_profile must be hdd|ssd")
    check(data["sim"].get("scheduler") in ("mq_deadline", "bfq", "priority"),
          "sim.scheduler must be a priority-aware scheduler: mq_deadline|bfq|priority")

    weights = data["cost"].get("class_weights", {})
    check(set(weights) == {0, 1, 2, 3, 4}, "cost.class_weights must have keys 0..4")
    check(math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9), "cost.class_weights must sum to 1")

    check(0 <= data["eval"].get("safety_tolerance", -1) < 1, "eval.safety_tolerance must be in [0, 1)")

    if errors:
        raise ConfigError("invalid config:\n  - " + "\n  - ".join(errors))
