"""`critiq run-all --offline` from raw MSR-format CSV files to SUMMARY.md (synthetic data; slow).

This is exactly what the person running the project does: put traces in data/raw/msr
and run one command. Offline mode trains all three models on CPU and runs every
experiment without contacting Hugging Face.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from critiq.cli import main as cli_main
from critiq.config import DEFAULT_CONFIG_PATH, load_config
from tests.helpers import write_raw_msr

MAIN = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def test_run_all_offline_from_raw_msr(tmp_path) -> None:
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["devices"] = None  # synthetic traces: every trace is its own device
    data["split"]["holdout_traces"] = {"msr": "auto"}
    for k in data["paths"]:
        data["paths"][k] = str(tmp_path / data["paths"][k])
    data["eval"].update(seeds=[42], bootstrap_resamples=200)
    data["cost"].update(label_pairs=30, horizon_cycles=2)
    data["huggingface"]["space_url"] = "https://<hf-username>-critiq-v2-api.hf.space"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    research = cfg.resolve_path("research")
    shutil.copytree(MAIN / "research" / "experiments", research / "experiments")
    shutil.copytree(MAIN / "research" / "calculations", research / "calculations")

    raw = cfg.resolve_path("raw") / "msr"
    for i, (host, pattern) in enumerate([("web", "lc"), ("src", "tp"), ("hm", "sys"), ("bak", "maint")]):
        write_raw_msr(raw / f"{host}_{i}.csv", host, i, pattern, duration_s=120.0, seed=i)

    # without a raw folder it stops with a clear message; with it, everything runs
    assert cli_main(["--config", str(cfg_path), "run-all", "--offline", "--jobs", "1", "--status"]) == 0
    assert cli_main(["--config", str(cfg_path), "run-all", "--offline", "--jobs", "1"]) == 0

    state = json.loads((cfg.resolve_path("processed").parent / "run_all_state.json").read_text())
    assert all(state[s]["done"] for s in state)
    assert state["check"]["traces"]["msr"] == 4
    snap = cfg.resolve_path("processed").parent / "training" / "snapshot"
    for comp in ("seq", "rf", "vae", "vae_plain", "mlp"):
        assert (snap / comp / "metrics.json").is_file(), comp
    rf = json.loads((snap / "rf" / "metrics.json").read_text())
    assert rf["label_source"] == "msr_behavior_rules" and rf["train_dataset"] == "msr"
    assert (cfg.resolve_path("research") / "results" / "tables" / "calibration.csv").is_file()
    summary = (research / "reports" / "SUMMARY.md").read_text(encoding="utf-8")
    assert "## Headline" in summary
    tables = research / "results" / "tables"
    for t in ("main_comparison", "robustness", "classifier_metrics", "rf_metrics", "vae_quality", "mlp_metrics",
              "overhead"):
        assert (tables / f"{t}.csv").is_file(), t
    # re-running is a no-op: every stage is skipped
    assert cli_main(["--config", str(cfg_path), "run-all", "--offline", "--jobs", "1"]) == 0
