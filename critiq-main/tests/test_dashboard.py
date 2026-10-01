"""Headless smoke test of the Streamlit dashboard (Streamlit AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from critiq.config import DEFAULT_CONFIG_PATH, load_config
from critiq.hub.pull_models import pull_models
from critiq.inference.hub_local import HubLocalClient
from critiq.pipeline import run_critiq
from critiq.runs import save_run
from critiq.traces import load_trace
from tests.helpers import PER_VOLUME, make_models, make_processed_trace

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "app" / "simulation_dashboard.py"


def test_dashboard_runs_simulation_and_shows_saved_runs(tmp_path, monkeypatch) -> None:
    root = tmp_path / "proj"
    cfg = load_config(root=root, overrides=PER_VOLUME)
    make_processed_trace(cfg, "msr", "m1", n=4000, duration_s=30.0, seed=3)
    pull_models(cfg, from_dir=make_models(tmp_path / "snapshot"))
    tr = load_trace(cfg, "msr", "m1")
    save_run(cfg, run_critiq(tr, cfg, HubLocalClient(cfg), max_cycles=30), "demo")

    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["huggingface"]["space_url"] = "https://<hf-username>-critiq-v2-api.hf.space"  # no network in tests
    data["devices"] = None
    data["split"]["holdout_traces"] = {"msr": "auto"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setenv("CRITIQ_CONFIG", str(cfg_path))
    monkeypatch.setenv("CRITIQ_ROOT", str(root))

    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    assert any("Saved research runs" in s.value for s in at.subheader)
    at.sidebar.number_input[1].set_value(20.0)       # 20 s segment
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception
    assert "sim" in at.session_state
    assert any("Guard:" in m.value for m in at.markdown)
    assert any(s.value == "Guard timeline" for s in at.subheader)
