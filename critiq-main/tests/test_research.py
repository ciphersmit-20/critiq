"""Phase 12 end-to-end on synthetic data: experiments → calculations → tables, figures, SUMMARY.md.

Numbers produced here are meaningless (tiny synthetic traces, untrained models);
the test only proves that `make research` regenerates everything. Slow.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from critiq.cli import main as cli_main
from critiq.config import DEFAULT_CONFIG_PATH, load_config
from critiq.experiments import plan, run_experiment
from critiq.hub.pull_models import pull_models
from critiq.runs import list_runs
from tests.helpers import make_models, make_processed_trace

MAIN = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def test_research_pipeline_regenerates_everything(tmp_path, monkeypatch) -> None:
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["devices"] = None  # synthetic traces: every trace is its own device
    data["split"]["holdout_traces"] = {"msr": "auto"}
    for k in data["paths"]:
        data["paths"][k] = str(tmp_path / data["paths"][k])
    data["eval"]["seeds"] = [42]
    data["huggingface"]["space_url"] = "https://<hf-username>-critiq-v2-api.hf.space"
    data["eval"]["bootstrap_resamples"] = 200
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    research = cfg.resolve_path("research")
    shutil.copytree(MAIN / "research" / "experiments", research / "experiments")
    shutil.copytree(MAIN / "research" / "calculations", research / "calculations")

    for i, name in enumerate(("f1", "f2")):
        make_processed_trace(cfg, "fiu", name, n=5000, duration_s=80.0, seed=10 + i,
                             procs=["nfsd", "mysqld", "syslogd", "cron", "httpd"])
    for i in range(3):
        make_processed_trace(cfg, "msr", f"m{i}", n=5000, duration_s=80.0, seed=20 + i)
    make_processed_trace(cfg, "alibaba", "a1", n=4000, duration_s=40.0, seed=30)
    pull_models(cfg, from_dir=make_models(tmp_path / "snapshot"))

    jobs = plan(cfg, "robustness")
    assert {j.test for j in jobs} >= {"cold_start", "unseen_alibaba", "sudden_shift", "homogeneous", "complex_mix"}
    for name in ("main_comparison", "typical_load", "ablations", "robustness"):
        assert run_experiment(cfg, name, n_jobs=1)["runs"] > 0
    assert run_experiment(cfg, "api_consistency").get("skipped")  # no Space in tests: skipped, not crashed
    runs = list_runs(cfg)
    assert set(runs["arm"]) >= {"noop", "mq_deadline", "kyber", "bfq", "static_map", "critiq", "no_guard"}
    n_before = len(runs)
    run_experiment(cfg, "main_comparison")  # resume: nothing re-run
    assert len(list_runs(cfg)) == n_before

    monkeypatch.setenv("CRITIQ_CONFIG", str(cfg_path))
    monkeypatch.setenv("CRITIQ_ROOT", str(MAIN))
    assert cli_main(["--config", str(cfg_path), "calc", "all"]) == 0

    tables = research / "results" / "tables"
    for t in ("main_comparison", "ablations", "robustness", "significance", "fairness_throughput", "overhead",
              "rf_metrics", "per_run_latency"):  # classifier_metrics needs a seq/ model (see test_run_all)
        assert (tables / f"{t}.csv").is_file() and (tables / f"{t}.md").is_file(), t
    mc = pd.read_csv(tables / "main_comparison.csv")
    assert {"p99_ci_lo_ms", "p99_ci_hi_ms", "p99_vs_base_pct"} <= set(mc.columns)
    rob = pd.read_csv(tables / "robustness.csv")
    assert "simulator_fidelity" in set(rob["test"])
    figs = research / "results" / "figures"
    for f in ("p99_by_scheduler_per_class", "latency_cdf_critical", "throughput_by_scheduler",
              "fairness_by_scheduler", "guard_mode_timeline", "ablation_p99", "robustness_summary",
              "tier_overhead", "rf_confusion_matrix", "rf_feature_importance"):
        assert (figs / f"{f}.png").is_file() and (figs / f"{f}.pdf").is_file(), f
    summary = (research / "reports" / "SUMMARY.md").read_text(encoding="utf-8")
    for heading in ("## Headline", "## Robustness", "## Missed targets", "## Limitations"):
        assert heading in summary
    assert (research / "reports" / "experiment_log.md").is_file()
