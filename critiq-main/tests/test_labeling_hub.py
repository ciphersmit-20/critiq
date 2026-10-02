"""Phases 5–7 on synthetic data: FIU map workflow, stage-1/2 staging, pull, labels."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from critiq.config import load_config
from critiq.hub.pull_models import current_models, pull_models
from critiq.hub.push_data import HubConfigError, push_data, repo_id
from critiq.inference.contract import SYSTEM_STATS
from critiq.inference.hub_local import HubLocalClient
from critiq.labeling.behavior_rules import apply_rules, host_sanity_report
from critiq.labeling.fiu_process_map import (
    ProcessMapError,
    dump_candidates,
    load_process_map,
    proc_from_actor_key,
)
from critiq.labeling.priority_labels import label_report, relabel
from critiq.labeling.stage2 import prepare_stage2
from critiq.tier1_observer.observer import write_actor_features
from tests.helpers import make_models, make_processed_trace, per_volume


@pytest.fixture
def small_cfg(tmp_path):
    return load_config(root=tmp_path, overrides=per_volume({"cost": {"label_pairs": 12, "horizon_cycles": 2},
                                                             "labeling": {"label_source": "fiu_process_map"}}))


def _prepare(cfg, tmp_path) -> None:
    make_processed_trace(cfg, "fiu", "f1", seed=1, procs=["nfsd", "mysqld", "syslogd", "cron", "httpd"])
    make_processed_trace(cfg, "msr", "m1", seed=2)
    make_processed_trace(cfg, "alibaba", "a1", seed=3)
    for ds in ("fiu", "msr", "alibaba"):
        write_actor_features(cfg, ds)


def test_proc_from_actor_key() -> None:
    assert proc_from_actor_key("pid:12:httpd") == "httpd"
    assert proc_from_actor_key("pid:12:a:b") == "a:b"


def test_behavior_rules_fire_in_order(cfg) -> None:
    df = pd.DataFrame([
        {"read_ratio": 0.0, "mean_size_log2": 12, "seq_score": 0, "gap_mean_us": 1, "gap_cv": 0, "iops": 5,
         "mbps": 0.01, "small_write_share": 0.9, "offset_spread": 0, "queue_depth": 0, "time_of_day": 0},
        {"read_ratio": 0.9, "mean_size_log2": 12, "seq_score": 0.1, "gap_mean_us": 1, "gap_cv": 0, "iops": 200,
         "mbps": 1, "small_write_share": 0.0, "offset_spread": 0, "queue_depth": 0, "time_of_day": 0},
        {"read_ratio": 0.9, "mean_size_log2": 17, "seq_score": 0.9, "gap_mean_us": 1, "gap_cv": 0, "iops": 200,
         "mbps": 20, "small_write_share": 0.0, "offset_spread": 0, "queue_depth": 0, "time_of_day": 0},
        {"read_ratio": 0.5, "mean_size_log2": 14, "seq_score": 0.5, "gap_mean_us": 1, "gap_cv": 0.1, "iops": 100,
         "mbps": 1, "small_write_share": 0.1, "offset_spread": 0, "queue_depth": 0, "time_of_day": 0},
    ])
    cls, why = apply_rules(df, cfg.labeling.behavior_rules)
    assert cls.tolist() == [4, 0, 2, -1]
    assert why.tolist() == ["system", "latency_critical", "throughput", ""]


def test_fiu_map_workflow_and_stage1(small_cfg, tmp_path) -> None:
    cfg = small_cfg
    _prepare(cfg, tmp_path)
    cand = pd.read_csv(dump_candidates(cfg))
    assert set(cand["proc_name"]) == {"nfsd", "mysqld", "syslogd", "cron", "httpd"}
    assert cand["cumulative_share"].iloc[-1] == pytest.approx(1.0)
    labels = cfg.resolve_path("labels")
    assert (labels / "fiu_process_map_TEMPLATE.csv").is_file()
    with pytest.raises(ProcessMapError, match="not found"):
        load_process_map(cfg)
    # the team fills the map (here: synthetic test values)
    pd.DataFrame({"proc_name": ["nfsd", "mysqld"], "class": ["latency_critical", "2"]}).to_csv(
        labels / "fiu_process_map.csv", index=False)
    with pytest.raises(ProcessMapError, match="covers"):
        load_process_map(cfg)
    full = {"proc_name": ["nfsd", "mysqld", "syslogd", "cron", "httpd"],
            "class": ["0", "2", "system", "3", "interactive"]}
    pd.DataFrame(full).to_csv(labels / "fiu_process_map.csv", index=False)
    assert load_process_map(cfg)["syslogd"] == 4

    res = push_data(cfg, 1, dry_run=True)
    out = cfg.resolve_path("processed").parent / "hub_staging" / "stage1"
    fiu = pd.read_parquet(next((out / "actor_features" / "fiu").glob("*.parquet")))
    assert set(fiu["label"]) <= {0, 1, 2, 3, 4} and (fiu["label"] >= 0).all()
    assert "rule_class" in pd.read_parquet(next((out / "actor_features" / "msr").glob("*.parquet")))
    assert json.loads((out / "feature_spec.json").read_text())["system_stats"] == list(SYSTEM_STATS)
    assert "fiu/f1" in json.loads((out / "splits.json").read_text())
    assert "Config hash" in (out / "README.md").read_text()
    assert res["counts"]["actor_features/fiu"] == len(fiu)


def test_placeholder_repo_and_missing_token_rejected(tmp_path, monkeypatch) -> None:
    cfg = load_config(root=tmp_path, overrides=per_volume(
        {"huggingface": {"dataset_repo": "<hf-username>/critiq-v2-data"}}))
    with pytest.raises(HubConfigError, match="username"):
        repo_id(cfg, "dataset_repo")
    from critiq.hub.push_data import hf_token

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    with pytest.raises(HubConfigError, match="HF_TOKEN"):
        hf_token()


def test_stage2_pipeline_with_tiny_models(small_cfg, tmp_path) -> None:
    cfg = small_cfg
    _prepare(cfg, tmp_path)
    info = pull_models(cfg, from_dir=make_models(tmp_path / "snapshot"))
    assert info["components"] == {"seq": False, "rf": True, "vae": True, "vae_plain": True, "mlp": True}
    assert current_models(cfg)["commit"] == "local:snapshot"
    assert (cfg.resolve_path("research") / "results" / "model_reports" / "rf_metrics.json").is_file()

    client = HubLocalClient(cfg)
    summary = prepare_stage2(cfg, client, n_jobs=1)
    assert summary["clf_revision"] == "local:snapshot"
    feats = cfg.resolve_path("features")
    sys_df = pd.read_parquet(feats / "msr" / "m1_system.parquet")
    assert list(sys_df.columns[4:64]) == list(SYSTEM_STATS)
    assert (sys_df["clf_revision"] == "local:snapshot").all()
    cls_df = pd.read_parquet(feats / "fiu" / "f1_classes.parquet")
    assert {"clf_class", "clf_confidence", "stab_class"} <= set(cls_df.columns)

    labels = pd.read_parquet(cfg.resolve_path("labels") / "priority_labels.parquet")
    assert 0 < len(labels) <= 13
    assert set(labels["dataset"]) <= {"fiu", "msr"}
    assert set(labels["split"]) <= {"train", "val"}
    assert labels["label"].between(0, 3).all()
    costs = labels[[f"cost_p{p}" for p in range(4)]].to_numpy()
    chosen = costs[np.arange(len(labels)), labels["label"].to_numpy()]
    assert (chosen <= costs.min(axis=1) + float(cfg.cost.min_gain) + 1e-9).all()  # default kept unless it clearly loses
    acted = labels["label"].to_numpy() != 2
    assert np.allclose(chosen[acted], costs.min(axis=1)[acted])
    assert labels["label"].isin([0, 2, 3]).all()  # P1 == P2 under mq-deadline: never chosen
    again_labels = relabel(labels, cfg.cost)  # stored branch outcomes reproduce costs and labels
    assert np.allclose(again_labels[[f"cost_p{p}" for p in range(4)]].to_numpy(), costs)
    assert (again_labels["label"] == labels["label"]).all()
    rep = label_report(labels)
    assert rep["n"] == len(labels) and 0 <= rep["tie_rate"] <= 1

    # deterministic: same seed -> same sampled pairs and labels
    again = prepare_stage2(cfg, client, n_jobs=1)
    labels2 = pd.read_parquet(cfg.resolve_path("labels") / "priority_labels.parquet")
    assert again["labels"] == len(labels)
    pd.testing.assert_frame_equal(labels, labels2)

    res = push_data(cfg, 2, dry_run=True)
    assert res["counts"]["priority_labels"] == len(labels)
    stage2 = cfg.resolve_path("processed").parent / "hub_staging" / "stage2"
    assert json.loads((stage2 / "stage2.json").read_text())["clf_revision"] == "local:snapshot"

    report = host_sanity_report(pd.read_parquet(feats / "msr" / "m1_actor.parquet"), cfg.labeling.behavior_rules)
    assert len(report) == 5


def test_stage1_with_msr_behavior_rule_labels(tmp_path) -> None:
    cfg = load_config(root=tmp_path, overrides=per_volume({"labeling": {"label_source": "msr_behavior_rules"}}))
    for i in range(4):
        make_processed_trace(cfg, "msr", f"m{i}", n=3000, duration_s=20.0, seed=40 + i)
    write_actor_features(cfg, "msr")
    res = push_data(cfg, 1, dry_run=True)  # no FIU map needed
    out = cfg.resolve_path("processed").parent / "hub_staging" / "stage1"
    src = json.loads((out / "label_source.json").read_text())
    assert src["label_source"] == "msr_behavior_rules" and src["train_dataset"] == "msr"
    assert len(src["holdout_traces"]["msr"]) == 1  # 20% of 4 servers
    frames = [pd.read_parquet(p) for p in (out / "actor_features" / "msr").glob("*.parquet")]
    df = pd.concat(frames, ignore_index=True)
    assert (df["label"] == df["rule_class"]).all()
    held = df[df["trace_name"].isin(src["holdout_traces"]["msr"])]
    assert len(held) and (held["split"] == "test").all() and held["is_holdout"].all()
    assert res["counts"]["actor_features/msr"] == len(df)
