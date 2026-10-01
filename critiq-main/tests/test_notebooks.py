"""Execute the four Colab notebooks locally, in order, on synthetic data (dry run).

This checks the notebooks run top-to-bottom and that the whole chain
(stage-1 data → Trace Transformer + RF baseline → stage-2 data → beta-VAE → MLP → Space folder) produces
artifacts ``critiq-main`` can load. Hyperparameters are shrunk for speed.
Slow (~1–2 min); skip with ``-m "not slow"``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from critiq.config import load_config
from critiq.hub.pull_models import pull_models
from critiq.hub.push_data import push_data
from critiq.inference.contract import ActorFeatures
from critiq.inference.contract import feature_spec as fs
from critiq.inference.hub_local import HubLocalClient
from critiq.labeling.fiu_process_map import dump_candidates
from critiq.labeling.stage2 import prepare_stage2
from critiq.tier1_observer.observer import write_actor_features
from tests.helpers import make_processed_trace, per_volume

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

CRITIQ = Path(__file__).resolve().parents[2]
NB = CRITIQ / "critiq-colab" / "notebooks"
pytestmark = pytest.mark.slow


def run_nb(name: str, workdir: Path, overrides: dict, monkeypatch) -> None:
    monkeypatch.setenv("CRITIQ_NB_OVERRIDES", json.dumps(overrides))
    nb = nbformat.read(str(NB / name), as_version=4)
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3",
                                     resources={"metadata": {"path": str(workdir)}})
    client.execute()


def test_notebooks_end_to_end(tmp_path, monkeypatch) -> None:
    if not NB.is_dir():
        pytest.skip("critiq-colab not present")
    cfg = load_config(root=tmp_path / "main", overrides=per_volume({"cost": {"label_pairs": 40, "horizon_cycles": 2},
                                                                     "labeling": {"label_source": "fiu_process_map"}}))
    procs = ["nfsd", "mysqld", "syslogd", "cron", "httpd"]
    for i, (ds, dur) in enumerate((("fiu", 60.0), ("msr", 60.0), ("alibaba", 30.0))):
        make_processed_trace(cfg, ds, f"{ds}1", n=12000, duration_s=dur, seed=i, procs=procs)
        write_actor_features(cfg, ds)
    dump_candidates(cfg)
    pd.DataFrame({"proc_name": procs, "class": ["0", "2", "4", "3", "1"]}).to_csv(
        cfg.resolve_path("labels") / "fiu_process_map.csv", index=False)
    stage1 = Path(push_data(cfg, 1, dry_run=True)["folder"])
    out = tmp_path / "nb_out"
    common = {"dry_run": True, "project_dir": str(CRITIQ), "output_dir": str(out), "local_data_dir": str(stage1)}

    run_nb("01_train_classifier.ipynb", tmp_path, {
        **common, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32, "pretrain_epochs": 1,
        "finetune_epochs": 2, "probe_epochs": 1, "n_jobs": 1,
        "rf": {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 2, "max_features": "sqrt",
               "class_weight": "balanced"}}, monkeypatch)
    seq_metrics = json.loads((out / "seq" / "metrics.json").read_text())
    assert "macro_f1" in seq_metrics and (out / "seq" / "model.safetensors").is_file()
    assert set(seq_metrics["pretraining"]["val_next_request_accuracy"]) == {"op", "size", "jump", "gap"}
    assert (out / "seq" / "figures" / "seq_confusion_matrix.pdf").is_file()
    rf_metrics = json.loads((out / "rf" / "metrics.json").read_text())
    assert "macro_f1" in rf_metrics and (out / "rf" / "model.skops").is_file()
    assert (out / "rf" / "figures" / "rf_confusion_matrix.pdf").is_file()

    snapshot = tmp_path / "snapshot"
    for comp in ("seq", "rf"):
        shutil.copytree(out / comp, snapshot / comp)
    pull_models(cfg, from_dir=snapshot)
    prepare_stage2(cfg, HubLocalClient(cfg), n_jobs=1)
    stage2 = Path(push_data(cfg, 2, dry_run=True)["folder"])
    data = tmp_path / "hfdata"
    shutil.copytree(stage1, data)
    shutil.copytree(stage2, data, dirs_exist_ok=True)
    common.update(local_data_dir=str(data), local_models_dir=str(snapshot))

    run_nb("02_train_beta_vae.ipynb", tmp_path, {**common, "max_epochs": 4, "beta_warmup_epochs": 2,
                                                 "patience": 2, "tsne_sample": 60}, monkeypatch)
    vae_metrics = json.loads((out / "vae" / "metrics.json").read_text())
    assert vae_metrics["clf_revision"] == "local:snapshot" and len(vae_metrics["kl_per_dim"]) == 32
    assert (out / "vae_plain" / "kmeans.json").is_file()
    for sub in ("vae", "vae_plain"):
        shutil.copytree(out / sub, snapshot / sub)

    run_nb("03_train_policy_mlp.ipynb", tmp_path, {**common, "max_epochs": 3, "patience": 2}, monkeypatch)
    assert "accuracy" in json.loads((out / "mlp" / "metrics.json").read_text())
    shutil.copytree(out / "mlp", snapshot / "mlp")

    run_nb("04_deploy_hf_space.ipynb", tmp_path, common, monkeypatch)
    assert (out / "space_build" / "app" / "critiq_models" / "runtime.py").is_file()
    assert "{{METRICS}}" not in (out / "README.md").read_text()

    # the notebook-trained artifacts load and answer through critiq-main
    client = HubLocalClient(model_dir=snapshot, revision="local:snapshot")
    assert client.components == {"seq": True, "rf": True, "vae": True, "mlp": True} and client.needs_tokens
    tokens = np.tile(np.asarray(fs.TOKEN_PAD), (fs.SEQ_LEN, 1))
    tokens[-8:] = 1
    res = client.infer_cycle(0, np.zeros(60), [ActorFeatures(1, np.ones(12), tokens)])
    assert res.actors[0].priority in (0, 1, 2, 3) and res.fingerprint is not None
