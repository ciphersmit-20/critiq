"""HF Space API tests (run in-process) and remote vs hub_local consistency.

The Space folder is copied to a temp dir and ``critiq_models`` is copied into
``app/`` exactly as notebook 04 does at deploy time.
"""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from critiq.inference.contract import ActorFeatures
from critiq.inference.hub_local import HubLocalClient
from critiq.inference.remote import RemoteClient
from tests.helpers import make_models

COLAB = Path(__file__).resolve().parents[2] / "critiq-colab"
pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture
def space(tmp_path, monkeypatch):
    if not (COLAB / "hf_space").is_dir():
        pytest.skip("critiq-colab not present")
    root = tmp_path / "space"
    shutil.copytree(COLAB / "hf_space", root)
    shutil.copytree(COLAB / "critiq_models", root / "app" / "critiq_models")
    models = make_models(tmp_path / "models")
    monkeypatch.setenv("MODEL_DIR", str(models))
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


def _actors(n: int, seed: int = 0) -> list[ActorFeatures]:
    rng = np.random.default_rng(seed)
    scale = np.array([1, 17, 2, 1, 1e5, 3, 500, 50, 1, 1, 10, 1])
    return [ActorFeatures(i, rng.random(12) * scale) for i in range(n)]


def test_health_and_spec(space) -> None:
    client, _ = space
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["components"] == {"rf": True, "vae": True, "mlp": True}
    assert h["model_revision"] == "local:models"
    s = client.get("/v1/spec").json()
    assert len(s["actor_features"]) == 12 and len(s["system_stats"]) == 60 and len(s["policy_features"]) == 38


def test_endpoints_and_validation(space) -> None:
    client, _ = space
    r = client.post("/v1/classify", json={"actors": [{"actor_id": 3, "features": [0.1] * 12}]})
    assert r.status_code == 200
    a = r.json()["actors"][0]
    assert a["actor_id"] == 3 and 0 <= a["class"] < 5 and len(a["probabilities"]) == 5
    assert "model_revision" in r.json()
    assert client.post("/v1/classify", json={"actors": [{"actor_id": 1, "features": [0.1] * 11}]}).status_code == 422
    assert client.post("/v1/fingerprint", json={"system_stats": [0.0] * 59}).status_code == 422
    fp = client.post("/v1/fingerprint", json={"system_stats": [0.1] * 60}).json()
    assert len(fp["fingerprint"]) == 32 and set(fp["ood_flags"]) == {"recon", "mahalanobis", "any"}
    pol = client.post("/v1/policy", json={"fingerprint": fp["fingerprint"],
                                          "actors": [{"actor_id": 1, "class": 2, "confidence": 0.7}]}).json()
    assert 0 <= pol["actors"][0]["priority"] <= 3 and len(pol["actors"][0]["probabilities"]) == 4
    cyc = client.post("/v1/infer_cycle", json={"cycle_idx": 9, "system_stats": [0.1] * 60,
                                               "actors": [{"actor_id": 1, "features": [0.2] * 12}]}).json()
    assert cyc["cycle_idx"] == 9 and cyc["actors"][0]["priority"] is not None and cyc["fingerprint"]


def test_private_space_requires_bearer(space, monkeypatch) -> None:
    client, _ = space
    monkeypatch.setenv("API_TOKEN", "secret-test-value")
    assert client.get("/v1/spec").status_code == 401
    assert client.get("/v1/spec", headers={"Authorization": "Bearer nope"}).status_code == 403
    assert client.get("/v1/spec", headers={"Authorization": "Bearer secret-test-value"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_remote_and_hub_local_make_identical_decisions(space) -> None:
    client, models = space
    remote = RemoteClient("http://testserver", session=client)
    local = HubLocalClient(model_dir=models, revision="local:models")
    rng = np.random.default_rng(5)
    for cycle in range(60):
        acts = _actors(int(rng.integers(1, 6)), seed=cycle)
        stats = rng.random(60)
        r = remote.infer_cycle(cycle, stats, acts)
        h = local.infer_cycle(cycle, stats, acts)
        assert [a.cls for a in r.actors] == [a.cls for a in h.actors]
        assert [a.priority for a in r.actors] == [a.priority for a in h.actors]
        assert r.fingerprint.nearest_cluster == h.fingerprint.nearest_cluster
        assert r.fingerprint.ood_flags == h.fingerprint.ood_flags
        assert np.allclose(r.fingerprint.fingerprint, h.fingerprint.fingerprint, atol=1e-6)


def test_pipeline_decisions_identical_remote_vs_hub_local_500_cycles(space, tmp_path) -> None:
    """Phase 10 acceptance: identical decisions on >= 500 sampled cycles."""
    from critiq.api_consistency import compare_clients
    from critiq.config import load_config
    from critiq.traces import load_trace
    from tests.helpers import PER_VOLUME, make_processed_trace

    client, models = space
    cfg = load_config(root=tmp_path / "main", overrides=PER_VOLUME)
    make_processed_trace(cfg, "msr", "m1", n=30000, duration_s=260.0, seed=7)
    tr = load_trace(cfg, "msr", "m1")
    remote = RemoteClient("http://testserver", session=client)
    local = HubLocalClient(model_dir=models, revision="local:models")
    table, summary = compare_clients(tr, cfg, remote, local)
    assert summary["cycles"] >= 500
    assert summary["identical"], table[~table["all_match"]].head()
    assert set(table["mode_remote"]) & {"FULL", "RF_ONLY"}
