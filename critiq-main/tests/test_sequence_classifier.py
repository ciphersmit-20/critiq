"""Request tokens and the Trace Transformer classifier (Tier 2)."""

from __future__ import annotations

import numpy as np
import pytest

from critiq.hub.pull_models import pull_models
from critiq.inference.contract import ActorFeatures, InferenceUnavailable
from critiq.inference.contract import feature_spec as fs
from critiq.inference.hub_local import HubLocalClient
from critiq.inference.remote import RemoteClient
from critiq.labeling.sequences import build_sequences, decode_tokens
from critiq.pipeline import reference_class_tags, run_critiq
from critiq.sim.engine import RequestArrays
from critiq.sim.runner import build_engine
from critiq.tier1_observer.observer import Observer, extract_actor_features, tokens_fn
from critiq.tier1_observer.tokens import request_tokens
from critiq.tier1_observer.windows import RequestIndex
from critiq.traces import load_trace
from tests.helpers import make_models, make_processed_trace

PAD = np.asarray(fs.TOKEN_PAD)


def test_request_tokens_follow_the_definition() -> None:
    #            first   sequential  forward 1 MiB   backward    10 s later, 1 MiB request
    ts = np.array([0, 50, 5_000, 2_000_000, 12_000_000], np.int64)
    offset = np.array([0, 4096, 8192 + (1 << 20), 0, 1 << 33], np.int64)
    size = np.array([4096, 4096, 512, 65536, 1 << 20], np.int64)
    op = np.array([0, 1, 0, 0, 1], np.int8)
    req = RequestArrays(ts=ts, actor=np.zeros(5, np.int32), op=op, offset=offset, size=size)
    tok = request_tokens(RequestIndex.build(req, 1))
    assert tok[:, 0].tolist() == [0, 1, 0, 0, 1]
    assert tok[:, 1].tolist() == [3, 3, 0, 7, 11]                 # log2 size 12, 12, 9, 16, 20 -> minus 9
    assert tok[0, 2] == 0 and tok[1, 2] == 1                      # first request, then sequential
    assert tok[2, 2] == 2 + 1                                     # forward, 2^16 < 1 MiB <= 2^20
    assert tok[3, 2] == 2 + 2 + 6                                 # backward, 2^20 < distance <= 2^24
    assert tok[4, 2] == 2 + 5                                     # forward, more than 2^32
    assert tok[:, 3].tolist() == [0, 1, 3, 6, 7]                  # none, <100 us, <10 ms, <10 s, >=10 s
    assert (tok < np.asarray(fs.TOKEN_VOCAB)).all()


def test_table_tokens_equal_runtime_tokens_and_pad_short_windows(cfg) -> None:
    make_processed_trace(cfg, "msr", "m1", n=6000, duration_s=40.0, seed=4)
    tr = load_trace(cfg, "msr", "m1")
    af = extract_actor_features(cfg, tr)
    table = tokens_fn(cfg, tr)(af)
    assert table.shape == (len(af), fs.SEQ_LEN, len(fs.TOKEN_FIELDS)) and table.dtype == np.int8
    n_real = (table[:, :, 0] < fs.TOKEN_VOCAB[0]).sum(axis=1)
    assert np.array_equal(n_real, np.minimum(af["iops"].to_numpy().round().astype(int), fs.SEQ_LEN))
    short = np.flatnonzero(n_real < fs.SEQ_LEN)
    assert len(short) and all((table[i, : fs.SEQ_LEN - n_real[i]] == PAD).all() for i in short[:50])  # left-padded

    req = RequestArrays.from_frame(tr.events)
    eng = build_engine(cfg, req, str(cfg.sim.scheduler), tr.n_actors, tr.span_bytes)
    obs = Observer(cfg, req, tr.n_actors, tr.meta, eng)
    for c in af["cycle_idx"].unique()[:40]:
        t_end = (int(c) + 1) * int(cfg.cycle_ms * 1000)
        eng.advance_to(t_end)
        ids, _ = obs.actor_features(t_end)
        rows = (af["cycle_idx"] == c).to_numpy()
        assert np.array_equal(obs.actor_tokens(t_end, ids), table[rows])

    af["label"] = 0
    seq = build_sequences(cfg, "msr", "m1", af)
    assert np.array_equal(decode_tokens(seq["tokens"]), tokens_fn(cfg, tr)(seq))


@pytest.fixture
def seq_setup(cfg, tmp_path):
    make_processed_trace(cfg, "msr", "m1", n=8000, duration_s=40.0, seed=2)
    models = make_models(tmp_path / "snapshot", with_seq=True)
    pull_models(cfg, from_dir=models)
    return cfg, load_trace(cfg, "msr", "m1"), models


def test_bundle_uses_the_transformer_and_needs_tokens(seq_setup) -> None:
    cfg, tr, models = seq_setup
    client = HubLocalClient(cfg)
    assert client.needs_tokens and client.spec().extra["classifier"] == "seq"
    assert client.components == {"seq": True, "rf": True, "vae": True, "mlp": True}
    af = extract_actor_features(cfg, tr).head(300)
    proba = client.classify_matrix(af[list(fs.ACTOR_FEATURES)].to_numpy(), tokens_fn(cfg, tr)(af))
    assert proba.shape == (300, 5) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    with pytest.raises(ValueError, match="tokens"):
        client.infer_cycle(0, None, [ActorFeatures(1, np.ones(12))])
    one = client.infer_cycle(0, None, [ActorFeatures(1, np.ones(12), tokens_fn(cfg, tr)(af)[0])])
    assert np.allclose(one.actors[0].probabilities, proba[0], atol=1e-5)

    rf = HubLocalClient(cfg, classifier="rf")
    assert not rf.needs_tokens and rf.spec().extra["classifier"] == "rf"
    assert rf.infer_cycle(0, None, [ActorFeatures(1, np.ones(12))]).actors[0].cls in range(5)
    with pytest.raises(InferenceUnavailable):
        HubLocalClient(model_dir=make_models(models.parent / "rf_only"), classifier="seq").infer_cycle(0, None, [])


def test_pipeline_runs_with_the_transformer_and_the_rf_ablation(seq_setup) -> None:
    cfg, tr, _ = seq_setup
    client = HubLocalClient(cfg)
    tags = reference_class_tags(cfg, tr, client)
    assert len(tags) == len(tr.events) and (tags >= 0).mean() > 0.5
    full = run_critiq(tr, cfg, client, policy="critiq", eval_classes=tags, max_cycles=40)
    assert full.requests["total_us"].notna().all() and len(full.cycles) > 0
    assert full.meta["scheduler"] == "mq_deadline"
    with pytest.raises(ValueError, match="classifier='rf'"):
        run_critiq(tr, cfg, client, ablation="rf_classifier", max_cycles=5)
    abl = run_critiq(tr, cfg, HubLocalClient(cfg, classifier="rf"), ablation="rf_classifier", max_cycles=40)
    assert len(abl.cycles) > 0


@pytest.mark.parametrize("space", ["seq"], indirect=True)
def test_space_serves_the_transformer(space) -> None:
    client, models = space
    assert client.get("/health").json()["components"]["seq"] is True
    spec = client.get("/v1/spec").json()
    assert spec["classifier"] == "seq" and spec["tokens"] == fs.token_spec()
    feats = [0.1] * 12
    rows = [[0, 3, 1, 2]] * 10
    ok = client.post("/v1/classify", json={"actors": [{"actor_id": 3, "features": feats, "tokens": rows}]})
    assert ok.status_code == 200 and len(ok.json()["actors"][0]["probabilities"]) == 5
    assert client.post("/v1/classify", json={"actors": [{"actor_id": 3, "features": feats}]}).status_code == 422
    too_long = [[0, 3, 1, 2]] * (fs.SEQ_LEN + 1)
    bad_id = [[0, 99, 1, 2]]
    for tokens in (too_long, bad_id, [[0, 3, 1]]):
        r = client.post("/v1/classify", json={"actors": [{"actor_id": 3, "features": feats, "tokens": tokens}]})
        assert r.status_code == 422

    remote = RemoteClient("http://testserver", session=client)
    local = HubLocalClient(model_dir=models, revision="local:models")
    rng = np.random.default_rng(1)
    for cycle in range(20):
        acts = []
        for i in range(int(rng.integers(1, 5))):
            t = np.tile(PAD, (fs.SEQ_LEN, 1))
            n = int(rng.integers(8, fs.SEQ_LEN + 1))
            t[fs.SEQ_LEN - n:] = np.stack([rng.integers(0, v, n) for v in fs.TOKEN_VOCAB], axis=1)
            acts.append(ActorFeatures(i, rng.random(12), t))
        stats = rng.random(60)
        r, h = remote.infer_cycle(cycle, stats, acts), local.infer_cycle(cycle, stats, acts)
        assert [a.cls for a in r.actors] == [a.cls for a in h.actors]
        assert [a.priority for a in r.actors] == [a.priority for a in h.actors]
        assert np.allclose([a.probabilities for a in r.actors], [a.probabilities for a in h.actors], atol=1e-5)
