"""Test-only builders: synthetic processed traces and tiny model snapshots.

Nothing here is ever used for results; it only exercises the code paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference._vendor.critiq_models import io as mio
from critiq.inference._vendor.critiq_models.architectures import BetaVAE, PolicyMLP, seed_everything
from critiq.inference.contract import ACTOR_FEATURES, SYSTEM_STATS


def make_processed_trace(
    cfg: Config, dataset: str, name: str, n: int = 6000, duration_s: float = 30.0, n_actors: int = 5,
    seed: int = 0, procs: list[str] | None = None,
) -> None:
    """Write ``data/processed/<dataset>/<name>.{parquet,_actor_map.csv,_meta.json}``."""
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(0, int(duration_s * 1e6), n))
    actor = rng.integers(0, n_actors, n).astype(np.int32)
    # give actors distinct behaviour: even = small random reads, odd = large sequential writes
    op = np.where(actor % 2 == 0, rng.random(n) < 0.1, rng.random(n) < 0.9).astype(np.int8)
    size = np.where(actor % 2 == 0, 4096, 131072).astype(np.int32)
    offset = np.zeros(n, np.int64)
    for a in range(n_actors):
        m = actor == a
        if a % 2:
            offset[m] = a * (1 << 32) + np.cumsum(size[m]) - size[m]
        else:
            offset[m] = rng.integers(0, 1 << 22, m.sum()) * 4096
    procs = procs or [f"proc{a}" for a in range(n_actors)]
    keys = [f"pid:{100 + a}:{procs[a]}" if dataset == "fiu" else f"host{a}_0" for a in range(n_actors)]
    d = cfg.resolve_path("processed") / dataset
    d.mkdir(parents=True, exist_ok=True)
    ev = pd.DataFrame({
        "ts_us": ts, "actor_id": actor, "actor_key": [keys[a] for a in actor], "op": op,
        "offset_bytes": offset, "size_bytes": size,
        "proc_name": [procs[a] if dataset == "fiu" else "" for a in actor],
        "resp_us": np.float32(np.nan), "dataset": dataset, "trace_name": name,
    })
    ev.to_parquet(d / f"{name}.parquet", index=False)
    pd.DataFrame({"actor_id": range(n_actors), "actor_key": keys,
                  "proc_name": procs if dataset == "fiu" else [""] * n_actors}).to_csv(
        d / f"{name}_actor_map.csv", index=False)
    meta = {"dataset": dataset, "trace_name": name, "duration_s": float(ts[-1]) / 1e6,
            "timestamp_epoch": "unknown", "base_ts_us_abs": 0}
    (d / f"{name}_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def make_models(root: Path, seed: int = 0, with_vae: bool = True, with_mlp: bool = True,
                with_seq: bool = False) -> Path:
    """Tiny RF (fit on synthetic rows) + untrained VAE/MLP saved in model-repo layout.

    ``with_seq`` adds an untrained Trace Transformer (``seq/``), which then becomes the classifier.
    """
    from sklearn.ensemble import RandomForestClassifier

    seed_everything(seed)
    rng = np.random.default_rng(seed)
    X = rng.random((500, len(ACTOR_FEATURES))) * [1, 17, 2, 1, 1e5, 3, 500, 50, 1, 1, 10, 1]
    y = (X[:, 0] > 0.5).astype(int) * 2 + (X[:, 3] > 0.5).astype(int)
    rf = RandomForestClassifier(n_estimators=10, max_depth=4, random_state=seed).fit(X, y)
    mio.save_rf(rf, root / "rf", {"feature_order": list(ACTOR_FEATURES), "classes": [0, 1, 2, 3, 4]})
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, rf.predict(X)), 1)
    mio.save_json({"macro_f1": 0.5, "latency_critical_recall": 0.5, "confusion_matrix": cm.tolist(),
                   "feature_importance": dict(zip(ACTOR_FEATURES, rf.feature_importances_.tolist(), strict=True)),
                   "targets": {"macro_f1": 0.85, "latency_critical_recall": 0.9},
                   "targets_missed": ["macro_f1", "latency_critical_recall"]}, root / "rf" / "metrics.json")
    if with_seq:
        from critiq.inference._vendor.critiq_models.architectures import TraceTransformer
        from critiq.inference.contract import feature_spec as fs

        mio.save_torch(TraceTransformer(d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0), root / "seq",
                       {"seq_len": fs.SEQ_LEN, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32,
                        "dropout": 0.0, "vocab": list(fs.TOKEN_VOCAB), "tokens": fs.token_spec()})
    if with_vae:
        for sub in ("vae", "vae_plain"):
            vae = BetaVAE()
            mio.save_torch(vae, root / sub, {"input_dim": 60, "latent_dim": 32})
            mio.save_scaler(np.zeros(len(SYSTEM_STATS)), np.ones(len(SYSTEM_STATS)), root / sub / "scaler.json")
            mio.save_kmeans(rng.normal(size=(8, 32)) * 0.1, np.stack([np.eye(32)] * 8), root / sub / "kmeans.json")
            mio.save_json({"recon_error": 1e9, "mahalanobis": 1e9}, root / sub / "ood_thresholds.json")
    if with_mlp:
        mio.save_torch(PolicyMLP(), root / "mlp", {"input_dim": 38, "n_out": 4})
    return root


MSR_PATTERNS: dict[str, dict] = {
    # read share, request size, sequential?, mean IOPS
    "lc": {"read": 0.9, "size": 4096, "seq": False, "iops": 100},
    "tp": {"read": 0.8, "size": 262144, "seq": True, "iops": 40},
    "sys": {"read": 0.05, "size": 4096, "seq": True, "iops": 10},
    "maint": {"read": 0.1, "size": 131072, "seq": False, "iops": 25},
}


def write_raw_msr(path: Path, host: str, disk: int, pattern: str, duration_s: float = 120.0, seed: int = 0) -> Path:
    """A synthetic MSR-format CSV (FILETIME ticks, 100 ns response times) for pipeline tests."""
    from critiq.sim.device import HDDModel

    p = MSR_PATTERNS[pattern]
    rng = np.random.default_rng(seed)
    n = int(p["iops"] * duration_s)
    gaps = rng.exponential(1e7 / p["iops"], n)                 # 100 ns ticks
    ts = 128166372000000000 + np.cumsum(gaps).astype(np.int64)
    size = np.full(n, p["size"], np.int64)
    if p["seq"]:
        off = (1 << 30) * disk + np.cumsum(size) - size
    else:
        off = rng.integers(0, 1 << 26, n) * 4096
    hdd = HDDModel(span_bytes=1 << 38)
    resp = np.array([hdd.service_us(0, int(o), int(s)) for o, s in zip(off, size, strict=True)]) * 10
    ops = np.where(rng.random(n) < p["read"], "Read", "Write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for t, o, s, op, r in zip(ts, off, size, ops, resp, strict=True):
            fh.write(f"{t},{host},{disk},{op},{o},{s},{int(r)}\n")
    return path


# The default config describes the real MSR run (shared devices, a named hold-out device).
# Tests build small synthetic traces instead, so they switch back to "every trace is its own
# device" unless they test shared devices on purpose.
PER_VOLUME: dict = {"devices": None, "split": {"holdout_traces": {"msr": "auto"}}}


def per_volume(overrides: dict | None = None) -> dict:
    """``PER_VOLUME`` merged with a test's own config overrides."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PER_VOLUME.items()}
    for k, v in (overrides or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
