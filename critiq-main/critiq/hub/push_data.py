"""Push prepared data to the private Hugging Face dataset repo (spec Section 10.6).

* ``--stage 1`` (before any training): actor features for every dataset (FIU rows
  carry the team's class ``label``; MSR rows carry ``rule_class``), the sampled
  request-token ``sequences`` the Trace Transformer trains on, split definitions,
  ``feature_spec.json`` and the FIU process map.
* ``--stage 2`` (after the classifier is on the model repo): system statistics with
  class mix + VAE aux targets, priority labels, and ``stage2.json`` with the
  classifier revision.

Every push stages files under ``data/hub_staging/stage<N>/``, writes a dataset
card (row counts, splits, config hash, date) and uploads the folder. The token
comes from the ``HF_TOKEN`` environment variable or the login saved by
``hf auth login`` (never hard-coded, never logged). ``dry_run`` stages
without uploading.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import feature_spec
from critiq.labeling.behavior_rules import apply_rules
from critiq.labeling.fiu_process_map import MAP, label_actor_features, load_process_map
from critiq.labeling.sequences import build_sequences
from critiq.reporting import write_json
from critiq.schema import DATASETS
from critiq.traces import holdout_traces, list_traces, load_trace, split_bounds_us

logger = logging.getLogger(__name__)

UPLOAD_ATTEMPTS = 4
UPLOAD_RETRY_S = 60


class HubConfigError(RuntimeError):
    """Hugging Face repo ids are placeholders or the token is missing."""


def hf_token() -> str:
    """Token from ``HF_TOKEN`` or the saved ``hf auth login`` (never hard-coded, never logged)."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        from huggingface_hub import get_token

        tok = (get_token() or "").strip()
    if not tok:
        raise HubConfigError("log in with `hf auth login` (a Hugging Face write token) or set HF_TOKEN")
    return tok


def repo_id(cfg: Config, key: str) -> str:
    rid = str(cfg.huggingface[key])
    if "<" in rid or "/" not in rid:
        raise HubConfigError(f"huggingface.{key} is '{rid}'; set your Hugging Face username in configs/default.yaml")
    return rid


def staging_dir(cfg: Config, stage: int) -> Path:
    return cfg.resolve_path("processed").parent / "hub_staging" / f"stage{stage}"


def _card(cfg: Config, stage: int, counts: dict[str, int], extra: str = "") -> str:
    lines = [
        "---", "license: other", "pretty_name: CritiQ v2 prepared data", "tags: [storage, io-scheduling]", "---", "",
        "# CritiQ v2 — prepared data", "",
        f"Stage {stage} push. Config hash `{cfg.hash()}`, generated {dt.date.today().isoformat()}.", "",
        "Splits are **by time** per trace (train/val/test = "
        f"{cfg.split.train:.2f}/{cfg.split.val:.2f}/{cfg.split.test:.2f}); "
        f"`{cfg.split.holdout_dataset}` is test-only.", "",
        "| file group | rows |", "|---|---|",
        *[f"| {k} | {v:,} |" for k, v in sorted(counts.items())], "",
        "Raw traces are not redistributed; they come from SNIA IOTTA (MSR, FIU) and Alibaba's official release.",
        extra,
    ]
    return "\n".join(lines) + "\n"


def _splits(cfg: Config) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds in DATASETS:
        for name in list_traces(cfg, ds):
            meta = load_trace(cfg, ds, name, 0, 1).meta
            out[f"{ds}/{name}"] = {k: list(v) for k, v in
                                   split_bounds_us(cfg, int(meta["duration_s"] * 1e6), ds, name).items()}
    return out


def stage1(cfg: Config) -> tuple[Path, dict[str, int]]:
    """Build the stage-1 folder; requires Phase 4 features (and the team's FIU map when
    ``labeling.label_source`` is ``fiu_process_map``)."""
    out = staging_dir(cfg, 1)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    source = str(cfg.labeling.get("label_source", "fiu_process_map"))
    mapping = load_process_map(cfg) if source == "fiu_process_map" else None
    counts: dict[str, int] = {}
    rules = cfg.labeling.behavior_rules
    train_ds = "fiu" if source == "fiu_process_map" else "msr"
    for ds in DATASETS:
        d = cfg.resolve_path("features") / ds
        files = sorted(d.glob("*_actor.parquet")) if d.is_dir() else []
        for f in files:
            df = pd.read_parquet(f)
            if ds == "fiu" and mapping is not None:
                df = label_actor_features(df, mapping)
            elif ds == "msr":
                df["rule_class"] = apply_rules(df, rules)[0]
                if source == "msr_behavior_rules":
                    df["label"] = df["rule_class"]
            dst = out / "actor_features" / ds / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(dst, index=False)
            counts[f"actor_features/{ds}"] = counts.get(f"actor_features/{ds}", 0) + len(df)
            if ds == train_ds:
                seq = build_sequences(cfg, ds, f.name[: -len("_actor.parquet")], df)
                dst = out / "sequences" / ds / f.name.replace("_actor.parquet", "_sequences.parquet")
                dst.parent.mkdir(parents=True, exist_ok=True)
                seq.to_parquet(dst, index=False)
                counts[f"sequences/{ds}"] = counts.get(f"sequences/{ds}", 0) + len(seq)
    if not counts:
        raise FileNotFoundError("no actor features found; run `critiq features` first")
    write_json(_splits(cfg), out / "splits.json")
    write_json(feature_spec.as_dict(), out / "feature_spec.json")
    write_json({"label_source": source, "train_dataset": train_ds,
                "holdout_traces": {ds: sorted(holdout_traces(cfg, ds)) for ds in DATASETS}},
               out / "label_source.json")
    if mapping is not None:
        shutil.copyfile(cfg.resolve_path("labels") / MAP, out / MAP)
    note = "" if source == "fiu_process_map" else (
        "\n**Labels:** MSR actor-windows labelled by transparent behaviour rules (FIU unavailable).\n")
    (out / "README.md").write_text(_card(cfg, 1, counts, note), encoding="utf-8")
    return out, counts


def _sample_system_rows(df: pd.DataFrame, caps: dict[str, int], n_files: int,
                        rng: np.random.Generator) -> pd.DataFrame:
    """Rows of one system-statistics table to upload.

    The VAE trains on a sample anyway (notebook 02, ``max_rows``), so with
    ``labeling.system_rows_pushed`` set only full-window rows are kept, at most
    ``cap / n_files`` per split (seeded), with the statistics stored as float32.
    Without the setting the whole table is uploaded unchanged.
    """
    if not caps:
        return df
    df = df[df["window_full"]]
    keep = []
    for split, g in df.groupby("split", sort=True):
        cap = max(1, caps.get(str(split), len(g)) // n_files)
        keep.append(g if len(g) <= cap else g.iloc[np.sort(rng.choice(len(g), cap, replace=False))])
    out = pd.concat(keep).sort_values("cycle_idx", kind="stable").reset_index(drop=True) if keep else df
    stats = [c for c in feature_spec.SYSTEM_STATS if c in out.columns]
    out[stats] = out[stats].astype(np.float32)
    return out


def stage2(cfg: Config) -> tuple[Path, dict[str, int]]:
    """Build the stage-2 folder from Phase 7 outputs (system stats, labels)."""
    import json

    out = staging_dir(cfg, 2)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts: dict[str, int] = {}
    revs: set[str] = set()
    files = {ds: sorted((cfg.resolve_path("features") / ds).glob("*_system.parquet")) for ds in DATASETS}
    n_files = max(1, sum(len(v) for v in files.values()))
    caps = {str(k): int(v) for k, v in dict(cfg.labeling.get("system_rows_pushed") or {}).items()}
    rng = np.random.default_rng(int(cfg.seed))
    for ds in DATASETS:
        for f in files[ds]:
            df = pd.read_parquet(f)
            revs.update(df["clf_revision"].astype(str).unique())
            df = _sample_system_rows(df, caps, n_files, rng)
            dst = out / "system_stats" / ds / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(dst, index=False)
            counts[f"system_stats/{ds}"] = counts.get(f"system_stats/{ds}", 0) + len(df)
    labels = cfg.resolve_path("labels") / "priority_labels.parquet"
    if labels.is_file():
        pl = pd.read_parquet(labels)
        revs.update(pl["clf_revision"].astype(str).unique())
        stats = [c for c in feature_spec.SYSTEM_STATS if c in pl.columns]
        pl[stats] = pl[stats].astype(np.float32)
        (out / "priority_labels").mkdir()
        pl.to_parquet(out / "priority_labels" / "priority_labels.parquet", index=False)
        counts["priority_labels"] = len(pl)
        report = cfg.resolve_path("labels") / "priority_label_report.json"
        if report.is_file():
            shutil.copyfile(report, out / "priority_labels" / "report.json")
    if not counts:
        raise FileNotFoundError("no stage-2 data; run `critiq features --system` and `critiq labels priority` first")
    if len(revs) != 1:
        raise RuntimeError(f"stage-2 files were built with different classifier revisions: {sorted(revs)}")
    clf_revision = revs.pop()
    from critiq.hub.pull_models import current_models

    present = (current_models(cfg) or {}).get("components", {})
    classifier = "seq" if present.get("seq") else "rf"
    (out / "stage2.json").write_text(
        json.dumps({"clf_revision": clf_revision, "classifier": classifier}, indent=2) + "\n", encoding="utf-8")
    write_json(feature_spec.as_dict(), out / "feature_spec.json")
    (out / "README.md").write_text(
        _card(cfg, 2, counts, f"\nClassifier (`{classifier}/`) revision used: `{clf_revision}`.\n"), encoding="utf-8")
    return out, counts


def push_data(cfg: Config, stage: int, dry_run: bool = False) -> dict[str, Any]:
    """Stage and (unless ``dry_run``) upload stage ``stage`` to the dataset repo."""
    folder, counts = stage1(cfg) if stage == 1 else stage2(cfg)
    result: dict[str, Any] = {"stage": stage, "folder": str(folder), "counts": counts, "commit": None}
    if dry_run:
        logger.info("dry run: staged %s", folder)
        return result
    from huggingface_hub import HfApi

    rid = repo_id(cfg, "dataset_repo")
    api = HfApi(token=hf_token())
    api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    msg = f"stage {stage} data: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f" (cfg {cfg.hash()})"
    # The full actor tables are large and no notebook needs them (the sampled sequences carry the
    # features of their rows), so they stay local unless labeling.upload_actor_tables is set.
    skip = None if stage != 1 or cfg.labeling.get("upload_actor_tables", False) else ["actor_features/**"]
    info = None
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):  # a slow or flaky uplink should not end an unattended run
        try:
            info = api.upload_folder(folder_path=str(folder), repo_id=rid, repo_type="dataset", commit_message=msg,
                                     ignore_patterns=skip)
            break
        except (OSError, RuntimeError) as e:  # connection errors from the upload backend
            if attempt == UPLOAD_ATTEMPTS:
                raise
            logger.warning("upload attempt %d/%d failed (%s); retrying in %d s", attempt, UPLOAD_ATTEMPTS, e,
                           UPLOAD_RETRY_S)
            time.sleep(UPLOAD_RETRY_S)
    result["commit"] = getattr(info, "oid", None)
    logger.info("pushed stage %d to %s (%s)", stage, rid, result["commit"])
    return result
