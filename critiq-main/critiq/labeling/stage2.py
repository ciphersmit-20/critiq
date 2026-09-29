"""Phase 7 orchestration: everything that needs the trained RF.

For every trace with Phase 4 actor features:

1. batch-classify the actor table with the pulled RF + stabilizer
   → ``data/features/<ds>/<trace>_classes.parquet``;
2. replay with ``noop`` tagging requests with class-at-arrival → 60 system
   statistics with class mix + VAE aux target → ``<trace>_system.parquet``;

then, for FIU and MSR, build counterfactual priority labels
(``data/labels/priority_labels.parquet``). Every output records the RF revision.
"""

from __future__ import annotations

import logging

import pandas as pd

from critiq.config import Config
from critiq.inference.hub_local import HubLocalClient
from critiq.labeling.priority_labels import build_priority_labels
from critiq.schema import DATASETS
from critiq.tier1_observer.observer import extract_system_stats
from critiq.tier2_classifier.classifier import classify_actor_table
from critiq.traces import load_trace

logger = logging.getLogger(__name__)

LABEL_DATASETS = ("fiu", "msr")


def build_system_tables(
    cfg: Config, client: HubLocalClient, datasets: tuple[str, ...] = DATASETS, max_cycles: int | None = None
) -> dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]:
    """Steps 1–2 for every trace; returns ``{(dataset, trace): (classes, system)}``."""
    tables = {}
    for ds in datasets:
        d = cfg.resolve_path("features") / ds
        for f in sorted(d.glob("*_actor.parquet")) if d.is_dir() else []:
            name = f.name[: -len("_actor.parquet")]
            actor = pd.read_parquet(f)
            classes = classify_actor_table(cfg, client.classify_matrix, actor)
            classes["rf_revision"] = client.revision
            classes.to_parquet(d / f"{name}_classes.parquet", index=False)
            tr = load_trace(cfg, ds, name)
            system = extract_system_stats(cfg, tr, classes[["cycle_idx", "actor_id", "stab_class"]],
                                          client.revision, max_cycles)
            system.to_parquet(d / f"{name}_system.parquet", index=False)
            logger.info("%s/%s: %d class rows, %d system rows", ds, name, len(classes), len(system))
            tables[(ds, name)] = (classes, system)
    if not tables:
        raise FileNotFoundError("no actor features found; run `critiq features` first")
    return tables


def prepare_stage2(cfg: Config, client: HubLocalClient, n_jobs: int = -1, max_cycles: int | None = None) -> dict:
    """Run all of Phase 7's local data preparation."""
    if not client.components.get("rf"):
        raise RuntimeError("the RF is required; run `critiq hub pull-models` after notebook 01")
    tables = build_system_tables(cfg, client, max_cycles=max_cycles)
    label_tables = {k: v for k, v in tables.items() if k[0] in LABEL_DATASETS}
    labels = build_priority_labels(cfg, label_tables, client.revision, n_jobs=n_jobs)
    return {"traces": len(tables), "labels": len(labels), "rf_revision": client.revision}
