"""Phase 7 orchestration: everything that needs the trained Tier-2 classifier.

For every trace with Phase 4 actor features:

1. batch-classify the actor table with the pulled classifier + stabilizer
   → ``data/features/<ds>/<trace>_classes.parquet``;
2. replay with ``sim.scheduler`` at default priorities, tagging requests with
   class-at-arrival → 60 system statistics with class mix + VAE aux target
   → ``<trace>_system.parquet``;

then, for FIU and MSR, build counterfactual priority labels
(``data/labels/priority_labels.parquet``). Every output records the classifier
revision. Work already done for the same classifier revision and config is
kept, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import logging

import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from critiq.config import Config
from critiq.inference.hub_local import HubLocalClient
from critiq.labeling.priority_labels import NUMERIC_COLUMNS, build_priority_labels
from critiq.schema import DATASETS
from critiq.tier1_observer.observer import extract_system_stats, tokens_fn
from critiq.tier2_classifier.classifier import classify_actor_table
from critiq.traces import load_trace

logger = logging.getLogger(__name__)

LABEL_DATASETS = ("fiu", "msr")
# Config sections the class tables and system statistics depend on (a change elsewhere keeps them).
STAGE2_SECTIONS = ("cycle_ms", "features", "classes", "split", "stabilizer", "sim", "devices")


def _stamp(path, column: str = "clf_revision") -> set[str]:  # noqa: ANN001
    """Distinct values of ``column`` in a Parquet file (empty set if unreadable)."""
    try:
        return set(pq.read_table(path, columns=[column])[column].to_pandas().astype(str).unique())
    except Exception:  # noqa: BLE001 - missing or half-written file: redo it
        return set()


def process_trace(cfg: Config, dataset: str, name: str, max_cycles: int | None = None,
                  client: HubLocalClient | None = None) -> tuple[str, str, int, int]:
    """Steps 1–2 for one trace; returns ``(classes path, system path, class rows, system rows)``."""
    client = client or HubLocalClient(cfg)
    d = cfg.resolve_path("features") / dataset
    actor_path, classes_path, system_path = (d / f"{name}_{k}.parquet" for k in ("actor", "classes", "system"))
    tag = f"{client.revision}|{cfg.hash_of(*STAGE2_SECTIONS)}|{max_cycles}"
    n_actor = pq.ParquetFile(actor_path).metadata.num_rows
    classes_ok = classes_path.is_file() and _stamp(classes_path, "stage2_tag") == {tag} \
        and pq.ParquetFile(classes_path).metadata.num_rows == n_actor
    system_ok = classes_ok and system_path.is_file() and _stamp(system_path, "stage2_tag") == {tag}
    if system_ok:
        logger.info("%s/%s: class table and system statistics up to date", dataset, name)
        return (str(classes_path), str(system_path), n_actor, pq.ParquetFile(system_path).metadata.num_rows)

    tr = load_trace(cfg, dataset, name, columns=NUMERIC_COLUMNS)
    if classes_ok:
        classes = pd.read_parquet(classes_path)
    else:
        actor = pd.read_parquet(actor_path)
        tok = tokens_fn(cfg, tr) if client.needs_tokens else None
        classes = classify_actor_table(cfg, client.classify_matrix, actor, tok)
        del tok, actor
        classes["clf_revision"] = client.revision
        classes["stage2_tag"] = tag
        classes.to_parquet(classes_path, index=False)
    system = extract_system_stats(cfg, tr, classes[["cycle_idx", "actor_id", "stab_class"]],
                                  client.revision, max_cycles)
    system["stage2_tag"] = tag
    system.to_parquet(system_path, index=False)
    logger.info("%s/%s: %d class rows, %d system rows", dataset, name, len(classes), len(system))
    return str(classes_path), str(system_path), len(classes), len(system)


def build_system_tables(
    cfg: Config, client: HubLocalClient, datasets: tuple[str, ...] = DATASETS, max_cycles: int | None = None,
    n_jobs: int = 1,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Steps 1–2 for every trace; returns ``{(dataset, trace): (classes path, system path)}``."""
    todo = []
    for ds in datasets:
        d = cfg.resolve_path("features") / ds
        for f in sorted(d.glob("*_actor.parquet")) if d.is_dir() else []:
            todo.append((ds, f.name[: -len("_actor.parquet")]))
    if not todo:
        raise FileNotFoundError("no actor features found; run `critiq features` first")
    cap = int(cfg.labeling.get("parallel_traces", 1))  # each worker holds a whole trace plus its request index
    workers = 1 if n_jobs == 1 else max(1, min(cap, len(todo), n_jobs if n_jobs > 0 else cap))
    if workers == 1:
        res = [process_trace(cfg, ds, name, max_cycles, client) for ds, name in todo]
    else:  # each worker loads the pulled models itself
        res = Parallel(n_jobs=workers)(delayed(process_trace)(cfg, ds, name, max_cycles) for ds, name in todo)
    return {key: (r[0], r[1]) for key, r in zip(todo, res, strict=True)}


def prepare_stage2(cfg: Config, client: HubLocalClient, n_jobs: int = -1, max_cycles: int | None = None) -> dict:
    """Run all of Phase 7's local data preparation."""
    if not client.bundle.has_classifier:
        raise RuntimeError("the classifier is required; run `critiq hub pull-models` after notebook 01")
    tables = build_system_tables(cfg, client, max_cycles=max_cycles, n_jobs=n_jobs)
    label_tables = {k: v for k, v in tables.items() if k[0] in LABEL_DATASETS}
    labels = build_priority_labels(cfg, label_tables, client.revision, n_jobs=n_jobs)
    return {"traces": len(tables), "labels": len(labels), "clf_revision": client.revision,
            "classifier": client.bundle.classifier}
