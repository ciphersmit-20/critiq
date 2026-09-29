"""FIU process → class labels (spec Section 10.1).

Workflow:

1. ``critiq labels dump-fiu-processes`` writes
   ``data/labels/fiu_process_candidates.csv``: every FIU process name with its
   request count, bytes, cumulative request share, read ratio, mean size,
   small-write share, a ``suggested_class`` from the behaviour rules and a
   one-line reason. It also writes ``fiu_process_map_TEMPLATE.csv`` listing the
   processes needed to reach the coverage target, with an empty class column.
2. **The team** fills ``data/labels/fiu_process_map.csv`` (``proc_name,class``;
   class as a name such as ``latency_critical`` or an id 0–4) so that mapped
   processes cover at least ``labeling.fiu_map_min_coverage`` of FIU requests.
   This code never fills it.
3. :func:`label_actor_features` joins the map onto FIU actor features for the
   Random Forest (unmapped processes get label -1 and are not used for training).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import ACTOR_FEATURES, CLASSES
from critiq.labeling.behavior_rules import explain
from critiq.traces import list_traces, load_trace

logger = logging.getLogger(__name__)

CANDIDATES = "fiu_process_candidates.csv"
MAP = "fiu_process_map.csv"
TEMPLATE = "fiu_process_map_TEMPLATE.csv"


class ProcessMapError(RuntimeError):
    """The FIU process map is missing, malformed or does not cover enough requests."""


def proc_from_actor_key(key: str) -> str:
    """``pid:1234:httpd`` → ``httpd`` (process names may contain ':')."""
    parts = str(key).split(":", 2)
    return parts[2] if len(parts) == 3 else str(key)


def _event_aggregates(cfg: Config, small_write: int) -> pd.DataFrame:
    parts = []
    for name in list_traces(cfg, "fiu"):
        ev = load_trace(cfg, "fiu", name, columns=["proc_name", "op", "size_bytes"]).events
        ev = ev.assign(
            reads=(ev["op"] == 0).astype(np.int64),
            small_w=((ev["op"] == 1) & (ev["size_bytes"] <= small_write)).astype(np.int64),
            size=ev["size_bytes"].astype(np.int64),
        )
        parts.append(ev.groupby("proc_name").agg(
            requests=("op", "size"), bytes=("size", "sum"), reads=("reads", "sum"), small_w=("small_w", "sum")))
    if not parts:
        raise FileNotFoundError("no parsed FIU traces; run `critiq parse --dataset fiu` first")
    agg = pd.concat(parts).groupby(level=0).sum()
    agg["read_ratio"] = agg["reads"] / agg["requests"]
    agg["mean_size_bytes"] = agg["bytes"] / agg["requests"]
    agg["small_write_share"] = agg["small_w"] / agg["requests"]
    return agg.drop(columns=["reads", "small_w"])


def _behaviour_medians(cfg: Config) -> pd.DataFrame | None:
    d = cfg.resolve_path("features") / "fiu"
    files = sorted(d.glob("*_actor.parquet")) if d.is_dir() else []
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f, columns=["actor_key", *ACTOR_FEATURES]) for f in files], ignore_index=True)
    df["proc_name"] = df["actor_key"].map(proc_from_actor_key)
    return df.groupby("proc_name")[list(ACTOR_FEATURES)].median()


def dump_candidates(cfg: Config) -> Path:
    """Write the candidate table and a blank map template; returns the candidate path."""
    agg = _event_aggregates(cfg, int(cfg.features.small_write_bytes))
    agg = agg.sort_values(["requests", "bytes"], ascending=False, kind="stable")
    agg["cumulative_share"] = agg["requests"].cumsum() / agg["requests"].sum()
    beh = _behaviour_medians(cfg)
    rules = cfg.labeling.behavior_rules
    suggested, reasons = [], []
    for proc in agg.index:
        if beh is not None and proc in beh.index:
            cls, why = explain(beh.loc[proc], rules)
            suggested.append(CLASSES[cls] if cls >= 0 else "")
            reasons.append(why)
        else:
            suggested.append("")
            reasons.append("no actor-feature rows (process never reached the per-actor request minimum)")
    agg["suggested_class"] = suggested
    agg["reason"] = reasons
    out_dir = cfg.resolve_path("labels")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = agg.reset_index().rename(columns={"index": "proc_name"})
    cols = ["proc_name", "requests", "bytes", "cumulative_share", "read_ratio", "mean_size_bytes",
            "small_write_share", "suggested_class", "reason"]
    out[cols].to_csv(out_dir / CANDIDATES, index=False, lineterminator="\n")
    need = int(np.searchsorted(out["cumulative_share"].to_numpy(), cfg.labeling.fiu_map_min_coverage) + 1)
    pd.DataFrame({"proc_name": out["proc_name"].iloc[:need], "class": ""}).to_csv(
        out_dir / TEMPLATE, index=False, lineterminator="\n")
    logger.info("wrote %s (%d processes; %d needed for %.0f%% coverage)",
                out_dir / CANDIDATES, len(out), need, 100 * cfg.labeling.fiu_map_min_coverage)
    return out_dir / CANDIDATES


def _parse_class(value: object) -> int:
    s = str(value).strip()
    if s.isdigit() and 0 <= int(s) < len(CLASSES):
        return int(s)
    if s in CLASSES:
        return CLASSES.index(s)
    raise ProcessMapError(f"unknown class {value!r}; use one of {list(CLASSES)} or 0-4")


def load_process_map(cfg: Config, check_coverage: bool = True) -> dict[str, int]:
    """Read and validate ``fiu_process_map.csv``.

    Raises:
        ProcessMapError: file missing, bad classes, duplicates, or coverage below target.
    """
    d = cfg.resolve_path("labels")
    path = d / MAP
    if not path.is_file():
        raise ProcessMapError(
            f"{path} not found. Run `critiq labels dump-fiu-processes`, then have the team copy "
            f"{TEMPLATE} to {MAP} and fill the class column (see {CANDIDATES} for suggestions)."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns[:2]) != ["proc_name", "class"]:
        raise ProcessMapError(f"{path} must have columns proc_name,class")
    df = df[df["class"].str.strip() != ""]
    if df["proc_name"].duplicated().any():
        dups = sorted(df.loc[df["proc_name"].duplicated(), "proc_name"])
        raise ProcessMapError(f"duplicate processes in {path}: {dups}")
    mapping = {str(p): _parse_class(c) for p, c in zip(df["proc_name"], df["class"], strict=True)}
    if check_coverage:
        cand = d / CANDIDATES
        if not cand.is_file():
            raise ProcessMapError(f"{cand} missing; run `critiq labels dump-fiu-processes` first")
        c = pd.read_csv(cand, keep_default_na=False)
        share = float(c.loc[c["proc_name"].isin(mapping), "requests"].sum() / c["requests"].sum())
        target = float(cfg.labeling.fiu_map_min_coverage)
        if share < target:
            raise ProcessMapError(f"process map covers {share:.1%} of FIU requests; need {target:.0%}")
        logger.info("FIU process map: %d processes, %.1f%% of requests", len(mapping), 100 * share)
    return mapping


def label_actor_features(df: pd.DataFrame, mapping: dict[str, int]) -> pd.DataFrame:
    """Add ``proc_name`` and ``label`` (class id, -1 if unmapped) to FIU actor features."""
    out = df.copy()
    out["proc_name"] = out["actor_key"].map(proc_from_actor_key)
    out["label"] = out["proc_name"].map(mapping).fillna(-1).astype(np.int8)
    return out
