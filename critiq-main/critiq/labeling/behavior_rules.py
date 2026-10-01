"""Transparent threshold rules mapping actor behaviour to a class (spec Section 10.2).

These rules are **never** used as training labels. They serve two purposes:

1. MSR test-only sanity labels plus a per-host report (does the trained RF
   broadly agree with an obvious reading of each host's behaviour?);
2. the ``suggested_class`` hint in the FIU process candidate dump, to help the
   team fill ``fiu_process_map.csv`` by hand.

Rules are checked in this order and the first match wins; when no rule
matches the result is ``-1`` (no class is assumed):

1. system            — few IOPS, dominated by small writes (logging/journaling)
2. latency_critical  — read-heavy, small, random, busy
3. throughput        — sequential, large requests, high bandwidth
4. maintenance       — write-heavy, large requests, low IOPS (backup/cleanup)
5. interactive       — read-leaning, smallish, bursty arrivals

Thresholds live in ``labeling.behavior_rules`` in the config.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from critiq.inference.contract import CLASSES

CLASS_ID = {name: i for i, name in enumerate(CLASSES)}
RULE_ORDER = ("system", "latency_critical", "throughput", "maintenance", "interactive")


def _masks(df: pd.DataFrame, rules: Any) -> dict[str, np.ndarray]:
    r = rules
    return {
        "system": (df["iops"] <= r["system"]["max_iops"])
        & (df["small_write_share"] >= r["system"]["min_small_write_share"]),
        "latency_critical": (df["read_ratio"] >= r["latency_critical"]["min_read_ratio"])
        & (df["mean_size_log2"] <= r["latency_critical"]["max_mean_size_log2"])
        & (df["seq_score"] <= r["latency_critical"]["max_seq_score"])
        & (df["iops"] >= r["latency_critical"]["min_iops"]),
        "throughput": (df["seq_score"] >= r["throughput"]["min_seq_score"])
        & (df["mean_size_log2"] >= r["throughput"]["min_mean_size_log2"])
        & (df["mbps"] >= r["throughput"]["min_mbps"]),
        "maintenance": (df["read_ratio"] <= r["maintenance"]["max_read_ratio"])
        & (df["mean_size_log2"] >= r["maintenance"]["min_mean_size_log2"])
        & (df["iops"] <= r["maintenance"]["max_iops"]),
        "interactive": (df["read_ratio"] >= r["interactive"]["min_read_ratio"])
        & (df["mean_size_log2"] <= r["interactive"]["max_mean_size_log2"])
        & (df["gap_cv"] >= r["interactive"]["min_gap_cv"]),
    }


def apply_rules(df: pd.DataFrame, rules: Any) -> tuple[np.ndarray, np.ndarray]:
    """Rule class (-1 if none) and the rule name that fired ("" if none) per row."""
    masks = _masks(df, rules)
    cls = np.full(len(df), -1, dtype=np.int8)
    reason = np.full(len(df), "", dtype=object)
    for name in reversed(RULE_ORDER):  # earlier rules overwrite later ones
        m = np.asarray(masks[name], dtype=bool)
        cls[m] = CLASS_ID[name]
        reason[m] = name
    return cls, reason


def explain(row: pd.Series | dict[str, float], rules: Any) -> tuple[int, str]:
    """Rule class and a one-line human-readable reason for one aggregated behaviour row."""
    df = pd.DataFrame([dict(row)])
    cls, name = apply_rules(df, rules)
    r = df.iloc[0]
    desc = (
        f"read {r['read_ratio']:.0%}, mean size 2^{r['mean_size_log2']:.1f} B, seq {r['seq_score']:.2f}, "
        f"{r['iops']:.1f} IOPS, {r['mbps']:.2f} MB/s, small writes {r['small_write_share']:.0%}"
    )
    return int(cls[0]), (f"rule '{name[0]}': " if name[0] else "no rule matched: ") + desc


def host_sanity_report(actor_df: pd.DataFrame, rules: Any, clf_class: np.ndarray | None = None) -> pd.DataFrame:
    """Per-host share of cycles in each rule class (and RF agreement if predictions are given)."""
    cls, _ = apply_rules(actor_df, rules)
    df = actor_df[["trace_name", "actor_key"]].copy()
    df["rule_class"] = cls
    if clf_class is not None:
        df["clf_class"] = clf_class
    rows = []
    for (trace, key), g in df.groupby(["trace_name", "actor_key"], sort=True):
        row: dict[str, Any] = {"trace": trace, "host": key, "cycles": len(g)}
        for i, name in enumerate(CLASSES):
            row[f"rule_{name}"] = float((g["rule_class"] == i).mean())
        row["rule_none"] = float((g["rule_class"] == -1).mean())
        if clf_class is not None:
            labelled = g["rule_class"] >= 0
            row["rf_agreement"] = float((g.loc[labelled, "clf_class"] == g.loc[labelled, "rule_class"]).mean()) \
                if labelled.any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)
