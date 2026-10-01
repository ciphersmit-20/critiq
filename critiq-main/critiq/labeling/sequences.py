"""Training sequences for the Trace Transformer (Tier 2 classifier).

For a labelled actor-feature table of one trace, sample at most
``labeling.rows_per_actor_per_day`` rows per actor per day (seeded) and attach
each row's request-token sequence — exactly what the classifier will read at
runtime for that actor and cycle (see :mod:`critiq.tier1_observer.tokens`).
The row's 12 actor features are kept too (the Random Forest baseline trains on them).

Rows without a class label (``label == -1``) are kept: the generative
pre-training (next-request prediction) needs no labels.

Tokens are stored as ``SEQ_LEN * 4`` raw bytes per row (``int8``, row-major);
:func:`decode_tokens` turns the column back into an array.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import feature_spec as fs
from critiq.labeling.priority_labels import NUMERIC_COLUMNS
from critiq.tier1_observer.observer import tokens_fn
from critiq.traces import load_trace

KEEP = ["dataset", "trace_name", "actor_id", "actor_key", "cycle_idx", "t_end_us", "split", "is_holdout",
        "label", "rule_class", *fs.ACTOR_FEATURES]
DAY_US = 86_400_000_000


def sample_rows(cfg: Config, df: pd.DataFrame, trace_name: str) -> pd.DataFrame:
    """At most ``rows_per_actor_per_day`` rows per (actor, day), chosen with the config seed."""
    cap = int(cfg.labeling.rows_per_actor_per_day)
    seed = int(cfg.seed) + int(hashlib.sha256(trace_name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    shuffled = df.iloc[rng.permutation(len(df))]
    day = shuffled["t_end_us"] // DAY_US
    keep = shuffled.groupby([shuffled["actor_id"], day]).cumcount() < cap
    return shuffled[keep].sort_values(["cycle_idx", "actor_id"], kind="stable").reset_index(drop=True)


def build_sequences(cfg: Config, dataset: str, name: str, labelled: pd.DataFrame) -> pd.DataFrame:
    """Sampled rows of ``labelled`` (one trace's actor table with ``label``) plus a ``tokens`` column."""
    rows = sample_rows(cfg, labelled, name)
    out = rows[[c for c in KEEP if c in rows.columns]].copy()
    if not len(rows):
        out["tokens"] = pd.Series([], dtype=object)
        return out
    tr = load_trace(cfg, dataset, name, columns=NUMERIC_COLUMNS)
    tok = tokens_fn(cfg, tr)(rows)
    out["tokens"] = [t.tobytes() for t in tok.reshape(len(tok), -1)]
    return out


def decode_tokens(column: pd.Series) -> np.ndarray:
    """``(rows, SEQ_LEN, 4)`` int8 array from a ``tokens`` column."""
    flat = np.frombuffer(b"".join(column.tolist()), dtype=np.int8)
    return flat.reshape(len(column), fs.SEQ_LEN, len(fs.TOKEN_FIELDS))
