"""Loading parsed traces and slicing them by time or by train/val/test split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from critiq.config import Config


class TraceNotFound(FileNotFoundError):
    """Raised when a processed trace is missing (run ``critiq parse`` first)."""


@dataclass
class Trace:
    """One parsed trace (possibly a time slice of it)."""

    dataset: str
    name: str
    events: pd.DataFrame
    actor_map: pd.DataFrame
    meta: dict[str, Any]

    @property
    def n_actors(self) -> int:
        return len(self.actor_map)

    @property
    def span_bytes(self) -> int:
        if self.events.empty:
            return 1
        return int((self.events["offset_bytes"] + self.events["size_bytes"]).max())

    @property
    def duration_us(self) -> int:
        return int(self.meta.get("duration_s", 0) * 1e6)

    @property
    def spindles(self) -> int:
        """Disks in the simulated array this trace runs on (1 unless a shared device set it)."""
        return int(self.meta.get("spindles", 1))


def devices_enabled(cfg: Config, dataset: str) -> bool:
    """``devices.<dataset>`` lists shared devices: several parsed volumes replayed on one disk array."""
    return bool((cfg.get("devices") or {}).get(dataset))


def processed_dir(cfg: Config, dataset: str, volumes: bool = False) -> Path:
    """Where traces live: the parsed volumes, or the shared devices built from them.

    Everything after parsing and calibration works on shared devices when
    ``devices.<dataset>`` is configured (see :mod:`critiq.devices`); ``volumes=True``
    always gives the per-file parser output.
    """
    if not volumes and devices_enabled(cfg, dataset):
        return cfg.resolve_path("processed").parent / "devices" / dataset
    return cfg.resolve_path("processed") / dataset


def list_traces(cfg: Config, dataset: str, volumes: bool = False) -> list[str]:
    """Names of the traces of ``dataset`` (shared devices if configured, else parsed volumes)."""
    d = processed_dir(cfg, dataset, volumes)
    return sorted(p.stem for p in d.glob("*.parquet")) if d.is_dir() else []


def load_trace(
    cfg: Config,
    dataset: str,
    name: str,
    t0_us: int | None = None,
    t1_us: int | None = None,
    columns: list[str] | None = None,
    volumes: bool = False,
) -> Trace:
    """Load ``[t0_us, t1_us)`` of a trace (bounded memory via Parquet filters).

    Text columns come back as pandas categoricals: a week-long trace has tens of
    millions of rows and one Python string per row would not fit in memory.
    """
    d = processed_dir(cfg, dataset, volumes)
    path = d / f"{name}.parquet"
    if not path.is_file():
        raise TraceNotFound(f"{path} not found; run `critiq parse --dataset {dataset}` first")
    ds = pads.dataset(path, format="parquet")
    filt = None
    if t0_us is not None:
        filt = pads.field("ts_us") >= t0_us
    if t1_us is not None:
        f2 = pads.field("ts_us") < t1_us
        filt = f2 if filt is None else (filt & f2)
    table = ds.to_table(filter=filt, columns=columns)
    text = [c for c in ("actor_key", "proc_name", "dataset", "trace_name") if c in table.column_names]
    events = table.to_pandas(categories=text)
    meta = json.loads((d / f"{name}_meta.json").read_text(encoding="utf-8"))
    amap = pd.read_csv(d / f"{name}_actor_map.csv", keep_default_na=False)
    return Trace(dataset, name, events.reset_index(drop=True), amap, meta)


def holdout_traces(cfg: Config, dataset: str) -> set[str]:
    """Traces of ``dataset`` held out entirely for testing (``split.holdout_traces``).

    ``"auto"`` holds out ``split.holdout_fraction`` of the dataset's parsed traces
    (at least one, only when there are 3 or more), chosen with the config seed.
    """
    spec = cfg.split.get("holdout_traces") or {}
    if dataset not in spec:
        return set()
    value = spec[dataset]
    if value != "auto":
        return {str(v) for v in value}
    names = list_traces(cfg, dataset)
    if len(names) < 3:
        return set()
    k = max(1, int(round(float(cfg.split.get("holdout_fraction", 0.2)) * len(names))))
    rng = np.random.default_rng(int(cfg.seed))
    return {str(n) for n in rng.choice(names, size=k, replace=False)}


def is_holdout(cfg: Config, dataset: str, trace: str | None) -> bool:
    """Whole-trace test-only data: the hold-out dataset, or a held-out trace."""
    return dataset == cfg.split.holdout_dataset or (trace is not None and trace in holdout_traces(cfg, dataset))


def split_bounds_us(
    cfg: Config, duration_us: int, dataset: str, trace: str | None = None
) -> dict[str, tuple[int, int]]:
    """Time-based split boundaries for one trace (never random).

    Hold-out data (``split.holdout_dataset`` or a trace in ``split.holdout_traces``)
    is test-only. Boundaries are aligned to whole cycles.
    """
    cyc = int(cfg.cycle_ms * 1000)
    end = (duration_us // cyc + 1) * cyc
    if is_holdout(cfg, dataset, trace):
        return {"train": (0, 0), "val": (0, 0), "test": (0, end)}
    n_cyc = end // cyc
    a = int(round(n_cyc * cfg.split.train)) * cyc
    b = int(round(n_cyc * (cfg.split.train + cfg.split.val))) * cyc
    return {"train": (0, a), "val": (a, b), "test": (b, end)}


def split_of_cycles(
    cfg: Config, cycle_idx: np.ndarray, duration_us: int, dataset: str, trace: str | None = None
) -> np.ndarray:
    """Split label ("train"/"val"/"test") for each cycle index."""
    cyc = int(cfg.cycle_ms * 1000)
    bounds = split_bounds_us(cfg, duration_us, dataset, trace)
    t = (np.asarray(cycle_idx, dtype=np.int64)) * cyc
    out = np.full(len(t), "test", dtype=object)
    for name in ("train", "val"):
        lo, hi = bounds[name]
        out[(t >= lo) & (t < hi)] = name
    return out
