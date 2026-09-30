"""Evaluation metrics shared by the dashboard and ``research/calculations``.

All functions take the request-level table of a run (``RunResult.requests``)
and use ``eval_cls`` — the reference class tags that are identical across the
schedulers being compared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from critiq.inference.contract import CLASSES


def class_name(c: int) -> str:
    return CLASSES[int(c)] if 0 <= int(c) < len(CLASSES) else "unclassified"


def per_class_percentiles(req: pd.DataFrame, percentiles: list[int] | tuple[int, ...] = (50, 95, 99)) -> pd.DataFrame:
    """Latency percentiles (ms) per evaluation class plus an ``all`` row."""
    lat = req["total_us"].to_numpy(np.float64) / 1000.0
    cls = req["eval_cls"].to_numpy()
    rows = []
    groups = [("all", np.isfinite(lat))] + [(class_name(c), (cls == c) & np.isfinite(lat))
                                            for c in sorted(set(cls.tolist()))]
    for name, m in groups:
        row = {"class": name, "n": int(m.sum())}
        for p in percentiles:
            row[f"p{p}_ms"] = float(np.percentile(lat[m], p)) if m.any() else float("nan")
        row["mean_ms"] = float(lat[m].mean()) if m.any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def latency_cdf(req: pd.DataFrame, cls: int | None = 0, points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """(latency ms, cumulative fraction) for one class (``None`` = all requests)."""
    lat = req["total_us"].to_numpy(np.float64) / 1000.0
    if cls is not None:
        lat = lat[req["eval_cls"].to_numpy() == cls]
    lat = np.sort(lat[np.isfinite(lat)])
    if not len(lat):
        return np.empty(0), np.empty(0)
    q = np.linspace(0, 1, min(points, len(lat)))
    return np.quantile(lat, q), q


def throughput(req: pd.DataFrame) -> dict[str, float]:
    """MB/s and IOPS over the span from first arrival to last completion."""
    if req.empty:
        return {"mb_s": float("nan"), "iops": float("nan")}
    span_s = max((float(np.nanmax(req["finish_us"])) - float(req["ts_us"].min())) / 1e6, 1e-9)
    return {"mb_s": float(req["size_bytes"].sum()) / 1e6 / span_s, "iops": len(req) / span_s}


def jain_index(values: np.ndarray | list[float]) -> float:
    """Jain's fairness index (1 = perfectly fair)."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x) or (x**2).sum() == 0:
        return float("nan")
    return float(x.sum() ** 2 / (len(x) * (x**2).sum()))


def fairness(req: pd.DataFrame) -> float:
    """Jain's index over per-actor slowdown-normalised service: bytes / total time in system."""
    g = req.groupby("actor_id").agg(bytes=("size_bytes", "sum"), time=("total_us", "sum"))
    return jain_index((g["bytes"] / g["time"].clip(lower=1.0)).to_numpy())


def max_wait_by_class(req: pd.DataFrame) -> pd.DataFrame:
    w = req.assign(wait_ms=req["wait_us"] / 1000.0, cls=req["eval_cls"].map(class_name))
    return w.groupby("cls")["wait_ms"].max().rename("max_wait_ms").reset_index()


def summary_row(req: pd.DataFrame, percentiles: list[int] | tuple[int, ...] = (50, 95, 99)) -> dict[str, float]:
    """Flat metrics for one run: per-class P99 + throughput + fairness."""
    out: dict[str, float] = {}
    pc = per_class_percentiles(req, percentiles).set_index("class")
    for cls, row in pc.iterrows():
        for p in percentiles:
            out[f"{cls}_p{p}_ms"] = float(row[f"p{p}_ms"])
    out.update(throughput(req))
    out["jain"] = fairness(req)
    return out
