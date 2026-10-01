"""Shared devices: several parsed volumes replayed together on one simulated disk array.

A parsed MSR file is one volume with one actor. Replayed alone it never
competes with anything, so there is nothing for an I/O prioritiser to decide.
``devices.<dataset>`` in the config names shared devices and the volumes on
each; this module builds one ordinary trace per device
(``data/devices/<dataset>/<device>.parquet`` + actor map + meta), which every
later stage uses instead of the single volumes.

* Requests keep their **recorded absolute time**, so volumes captured in the
  same week overlap exactly as they did in reality.
* Each volume gets its own byte range on the device (offsets are shifted).
* The array is **sized from the offered load** (``devices.sizing``): the number
  of disks is the smallest that keeps the estimated utilisation of the
  ``load_percentile``-th busiest ``bin_s`` window at or below
  ``target_utilisation``. The device is therefore busy but not permanently
  overloaded; the busiest windows are the ones where scheduling matters. The
  estimate charges every request an average seek, so it is an upper bound.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from critiq.config import Config
from critiq.schema import ACTOR_MAP_COLUMNS, EVENT_SCHEMA, OP_READ
from critiq.traces import processed_dir

logger = logging.getLogger(__name__)

WRITE_ROWS = 2_000_000


def device_specs(cfg: Config, dataset: str) -> dict[str, list[str]]:
    """``{device name: [volume trace names]}`` from ``devices.<dataset>``."""
    spec = (cfg.get("devices") or {}).get(dataset) or {}
    return {str(k): [str(v) for v in vols] for k, vols in dict(spec).items()}


def estimate_spindles(cfg: Config, ts_us: np.ndarray, size: np.ndarray) -> tuple[int, dict[str, float]]:
    """Disks needed for the offered load (see module docstring); also returns the numbers used."""
    sizing = (cfg.get("devices") or {}).get("sizing") or {}
    bin_s = float(sizing.get("bin_s", 600))
    pct = float(sizing.get("load_percentile", 95))
    target = float(sizing.get("target_utilisation", 0.9))
    h = cfg.sim.hdd
    pos_us = ((float(h.seek_ms_min) + float(h.seek_ms_max)) / 2 + float(h.rotational_ms_avg)) * 1000.0
    svc_us = pos_us + size.astype(np.float64) / float(h.transfer_mb_s)  # bytes / (MB/s) = µs
    bins = (ts_us // int(bin_s * 1e6)).astype(np.int64)
    busy = np.bincount(bins, weights=svc_us) / (bin_s * 1e6)  # disks' worth of work per window
    load = float(np.percentile(busy, pct))
    spindles = max(1, math.ceil(load / target))
    return spindles, {"bin_s": bin_s, "load_percentile": pct, "target_utilisation": target,
                      "load_at_percentile": load, "load_mean": float(busy.mean()), "load_max": float(busy.max())}


def build_device(cfg: Config, dataset: str, name: str, volumes: list[str]) -> dict[str, Any]:
    """Merge ``volumes`` into device ``name``; returns its meta."""
    src = processed_dir(cfg, dataset, volumes=True)
    out = processed_dir(cfg, dataset)
    out.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list[np.ndarray]] = {c: [] for c in ("ts", "actor", "op", "offset", "size", "resp")}
    actor_rows: list[dict[str, Any]] = []
    epochs, span, n_actors = set(), 0, 0
    for vol in volumes:
        meta = json.loads((src / f"{vol}_meta.json").read_text(encoding="utf-8"))
        amap = pd.read_csv(src / f"{vol}_actor_map.csv", keep_default_na=False)
        t = pq.read_table(src / f"{vol}.parquet",
                          columns=["ts_us", "actor_id", "op", "offset_bytes", "size_bytes", "resp_us"])
        base = int(meta["base_ts_us_abs"])
        epochs.add(str(meta.get("timestamp_epoch", "")))
        cols["ts"].append(t["ts_us"].to_numpy() + base)
        cols["actor"].append(t["actor_id"].to_numpy() + n_actors)
        cols["op"].append(t["op"].to_numpy())
        off = t["offset_bytes"].to_numpy() + span
        size = t["size_bytes"].to_numpy()
        cols["offset"].append(off)
        cols["size"].append(size)
        cols["resp"].append(t["resp_us"].to_numpy())
        for r in amap.itertuples(index=False):
            actor_rows.append({"actor_id": int(r.actor_id) + n_actors, "actor_key": str(r.actor_key),
                               "proc_name": str(r.proc_name), "volume": vol, "offset_shift": span})
        n_actors += len(amap)
        span = int((off + size).max()) + 1
    if len(epochs) != 1:
        raise ValueError(f"device {name}: volumes use different timestamp epochs {sorted(epochs)}")
    keys = [r["actor_key"] for r in actor_rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"device {name}: duplicate actor keys {sorted(keys)}")

    ts = np.concatenate(cols["ts"])
    order = np.argsort(ts, kind="stable")  # ties keep the configured volume order
    base = int(ts[order[0]])
    ts = ts[order] - base
    actor = np.concatenate(cols["actor"])[order]
    op = np.concatenate(cols["op"])[order]
    offset = np.concatenate(cols["offset"])[order]
    size = np.concatenate(cols["size"])[order]
    resp = np.concatenate(cols["resp"])[order]
    cols.clear()

    spindles, sizing = estimate_spindles(cfg, ts, size)
    d_key = pa.array(keys, pa.string())
    d_proc = pa.array([r["proc_name"] for r in actor_rows], pa.string())
    d_ds, d_name = pa.array([dataset], pa.string()), pa.array([name], pa.string())
    tmp = out / f".{name}.parquet.tmp"
    with pq.ParquetWriter(tmp, EVENT_SCHEMA, compression="zstd") as w:
        for lo in range(0, len(ts), WRITE_ROWS):
            sl = slice(lo, lo + WRITE_ROWS)
            ids = pa.array(actor[sl], pa.int32())
            zeros = pa.array(np.zeros(len(ts[sl]), dtype=np.int32))
            w.write_table(pa.Table.from_arrays([
                pa.array(ts[sl], pa.int64()), ids,
                pa.DictionaryArray.from_arrays(ids, d_key).cast(pa.string()),
                pa.array(op[sl], pa.int8()), pa.array(offset[sl], pa.int64()), pa.array(size[sl], pa.int32()),
                pa.DictionaryArray.from_arrays(ids, d_proc).cast(pa.string()),
                pa.array(resp[sl], pa.float32()),
                pa.DictionaryArray.from_arrays(zeros, d_ds), pa.DictionaryArray.from_arrays(zeros, d_name),
            ], schema=EVENT_SCHEMA))
    tmp.replace(out / f"{name}.parquet")

    n_req = np.bincount(actor, minlength=n_actors)
    n_read = np.bincount(actor, weights=(op == OP_READ), minlength=n_actors)
    n_bytes = np.bincount(actor, weights=size.astype(np.float64), minlength=n_actors)
    first = np.full(n_actors, -1, dtype=np.int64)
    last = np.full(n_actors, -1, dtype=np.int64)
    ids, pos = np.unique(actor, return_index=True)
    first[ids] = ts[pos]
    ids, pos = np.unique(actor[::-1], return_index=True)
    last[ids] = ts[len(ts) - 1 - pos]
    amap = pd.DataFrame([{
        "actor_id": r["actor_id"], "actor_key": r["actor_key"], "proc_name": r["proc_name"],
        "request_count": int(n_req[r["actor_id"]]), "read_count": int(n_read[r["actor_id"]]),
        "total_bytes": int(n_bytes[r["actor_id"]]), "first_ts_us": int(first[r["actor_id"]]),
        "last_ts_us": int(last[r["actor_id"]]), "volume": r["volume"], "offset_shift": r["offset_shift"],
    } for r in actor_rows])
    amap[[*ACTOR_MAP_COLUMNS, "volume", "offset_shift"]].to_csv(out / f"{name}_actor_map.csv", index=False,
                                                                lineterminator="\n")
    meta = {
        "dataset": dataset, "trace_name": name, "kind": "shared_device", "volumes": list(volumes),
        "n_actors": n_actors, "rows_valid": int(len(ts)), "duration_s": float(ts[-1]) / 1e6,
        "base_ts_us_abs": base, "timestamp_epoch": epochs.pop(), "span_bytes": span,
        "spindles": spindles, "sizing": sizing,
    }
    with (out / f"{name}_meta.json").open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
        fh.write("\n")
    logger.info("device %s/%s: %d volumes, %d actors, %d requests, %d disks (load p%g %.2f, mean %.2f)",
                dataset, name, len(volumes), n_actors, len(ts), spindles, sizing["load_percentile"],
                sizing["load_at_percentile"], sizing["load_mean"])
    return meta


def build_devices(cfg: Config, dataset: str, force: bool = False) -> list[dict[str, Any]]:
    """Build every configured device of ``dataset`` that is missing or whose volume list changed."""
    specs = device_specs(cfg, dataset)
    src = processed_dir(cfg, dataset, volumes=True)
    out = processed_dir(cfg, dataset)
    metas = []
    for name, volumes in specs.items():
        missing = [v for v in volumes if not (src / f"{v}.parquet").is_file()]
        if missing:
            raise FileNotFoundError(f"device {name}: volumes not parsed: {missing} (looked in {src})")
        meta_path: Path = out / f"{name}_meta.json"
        if not force and meta_path.is_file() and (out / f"{name}.parquet").is_file():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("volumes") == volumes:
                metas.append(old)
                continue
        metas.append(build_device(cfg, dataset, name, volumes))
    return metas
