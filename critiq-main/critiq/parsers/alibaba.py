"""Alibaba cloud block trace parser.

EXPECTED format (CSV, no header), per the spec — **verify against the README
shipped with the download before trusting results**::

    device_id,opcode,offset,length,timestamp

* ``opcode`` is ``R`` or ``W``; ``offset``/``length`` in bytes;
* ``timestamp`` unit is set by ``parsing.alibaba_timestamp_unit`` (default ``us``).

The actor is the volume: ``vol:{device_id}``.

Subsetting (the full release is very large):

* ``max_devices``: keep only the first N distinct devices *in file order*;
* ``time_window_s=(start, end)``: keep requests with
  ``start <= t - t0 < end`` seconds, where ``t0`` is the first valid timestamp in the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from critiq.parsers.base import ParseOptions, ParseResult, RowValidator, TraceParser, parse_int_column
from critiq.schema import OP_READ, OP_WRITE

UNIT_DIVISORS: dict[str, int] = {"ns": 1000, "us": 1, "ms": 1, "s": 1}
UNIT_MULTIPLIERS: dict[str, int] = {"ns": 1, "us": 1, "ms": 1000, "s": 1_000_000}


class AlibabaParser(TraceParser):
    """Parser for Alibaba block traces, with device and time-window subsetting."""

    dataset = "alibaba"
    sep = ","
    min_fields = 5
    max_fields = 5
    file_patterns = ("*.csv", "*.csv.gz")
    epoch = "unix (per expected README; verify)"

    def __init__(self, options: ParseOptions | None = None, timestamp_unit: str = "us") -> None:
        super().__init__(options)
        if timestamp_unit not in UNIT_DIVISORS:
            raise ValueError(f"unknown timestamp unit {timestamp_unit!r}")
        self.timestamp_unit = timestamp_unit
        self._kept_devices: dict[str, None] = {}

    @property
    def ts_divisor(self) -> int:
        return UNIT_DIVISORS[self.timestamp_unit]

    def parse(self, source: Path, out_dir: Path, trace_name: str | None = None) -> ParseResult:
        """See :meth:`TraceParser.parse`; also resets the device subset."""
        self._kept_devices = {}
        return super().parse(source, out_dir, trace_name)

    def convert(self, raw: pd.DataFrame, v: RowValidator) -> dict[str, np.ndarray]:
        dev, ok_dev = parse_int_column(raw[0])
        off, ok_off = parse_int_column(raw[2])
        length, ok_len = parse_int_column(raw[3])
        ts, ok_ts = parse_int_column(raw[4])
        v.require(ok_dev & ok_off & ok_len & ok_ts, "bad_number")

        opcol = raw[1].str.strip().str.upper()
        v.require(opcol.isin(["R", "W"]).to_numpy(), "bad_op")
        op = np.where(opcol.to_numpy() == "W", OP_WRITE, OP_READ).astype(np.int8)

        mult = UNIT_MULTIPLIERS[self.timestamp_unit]
        if mult > 1:
            v.require(ts <= np.iinfo(np.int64).max // mult, "bad_number")
            ts = np.where(ts <= np.iinfo(np.int64).max // mult, ts, 0) * mult
        return {
            "ts_raw": ts,
            "actor_key": ("vol:" + pd.Series(dev).astype(str)).to_numpy(dtype=object),
            "op": op,
            "offset_bytes": off,
            "size_bytes": length,
            "proc_name": np.full(len(raw), "", dtype=object),
            "resp_us": np.full(len(raw), np.nan, dtype=np.float32),
        }

    def select(self, df: pd.DataFrame) -> np.ndarray:
        keep = np.ones(len(df), dtype=bool)
        if self.options.time_window_s is not None:
            assert self._file_t0_abs is not None
            start, end = self.options.time_window_s
            rel = df["ts_abs"].to_numpy() - self._file_t0_abs
            keep &= (rel >= int(round(start * 1e6))) & (rel < int(round(end * 1e6)))
        if self.options.max_devices is not None:
            keys = df["actor_key"].to_numpy(dtype=object)
            for k in pd.unique(keys[keep]):
                if len(self._kept_devices) >= self.options.max_devices:
                    break
                self._kept_devices.setdefault(k, None)
            keep &= pd.Series(keys).isin(self._kept_devices.keys()).to_numpy()
        return keep

    def _extra_meta(self, r: ParseResult) -> dict[str, Any]:
        return {
            "format_verified": False,
            "timestamp_unit": self.timestamp_unit,
            "kept_devices": list(self._kept_devices) if self.options.max_devices is not None else None,
        }
