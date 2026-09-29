"""MSR Cambridge block trace parser.

Format (CSV, no header), one request per line::

    Timestamp,Hostname,DiskNumber,Type,Offset,Size,ResponseTime

``Timestamp`` is a Windows FILETIME (100 ns ticks since 1601-01-01 UTC) and
``ResponseTime`` is in 100 ns ticks, so both are divided by 10 to get µs.
``Type`` is ``Read`` or ``Write``. The actor is the host+disk: ``{Hostname}_{DiskNumber}``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from critiq.parsers.base import ParseResult, RowValidator, TraceParser, parse_int_column
from critiq.schema import OP_READ, OP_WRITE

FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)


class MSRParser(TraceParser):
    """Parser for MSR Cambridge CSV traces."""

    dataset = "msr"
    sep = ","
    min_fields = 7
    max_fields = 7
    file_patterns = ("*.csv", "*.csv.gz")
    epoch = "windows_filetime_1601_utc"

    @property
    def ts_divisor(self) -> int:
        return 10

    def convert(self, raw: pd.DataFrame, v: RowValidator) -> dict[str, np.ndarray]:
        ts, ok_ts = parse_int_column(raw[0])
        disk, ok_disk = parse_int_column(raw[2])
        off, ok_off = parse_int_column(raw[4])
        size, ok_size = parse_int_column(raw[5])
        resp, ok_resp = parse_int_column(raw[6])
        v.require(ok_ts & ok_disk & ok_off & ok_size & ok_resp, "bad_number")

        typ = raw[3].str.strip().str.lower()
        v.require(typ.isin(["read", "write"]).to_numpy(), "bad_op")
        op = np.where(typ.to_numpy() == "write", OP_WRITE, OP_READ).astype(np.int8)

        host = raw[1].str.strip()
        actor_key = (host + "_" + pd.Series(disk).astype(str)).to_numpy(dtype=object)
        return {
            "ts_raw": ts,
            "actor_key": actor_key,
            "op": op,
            "offset_bytes": off,
            "size_bytes": size,
            "proc_name": np.full(len(raw), "", dtype=object),
            "resp_us": (resp / 10.0).astype(np.float32),
        }

    def _extra_meta(self, r: ParseResult) -> dict[str, Any]:
        base_utc = FILETIME_EPOCH + timedelta(microseconds=r.base_ts_us_abs)
        return {
            "base_time_utc": base_utc.isoformat(),
            "time_of_day_note": (
                "FILETIME is UTC. UK local time equals UTC outside summer time; "
                "confirm the capture dates in the trace README before using local time-of-day."
            ),
        }
