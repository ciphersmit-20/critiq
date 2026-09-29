"""FIU block trace parser (SRCMap / IODedup style blkparse text).

EXPECTED format (whitespace separated), per the spec — **verify against a
real file and its README before trusting results**::

    timestamp_ns pid process lba size_blocks op major minor [hash]

* ``timestamp_ns`` → µs by dividing by 1000;
* ``lba`` and ``size_blocks`` are 512-byte sectors → bytes by multiplying by 512;
* ``op`` is ``R`` or ``W``;
* the trailing content hash is optional.

The actor is the process: ``pid:{pid}:{process}``. Process names containing
whitespace would break this layout; such lines are counted as malformed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from critiq.parsers.base import ParseResult, RowValidator, TraceParser, parse_int_column
from critiq.schema import OP_READ, OP_WRITE

SECTOR_BYTES = 512


class FIUParser(TraceParser):
    """Parser for FIU blkparse-style traces."""

    dataset = "fiu"
    sep = r"\s+"
    min_fields = 8
    max_fields = 9
    file_patterns = ("*.blkparse", "*.blkparse.gz", "*.txt", "*.txt.gz")
    epoch = "unverified (FIU README: check whether timestamp_ns is since Unix epoch or since boot)"

    @property
    def ts_divisor(self) -> int:
        return 1000

    def convert(self, raw: pd.DataFrame, v: RowValidator) -> dict[str, np.ndarray]:
        ts, ok_ts = parse_int_column(raw[0])
        pid, ok_pid = parse_int_column(raw[1])
        lba, ok_lba = parse_int_column(raw[3])
        blocks, ok_blocks = parse_int_column(raw[4])
        _, ok_major = parse_int_column(raw[6])
        _, ok_minor = parse_int_column(raw[7])
        v.require(ok_ts & ok_pid & ok_lba & ok_blocks & ok_major & ok_minor, "bad_number")

        opcol = raw[5].str.upper()
        v.require(opcol.isin(["R", "W"]).to_numpy(), "bad_op")
        op = np.where(opcol.to_numpy() == "W", OP_WRITE, OP_READ).astype(np.int8)

        # Guard against int64 overflow before multiplying sectors by 512.
        limit = np.iinfo(np.int64).max // SECTOR_BYTES
        v.require((lba <= limit) & (blocks <= limit), "bad_number")
        proc = raw[2].to_numpy(dtype=object)
        actor_key = ("pid:" + pd.Series(pid).astype(str) + ":" + raw[2]).to_numpy(dtype=object)
        return {
            "ts_raw": ts,
            "actor_key": actor_key,
            "op": op,
            "offset_bytes": np.where(lba <= limit, lba, 0) * SECTOR_BYTES,
            "size_bytes": np.where(blocks <= limit, blocks, 0) * SECTOR_BYTES,
            "proc_name": proc,
            "resp_us": np.full(len(raw), np.nan, dtype=np.float32),
        }

    def _extra_meta(self, r: ParseResult) -> dict[str, Any]:
        return {
            "format_verified": False,
            "time_of_day_note": (
                "Unknown until the FIU timestamp epoch is verified; time_of_day feature = 0 until then."
            ),
        }
