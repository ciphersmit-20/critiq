"""Unified event schema shared by all trace parsers (spec Section 5).

Every parsed trace becomes one Parquet file with the columns below, sorted by
``ts_us``, plus an ``actor_map.csv`` and a ``meta.json`` describing it.
"""

from __future__ import annotations

import pyarrow as pa

OP_READ: int = 0
OP_WRITE: int = 1

DATASETS: tuple[str, ...] = ("msr", "fiu", "alibaba")

EVENT_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_us", pa.int64(), nullable=False),        # submit time, rebased to 0
        pa.field("actor_id", pa.int32(), nullable=False),     # dense id, first-appearance order
        pa.field("actor_key", pa.string(), nullable=False),   # e.g. "web_0", "pid:1234:httpd", "vol:17"
        pa.field("op", pa.int8(), nullable=False),            # 0 read, 1 write
        pa.field("offset_bytes", pa.int64(), nullable=False),
        pa.field("size_bytes", pa.int32(), nullable=False),
        pa.field("proc_name", pa.string(), nullable=False),   # "" when unknown
        pa.field("resp_us", pa.float32(), nullable=False),    # NaN when unknown
        pa.field("dataset", pa.dictionary(pa.int32(), pa.string()), nullable=False),
        pa.field("trace_name", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    ]
)

EVENT_COLUMNS: tuple[str, ...] = tuple(EVENT_SCHEMA.names)

ACTOR_MAP_COLUMNS: tuple[str, ...] = (
    "actor_id", "actor_key", "proc_name", "request_count", "read_count",
    "total_bytes", "first_ts_us", "last_ts_us",
)

INT32_MAX: int = 2**31 - 1


def check_event_table(table: pa.Table, require_sorted: bool = True) -> None:
    """Validate that ``table`` matches :data:`EVENT_SCHEMA` (and is time-sorted).

    Raises:
        ValueError: on schema mismatch, nulls, or unsorted timestamps.
    """
    if table.schema.names != list(EVENT_COLUMNS):
        raise ValueError(f"column mismatch: {table.schema.names} != {list(EVENT_COLUMNS)}")
    for field in EVENT_SCHEMA:
        got = table.schema.field(field.name).type
        if got != field.type:
            raise ValueError(f"column {field.name}: type {got} != {field.type}")
        if table.column(field.name).null_count:
            raise ValueError(f"column {field.name} contains nulls")
    if require_sorted and table.num_rows > 1:
        ts = table.column("ts_us").to_numpy()
        if (ts[1:] < ts[:-1]).any():
            raise ValueError("ts_us is not sorted")
