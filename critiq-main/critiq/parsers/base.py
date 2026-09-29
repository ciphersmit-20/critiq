"""Shared, memory-bounded trace parsing machinery (spec Section 6).

A parser subclass only describes one text format: how many fields a line has,
the separator, and how to turn the raw string columns into the unified event
columns. Everything else lives here:

* the file is read ``chunk_rows`` lines at a time (``.gz`` handled transparently);
* malformed rows (missing/extra fields, unparsable numbers, unknown op,
  size <= 0, negative time, negative offset) are skipped and counted by reason;
* the parse aborts, deleting partial output, if the malformed fraction exceeds
  ``parsing.max_malformed_fraction``;
* each chunk is stable-sorted by time and merged with the tail of the previous
  chunk, which repairs disorder across a chunk boundary; disorder reaching
  further back than one chunk is counted and logged as *unrepaired*;
* output is written incrementally to Parquet with :data:`EVENT_SCHEMA`.

Timestamps are converted to absolute microseconds with integer floor division
(``ts_raw // ts_divisor``) and then rebased so the earliest kept request is 0.
The absolute base is stored in ``meta.json`` so time-of-day can be recovered.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import IO, Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from critiq.schema import ACTOR_MAP_COLUMNS, EVENT_SCHEMA, INT32_MAX

logger = logging.getLogger(__name__)

EARLY_ABORT_MIN_ROWS = 1_000_000


class ParseAbortError(RuntimeError):
    """Raised when a trace has too many malformed rows (or none valid)."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


class RowValidator:
    """Tracks a per-row validity mask and the first reason each row failed."""

    def __init__(self, n: int) -> None:
        self.valid = np.ones(n, dtype=bool)
        self.counts: dict[str, int] = {}

    def require(self, ok: np.ndarray, reason: str) -> None:
        """Mark rows where ``ok`` is False as malformed with ``reason``."""
        newly_bad = self.valid & ~np.asarray(ok, dtype=bool)
        n_bad = int(newly_bad.sum())
        if n_bad:
            self.counts[reason] = self.counts.get(reason, 0) + n_bad
        self.valid &= ~newly_bad


def parse_int_column(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Parse a string column to int64 exactly (no float round-trip).

    Returns:
        ``(values, ok)`` where invalid entries are 0 and ``ok`` is False.
    """
    ok = s.str.fullmatch(r"[+-]?\d{1,18}").fillna(False).to_numpy(dtype=bool)
    values = np.zeros(len(s), dtype=np.int64)
    if ok.any():
        values[ok] = s[ok].astype(np.int64).to_numpy()
    return values, ok


@dataclass
class ParseOptions:
    """Per-run parsing options (subsetting is only meaningful for Alibaba)."""

    chunk_rows: int = 1_000_000
    max_malformed_fraction: float = 0.01
    max_devices: int | None = None
    time_window_s: tuple[float, float] | None = None


@dataclass
class ParseResult:
    """Paths written and counters gathered while parsing one trace."""

    dataset: str
    trace_name: str
    source_file: str
    events_path: Path
    actor_map_path: Path
    meta_path: Path
    rows_total: int
    rows_valid: int
    rows_malformed: int
    rows_filtered: int
    blank_lines: int
    malformed_by_reason: dict[str, int] = field(default_factory=dict)
    inchunk_disorder_rows: int = 0
    boundary_disorder_rows: int = 0
    unrepaired_disorder_rows: int = 0
    n_actors: int = 0
    duration_s: float = 0.0
    base_ts_us_abs: int = 0

    @property
    def malformed_fraction(self) -> float:
        return self.rows_malformed / self.rows_total if self.rows_total else 0.0

    @property
    def globally_sorted(self) -> bool:
        return self.unrepaired_disorder_rows == 0


class _ActorTable:
    """Dense actor-id assignment (first appearance in file order) plus stats."""

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}
        self.keys: list[str] = []
        self.proc: list[str] = []
        self.count: list[int] = []
        self.reads: list[int] = []
        self.bytes: list[int] = []
        self.first: list[int] = []
        self.last: list[int] = []

    def assign(self, keys: np.ndarray, procs: np.ndarray) -> np.ndarray:
        _, first_idx = np.unique(keys, return_index=True)
        for i in np.sort(first_idx):  # file order
            k = keys[i]
            if k not in self.ids:
                self.ids[k] = len(self.keys)
                self.keys.append(k)
                self.proc.append(procs[i])
                self.count.append(0)
                self.reads.append(0)
                self.bytes.append(0)
                self.first.append(np.iinfo(np.int64).max)
                self.last.append(np.iinfo(np.int64).min)
        return pd.Series(keys).map(self.ids).to_numpy(dtype=np.int32)

    def update(self, df: pd.DataFrame) -> None:
        g = df.assign(is_read=(df["op"] == 0).astype(np.int64)).groupby("actor_id", sort=True).agg(
            n=("op", "size"),
            reads=("is_read", "sum"),
            b=("size_bytes", "sum"),
            t0=("ts_abs", "min"),
            t1=("ts_abs", "max"),
        )
        for aid, row in g.iterrows():
            a = int(aid)
            self.count[a] += int(row.n)
            self.reads[a] += int(row.reads)
            self.bytes[a] += int(row.b)
            self.first[a] = min(self.first[a], int(row.t0))
            self.last[a] = max(self.last[a], int(row.t1))

    def to_frame(self, base: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "actor_id": np.arange(len(self.keys), dtype=np.int32),
                "actor_key": self.keys,
                "proc_name": self.proc,
                "request_count": self.count,
                "read_count": self.reads,
                "total_bytes": self.bytes,
                "first_ts_us": np.asarray(self.first, dtype=np.int64) - base,
                "last_ts_us": np.asarray(self.last, dtype=np.int64) - base,
            },
            columns=list(ACTOR_MAP_COLUMNS),
        )


class TraceParser(ABC):
    """Base class for one trace text format; see module docstring."""

    dataset: ClassVar[str]
    sep: ClassVar[str]
    min_fields: ClassVar[int]
    max_fields: ClassVar[int]
    file_patterns: ClassVar[tuple[str, ...]]
    epoch: ClassVar[str]  # describes what absolute timestamps count from

    def __init__(self, options: ParseOptions | None = None) -> None:
        self.options = options or ParseOptions()
        self._file_t0_abs: int | None = None

    # ------------------------------------------------------------------ hooks
    @property
    @abstractmethod
    def ts_divisor(self) -> int:
        """Integer divisor turning raw timestamps into microseconds."""

    @abstractmethod
    def convert(self, raw: pd.DataFrame, v: RowValidator) -> dict[str, np.ndarray]:
        """Convert raw string columns to event columns for *all* rows.

        Must return arrays ``ts_raw`` (int64), ``actor_key`` (object),
        ``op`` (int8), ``offset_bytes`` (int64), ``size_bytes`` (int64),
        ``proc_name`` (object) and ``resp_us`` (float32), and call
        ``v.require`` for format-specific checks. Values in rows already
        invalid may be arbitrary.
        """

    def select(self, df: pd.DataFrame) -> np.ndarray:
        """Return a keep-mask for valid rows (subsetting hook; default keep all)."""
        return np.ones(len(df), dtype=bool)

    # -------------------------------------------------------------- discovery
    @classmethod
    def discover(cls, raw_dir: Path) -> list[Path]:
        """List trace files in ``raw_dir`` matching this format's patterns."""
        found: set[Path] = set()
        for pat in cls.file_patterns:
            found.update(p for p in raw_dir.glob(pat) if p.is_file())
        return sorted(found)

    @staticmethod
    def trace_name_for(path: Path) -> str:
        """File stem with ``.gz`` and the format extension removed."""
        name = path.name
        if name.endswith(".gz"):
            name = name[:-3]
        return name.rsplit(".", 1)[0] if "." in name else name

    # ------------------------------------------------------------------ core
    @staticmethod
    def _open(path: Path) -> IO[str]:
        if path.suffix == ".gz":
            return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
        return path.open("r", encoding="utf-8", errors="replace", newline="")

    def _iter_line_chunks(self, fh: IO[str]) -> Iterator[list[str]]:
        while True:
            lines = list(islice(fh, self.options.chunk_rows))
            if not lines:
                return
            yield lines

    def _frame(self, lines: list[str]) -> tuple[pd.DataFrame, int]:
        """Split lines into a string DataFrame; returns (frame, rows_with_too_many_fields)."""
        text = "".join(ln if ln.endswith("\n") else ln + "\n" for ln in lines)
        # One sentinel column beyond max_fields detects a single extra field;
        # rows with even more fields are skipped by pandas and counted here.
        df = pd.read_csv(
            io.StringIO(text),
            sep=self.sep,
            header=None,
            names=list(range(self.max_fields + 1)),
            dtype=str,
            index_col=False,
            on_bad_lines="skip",
            quoting=csv.QUOTE_NONE,
            keep_default_na=False,
            na_values=[],
            skip_blank_lines=True,
            engine="c",
        )
        return df.fillna(""), len(lines) - len(df)

    def parse(self, source: Path, out_dir: Path, trace_name: str | None = None) -> ParseResult:
        """Parse ``source`` into ``out_dir/{trace}.parquet`` + actor map + meta.

        Raises:
            ParseAbortError: malformed fraction above the limit, or no valid rows.
        """
        source = Path(source)
        trace = trace_name or self.trace_name_for(source)
        out_dir.mkdir(parents=True, exist_ok=True)
        events_path = out_dir / f"{trace}.parquet"
        actor_map_path = out_dir / f"{trace}_actor_map.csv"
        meta_path = out_dir / f"{trace}_meta.json"
        tmp_path = out_dir / f".{trace}.parquet.tmp"
        self._file_t0_abs = None

        actors = _ActorTable()
        malformed: dict[str, int] = {}
        rows_total = rows_filtered = blank = 0
        inchunk_dis = boundary_dis = unrepaired = 0
        base: int | None = None
        global_min: int | None = None
        last_emitted: int | None = None
        carry: pd.DataFrame | None = None
        writer: pq.ParquetWriter | None = None
        dict_dataset = pa.array([self.dataset], pa.string())
        dict_trace = pa.array([trace], pa.string())

        def emit(df: pd.DataFrame) -> None:
            nonlocal writer, last_emitted
            if df.empty:
                return
            assert base is not None
            n = len(df)
            zeros = pa.array(np.zeros(n, dtype=np.int32))
            table = pa.Table.from_arrays(
                [
                    pa.array(df["ts_abs"].to_numpy() - base, pa.int64()),
                    pa.array(df["actor_id"].to_numpy(), pa.int32()),
                    pa.array(df["actor_key"].to_numpy(), pa.string()),
                    pa.array(df["op"].to_numpy(), pa.int8()),
                    pa.array(df["offset_bytes"].to_numpy(), pa.int64()),
                    pa.array(df["size_bytes"].to_numpy(dtype=np.int32), pa.int32()),
                    pa.array(df["proc_name"].to_numpy(), pa.string()),
                    pa.array(df["resp_us"].to_numpy(dtype=np.float32), pa.float32()),
                    pa.DictionaryArray.from_arrays(zeros, dict_dataset),
                    pa.DictionaryArray.from_arrays(zeros, dict_trace),
                ],
                schema=EVENT_SCHEMA,
            )
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, EVENT_SCHEMA, compression="zstd")
            writer.write_table(table)
            last_emitted = int(df["ts_abs"].iloc[-1])

        def report() -> dict[str, Any]:
            valid = sum(actors.count)
            return {
                "dataset": self.dataset, "trace_name": trace, "source_file": source.name,
                "rows_total": rows_total, "rows_valid": valid,
                "rows_malformed": sum(malformed.values()),
                "malformed_fraction": (sum(malformed.values()) / rows_total) if rows_total else 0.0,
                "max_malformed_fraction": self.options.max_malformed_fraction,
                "malformed_by_reason": dict(sorted(malformed.items())),
            }

        def abort(msg: str) -> None:
            if writer is not None:
                writer.close()
            tmp_path.unlink(missing_ok=True)
            rep = report()
            logger.error("%s: %s | %s", trace, msg, rep)
            raise ParseAbortError(f"{trace}: {msg}", rep)

        logger.info("parsing %s -> %s", source, events_path)
        with self._open(source) as fh:
            for lines in self._iter_line_chunks(fh):
                nonblank = [ln for ln in lines if ln.strip()]
                blank += len(lines) - len(nonblank)
                if not nonblank:
                    continue
                raw, too_many = self._frame(nonblank)
                rows_total += len(nonblank)
                if too_many:
                    malformed["extra_fields"] = malformed.get("extra_fields", 0) + too_many

                v = RowValidator(len(raw))
                present = np.ones(len(raw), dtype=bool)
                for c in range(self.min_fields):
                    present &= (raw[c] != "").to_numpy()
                v.require(present, "missing_fields")
                v.require((raw[self.max_fields] == "").to_numpy(), "extra_fields")
                cols = self.convert(raw, v)
                v.require(cols["ts_raw"] >= 0, "negative_time")
                v.require(cols["size_bytes"] > 0, "nonpositive_size")
                v.require(cols["size_bytes"] <= INT32_MAX, "size_overflow")
                v.require(cols["offset_bytes"] >= 0, "negative_offset")
                for k, n in v.counts.items():
                    malformed[k] = malformed.get(k, 0) + n

                if rows_total >= EARLY_ABORT_MIN_ROWS and (
                    sum(malformed.values()) / rows_total > self.options.max_malformed_fraction
                ):
                    abort("malformed fraction above limit (early abort)")

                m = v.valid
                if not m.any():
                    continue
                df = pd.DataFrame(
                    {
                        "ts_abs": cols["ts_raw"][m] // self.ts_divisor,
                        "actor_key": cols["actor_key"][m],
                        "op": cols["op"][m].astype(np.int8),
                        "offset_bytes": cols["offset_bytes"][m],
                        "size_bytes": cols["size_bytes"][m],
                        "proc_name": cols["proc_name"][m],
                        "resp_us": cols["resp_us"][m].astype(np.float32),
                    }
                )
                if self._file_t0_abs is None:
                    self._file_t0_abs = int(df["ts_abs"].iloc[0])
                keep = self.select(df)
                rows_filtered += int((~keep).sum())
                df = df[keep].reset_index(drop=True)
                if df.empty:
                    continue

                df["actor_id"] = actors.assign(
                    df["actor_key"].to_numpy(dtype=object), df["proc_name"].to_numpy(dtype=object)
                )
                actors.update(df)

                ts = df["ts_abs"].to_numpy()
                inchunk_dis += int((ts < np.maximum.accumulate(ts)).sum())
                chunk = df.sort_values("ts_abs", kind="stable").reset_index(drop=True)
                cmin = int(chunk["ts_abs"].iloc[0])
                global_min = cmin if global_min is None else min(global_min, cmin)
                if base is None:
                    base = cmin

                if carry is None:
                    carry = chunk
                    continue
                cts = chunk["ts_abs"].to_numpy()
                boundary_dis += int((cts < int(carry["ts_abs"].iloc[-1])).sum())
                if last_emitted is not None and cmin < last_emitted:
                    n_bad = int((cts < last_emitted).sum())
                    unrepaired += n_bad
                    logger.warning(
                        "%s: %d rows arrive earlier than already-written rows (disorder > 1 chunk)",
                        trace, n_bad,
                    )
                combined = pd.concat([carry, chunk], ignore_index=True).sort_values("ts_abs", kind="stable")
                out_mask = (combined["ts_abs"] < cmin).to_numpy()
                emit(combined[out_mask])
                carry = combined[~out_mask].reset_index(drop=True)

        if carry is not None:
            emit(carry)
        rows_valid = sum(actors.count)
        if rows_total and sum(malformed.values()) / rows_total > self.options.max_malformed_fraction:
            abort("malformed fraction above limit")
        if writer is None or base is None or global_min is None:
            abort("no valid rows")
        assert writer is not None and base is not None and global_min is not None
        writer.close()

        if global_min < base:
            self._rebase_file(tmp_path, base - global_min)
            base = global_min
        os.replace(tmp_path, events_path)

        actor_df = actors.to_frame(base)
        actor_df.to_csv(actor_map_path, index=False, lineterminator="\n")

        last_ts = max(actors.last)
        result = ParseResult(
            dataset=self.dataset, trace_name=trace, source_file=source.name,
            events_path=events_path, actor_map_path=actor_map_path, meta_path=meta_path,
            rows_total=rows_total, rows_valid=rows_valid,
            rows_malformed=sum(malformed.values()), rows_filtered=rows_filtered,
            blank_lines=blank, malformed_by_reason=dict(sorted(malformed.items())),
            inchunk_disorder_rows=inchunk_dis, boundary_disorder_rows=boundary_dis,
            unrepaired_disorder_rows=unrepaired, n_actors=len(actors.keys),
            duration_s=(last_ts - base) / 1e6, base_ts_us_abs=base,
        )
        self._write_meta(result)
        if unrepaired:
            logger.warning(
                "%s: output is NOT globally sorted (%d rows); re-parse with larger chunk_rows", trace, unrepaired
            )
        logger.info(
            "%s: %d valid / %d rows, %d malformed (%.4f%%), %d actors, %.1f s",
            trace, rows_valid, rows_total, result.rows_malformed,
            100 * result.malformed_fraction, result.n_actors, result.duration_s,
        )
        return result

    @staticmethod
    def _rebase_file(path: Path, shift: int) -> None:
        """Add ``shift`` µs to every ts_us (row group by row group, bounded memory)."""
        logger.info("rebasing %s by +%d us (an earlier row appeared after chunk 1)", path, shift)
        src = pq.ParquetFile(path)
        tmp2 = path.with_suffix(".rebase")
        with pq.ParquetWriter(tmp2, EVENT_SCHEMA, compression="zstd") as w:
            for i in range(src.num_row_groups):
                t = src.read_row_group(i)
                ts = pa.array(t.column("ts_us").to_numpy() + shift, pa.int64())
                w.write_table(t.set_column(0, EVENT_SCHEMA.field("ts_us"), ts))
        src.close()
        os.replace(tmp2, path)

    def _extra_meta(self, r: ParseResult) -> dict[str, Any]:
        """Format-specific metadata added to meta.json."""
        return {}

    def _write_meta(self, r: ParseResult) -> None:
        meta = {k: v for k, v in asdict(r).items() if not k.endswith("_path")}
        meta.update(
            malformed_fraction=r.malformed_fraction,
            globally_sorted=r.globally_sorted,
            timestamp_epoch=self.epoch,
            timestamp_rounding="floor(ts_raw / ts_divisor) to integer microseconds",
            ts_divisor=self.ts_divisor,
            options={
                "chunk_rows": self.options.chunk_rows,
                "max_malformed_fraction": self.options.max_malformed_fraction,
                "max_devices": self.options.max_devices,
                "time_window_s": list(self.options.time_window_s) if self.options.time_window_s else None,
            },
            **self._extra_meta(r),
        )
        with r.meta_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
            fh.write("\n")
