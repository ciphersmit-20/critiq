"""Trace parsers producing the unified event schema (see :mod:`critiq.schema`)."""

from __future__ import annotations

from critiq.config import Config
from critiq.parsers.alibaba import AlibabaParser
from critiq.parsers.base import ParseAbortError, ParseOptions, ParseResult, TraceParser
from critiq.parsers.fiu import FIUParser
from critiq.parsers.msr import MSRParser

PARSERS: dict[str, type[TraceParser]] = {
    "msr": MSRParser,
    "fiu": FIUParser,
    "alibaba": AlibabaParser,
}


def make_parser(
    dataset: str,
    cfg: Config,
    max_devices: int | None = None,
    time_window_s: tuple[float, float] | None = None,
    chunk_rows: int | None = None,
) -> TraceParser:
    """Build the parser for ``dataset`` from config settings.

    Raises:
        ValueError: unknown dataset, or subsetting requested for a non-Alibaba dataset.
    """
    if dataset not in PARSERS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(PARSERS)}")
    if dataset != "alibaba" and (max_devices is not None or time_window_s is not None):
        raise ValueError("--max-devices/--time-window are only supported for alibaba")
    opts = ParseOptions(
        chunk_rows=chunk_rows or cfg.parsing.chunk_rows,
        max_malformed_fraction=cfg.parsing.max_malformed_fraction,
        max_devices=max_devices,
        time_window_s=time_window_s,
    )
    if dataset == "alibaba":
        return AlibabaParser(opts, timestamp_unit=cfg.parsing.get("alibaba_timestamp_unit", "us"))
    return PARSERS[dataset](opts)


__all__ = [
    "PARSERS", "AlibabaParser", "FIUParser", "MSRParser", "ParseAbortError",
    "ParseOptions", "ParseResult", "TraceParser", "make_parser",
]
