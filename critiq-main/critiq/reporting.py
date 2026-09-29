"""Small helpers for writing result tables (CSV + Markdown) and JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _fmt(v: Any, digits: int) -> str:
    if isinstance(v, (float, np.floating)):
        if math.isnan(v):
            return "—"
        return f"{v:.{digits}f}"
    return str(v)


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra deps)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, digits) for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, out_dir: Path, name: str, digits: int = 3, title: str | None = None) -> Path:
    """Write ``name.csv`` and ``name.md`` into ``out_dir``; returns the CSV path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    df.to_csv(csv_path, index=False, lineterminator="\n")
    md = (f"# {title}\n\n" if title else "") + to_markdown(df, digits)
    (out_dir / f"{name}.md").write_text(md, encoding="utf-8", newline="\n")
    return csv_path


def write_json(obj: Any, path: Path) -> None:
    """Write JSON with sorted keys (NaN -> null)."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return None if math.isnan(float(x)) else float(x)
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, Path):
            return str(x)
        return x

    path.write_text(json.dumps(clean(obj), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
