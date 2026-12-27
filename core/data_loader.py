"""Safe multi-format tabular dataset loader (Parquet, CSV, TSV, JSON, JSONL)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from core.fs_utils import open_regular_file_nofollow

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".parquet", ".csv", ".tsv", ".json", ".jsonl"})


def detect_format(path: Path | str) -> str:
    """Return canonical lowercase format name for a supported data file path."""
    suffix = Path(path).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported data format '{suffix or '(none)'}'. Supported: {supported}")
    return suffix.lstrip(".")


def load_dataframe(
    path: Path | str,
    *,
    nrows: int | None = None,
    keep_default_na: bool = True,
) -> pd.DataFrame:
    """Load a regular data file via O_NOFOLLOW into a Pandas DataFrame."""
    if nrows is not None and nrows < 0:
        raise ValueError("nrows must be >= 0")
    file_path = Path(path)
    fmt = detect_format(file_path)
    fd = open_regular_file_nofollow(file_path)
    with os.fdopen(fd, "rb") as handle:
        if fmt == "parquet":
            df = pd.read_parquet(handle)
            return df.head(nrows) if nrows is not None else df
        if fmt == "csv":
            return pd.read_csv(handle, nrows=nrows, keep_default_na=keep_default_na)
        if fmt == "tsv":
            return pd.read_csv(handle, sep="\t", nrows=nrows, keep_default_na=keep_default_na)
        if fmt == "jsonl":
            df = pd.read_json(handle, lines=True)
            return df.head(nrows) if nrows is not None else df
        if fmt == "json":
            df = pd.read_json(handle)
            return df.head(nrows) if nrows is not None else df
    raise ValueError(f"Unsupported format: {fmt}")


def table_summary_from_df(
    df: pd.DataFrame,
    *,
    name: str,
    path: str | None = None,
) -> dict[str, Any]:
    """Build a compact table schema summary dict suitable for the unified envelope."""
    return {
        "name": name,
        "path": path,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [
            {
                "name": str(col),
                "dtype": str(df.iloc[:, idx].dtype),
                "null_count": int(df.iloc[:, idx].isna().sum()),
            }
            for idx, col in enumerate(df.columns)
        ],
    }


def file_fingerprint(path: Path | str) -> str:
    """Return a cheap stat-based fingerprint for stale-profile detection."""
    resolved = Path(path).resolve()
    st = os.stat(resolved)
    return f"{resolved}|{st.st_size}|{st.st_mtime_ns}"
