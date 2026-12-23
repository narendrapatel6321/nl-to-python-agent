"""Host-side Arrow/Parquet profiler for dataset-agnostic metadata extraction."""

from __future__ import annotations

import errno
import os
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_STRING_SENTINELS: frozenset[str] = frozenset(
    {
        "",
        "n/a",
        "na",
        "n.a.",
        "null",
        "none",
        "nan",
        "-",
        "--",
        "?",
        "unknown",
        "missing",
        "tbd",
    }
)
DEFAULT_NUMERIC_SENTINELS: frozenset[int] = frozenset(
    {-999999, -99999, -9999, -999, 999, 9999, 99999, 999999}
)
PARQUET_MAGIC = b"PAR1"


class ValueCount(BaseModel):
    """Frequency entry for top-k values or sentinel candidates."""

    model_config = ConfigDict(frozen=True)

    value: str
    count: int = Field(ge=0)


class ShapeCluster(BaseModel):
    """Regex-shape cluster summary with format-preserving masked example."""

    model_config = ConfigDict(frozen=True)

    shape: str
    count: int = Field(ge=0)
    masked_example: str


class ColumnProfile(BaseModel):
    """Host-derived profile summary for a single Parquet column."""

    model_config = ConfigDict(frozen=True)

    name: str
    arrow_type: str
    row_count: int = Field(ge=0)
    null_count: int = Field(ge=0)
    non_null_count: int = Field(ge=0)
    distinct_estimate: int = Field(ge=0)
    top_k_values: list[ValueCount] = Field(default_factory=list)
    sentinel_candidates: list[ValueCount] = Field(default_factory=list)
    shape_clusters: list[ShapeCluster] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    """Complete host-derived profile of a Parquet dataset."""

    model_config = ConfigDict(frozen=True)

    path: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    columns: list[ColumnProfile] = Field(default_factory=list)
    sample_header_delimited: str = ""
    sample_rows_delimited: list[str] = Field(default_factory=list)


def open_regular_file_nofollow(path: Path) -> int:
    """Open an existing regular file with O_NOFOLLOW; reject symlinks and special files."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing to open symlink: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {path}")
        return fd
    except Exception:
        os.close(fd)
        raise


def mask_value_shape(value: str, *, max_length: int = 80) -> str:
    """Convert a raw string into a format-preserving masked shape token.

    Uppercase ASCII letters -> 'A', lowercase ASCII letters -> 'a', digits -> '9'.
    Separators and punctuation are preserved verbatim (e.g. '2026-12-23' -> '9999-99-99').
    """
    truncated = value[:max_length]
    out: list[str] = []
    for ch in truncated:
        if "A" <= ch <= "Z":
            out.append("A")
        elif "a" <= ch <= "z":
            out.append("a")
        elif "0" <= ch <= "9":
            out.append("9")
        else:
            out.append(ch)
    if len(value) > max_length:
        out.append("...")
    return "".join(out)


def _format_cell(value: Any, *, delimiter: str = "|", max_cell_chars: int = 80) -> str:
    if value is None:
        return "<NULL>"
    text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > max_cell_chars:
        text = text[: max_cell_chars - 3] + "..."
    if delimiter in text or '"' in text:
        escaped = text.replace('"', '""')
        return f'"{escaped}"'
    return text


def _is_sentinel_value(
    value: Any,
    string_sentinels: frozenset[str],
    numeric_sentinels: frozenset[int],
) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        try:
            if value == int(value) and int(value) in numeric_sentinels:
                return True
        except (OverflowError, ValueError):
            return False
        return False
    if isinstance(value, str):
        return value.strip().lower() in string_sentinels
    return False


def _stringify_value(value: Any, *, max_chars: int = 80) -> str:
    text = str(value)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def profile_parquet(
    path: Path | str,
    *,
    top_k: int = 5,
    top_shapes: int = 5,
    sample_rows: int = 3,
    delimiter: str = "|",
    batch_size: int = 10_000,
    max_unique_tracked: int = 50_000,
    string_sentinels: frozenset[str] = DEFAULT_STRING_SENTINELS,
    numeric_sentinels: frozenset[int] = DEFAULT_NUMERIC_SENTINELS,
) -> DatasetProfile:
    """Profile a Parquet file strictly on the host using PyArrow streaming batches."""
    file_path = Path(path)
    fd = open_regular_file_nofollow(file_path)
    os.close(fd)

    parquet_file = pq.ParquetFile(file_path)
    schema = parquet_file.schema_arrow
    col_names = list(schema.names)
    col_types = [str(schema.field(i).type) for i in range(len(col_names))]

    total_rows = 0
    null_counts = [0 for _ in col_names]
    value_counters: list[Counter[str]] = [Counter() for _ in col_names]
    sentinel_counters: list[Counter[str]] = [Counter() for _ in col_names]
    shape_counters: list[Counter[str]] = [Counter() for _ in col_names]
    shape_examples: list[dict[str, str]] = [{} for _ in col_names]
    samples: list[str] = []

    for batch in parquet_file.iter_batches(batch_size=batch_size):
        batch_len = batch.num_rows
        total_rows += batch_len

        py_cols: list[list[Any]] = []
        for i in range(len(col_names)):
            arr = batch.column(i)
            null_counts[i] += int(arr.null_count)
            col_values = arr.to_pylist()
            py_cols.append(col_values)

            val_counter = value_counters[i]
            sent_counter = sentinel_counters[i]
            shp_counter = shape_counters[i]
            shp_example = shape_examples[i]

            for v in col_values:
                if v is None:
                    continue
                if isinstance(v, (dict, list, bytes, bytearray)):
                    key = _stringify_value(v)
                else:
                    key = _stringify_value(v)

                if key in val_counter or len(val_counter) < max_unique_tracked:
                    val_counter[key] += 1

                if _is_sentinel_value(v, string_sentinels, numeric_sentinels):
                    sent_counter[key] += 1

                if isinstance(v, str) or (
                    not isinstance(v, bool)
                    and not isinstance(v, (dict, list, bytes, bytearray))
                    and pa.types.is_string(schema.field(i).type)
                ):
                    shape = mask_value_shape(str(v))
                    if shape in shp_counter or len(shp_counter) < max_unique_tracked:
                        shp_counter[shape] += 1
                        shp_example.setdefault(shape, shape)
                else:
                    raw_text = _stringify_value(v)
                    shape = mask_value_shape(raw_text)
                    if shape in shp_counter or len(shp_counter) < max_unique_tracked:
                        shp_counter[shape] += 1
                        shp_example.setdefault(shape, shape)

        if len(samples) < sample_rows and batch_len > 0:
            needed = min(sample_rows - len(samples), batch_len)
            for row_idx in range(needed):
                rendered = delimiter.join(
                    _format_cell(py_cols[col_idx][row_idx], delimiter=delimiter)
                    for col_idx in range(len(col_names))
                )
                samples.append(rendered)

    column_profiles: list[ColumnProfile] = []
    for i, name in enumerate(col_names):
        n_null = null_counts[i]
        non_null = total_rows - n_null
        top_k_items = [
            ValueCount(value=v, count=c)
            for v, c in value_counters[i].most_common(top_k)
        ]
        sentinel_items = [
            ValueCount(value=v, count=c)
            for v, c in sentinel_counters[i].most_common()
        ]
        shape_items = [
            ShapeCluster(
                shape=s,
                count=c,
                masked_example=shape_examples[i][s],
            )
            for s, c in shape_counters[i].most_common(top_shapes)
        ]
        column_profiles.append(
            ColumnProfile(
                name=name,
                arrow_type=col_types[i],
                row_count=total_rows,
                null_count=n_null,
                non_null_count=non_null,
                distinct_estimate=len(value_counters[i]),
                top_k_values=top_k_items,
                sentinel_candidates=sentinel_items,
                shape_clusters=shape_items,
            )
        )

    header = delimiter.join(_format_cell(name, delimiter=delimiter) for name in col_names)
    return DatasetProfile(
        path=str(file_path),
        row_count=total_rows,
        column_count=len(col_names),
        columns=column_profiles,
        sample_header_delimited=header,
        sample_rows_delimited=samples,
    )
