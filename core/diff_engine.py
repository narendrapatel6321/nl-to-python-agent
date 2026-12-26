"""Streaming Parquet before/after diff engine powered by bounded-memory DuckDB."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from core.fs_utils import dtype_matches, open_regular_file_nofollow


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class ColumnDiff(BaseModel):
    """Per-column diff metrics between canonical before and staged after Parquet files."""

    model_config = ConfigDict(frozen=True)

    column: str
    before_dtype: str | None = None
    after_dtype: str | None = None
    dtype_changed: bool = False
    compared_rows: int = Field(ge=0)
    changed_cells: int = Field(ge=0)
    pct_cells_changed: float = Field(ge=0.0, le=100.0)
    before_nulls: int = Field(ge=0)
    after_nulls: int = Field(ge=0)
    new_nulls_introduced: int = Field(ge=0)
    dtype_assertion_passed: bool = True
    dtype_assertion_error: str | None = None


class DiffSampleRow(BaseModel):
    """Sample row highlighting the worst-case before/after differences."""

    model_config = ConfigDict(frozen=True)

    row_key: str
    changed_columns: list[str] = Field(default_factory=list)
    changed_count: int = Field(ge=0)
    before: dict[str, str | None] = Field(default_factory=dict)
    after: dict[str, str | None] = Field(default_factory=dict)


class DiffReport(BaseModel):
    """Structured host-derived diff report between two Parquet snapshots."""

    model_config = ConfigDict(frozen=True)

    before_path: str
    after_path: str
    before_row_count: int = Field(ge=0)
    after_row_count: int = Field(ge=0)
    rows_added: int = Field(ge=0)
    rows_removed: int = Field(ge=0)
    matched_rows: int = Field(ge=0)
    added_columns: list[str] = Field(default_factory=list)
    removed_columns: list[str] = Field(default_factory=list)
    column_diffs: list[ColumnDiff] = Field(default_factory=list)
    worst_case_samples: list[DiffSampleRow] = Field(default_factory=list)
    all_dtype_assertions_passed: bool = True
    dtype_failures: list[str] = Field(default_factory=list)
    summary: str = ""


def _describe_parquet(con: duckdb.DuckDBPyConnection, path_literal: str) -> dict[str, str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({path_literal})").fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def _check_dtype_assertion(
    column: str,
    after_dtype: str | None,
    expectations: Mapping[str, str] | None,
) -> tuple[bool, str | None]:
    if not expectations or column not in expectations:
        return True, None
    expected = expectations[column].strip().upper()
    if after_dtype is None:
        return False, f"Column '{column}' missing after transform (expected {expected})"
    if dtype_matches(expected, after_dtype):
        return True, None
    actual = after_dtype.strip().upper()
    return False, f"Column '{column}' dtype '{actual}' does not match expected '{expected}'"


def _safe_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def diff_parquet(
    before_path: Path | str,
    after_path: Path | str,
    *,
    key_columns: Sequence[str] | None = None,
    memory_limit: str = "256MB",
    threads: int = 2,
    temp_directory: Path | None = None,
    max_sample_diffs: int = 5,
    dtype_expectations: Mapping[str, str] | None = None,
) -> DiffReport:
    """Compute a streaming DuckDB diff between two Parquet files under bounded memory."""
    before = Path(before_path)
    after = Path(after_path)

    for p in (before, after):
        fd = open_regular_file_nofollow(p)
        os.close(fd)

    before_lit = _quote_literal(str(before))
    after_lit = _quote_literal(str(after))

    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET memory_limit = {_quote_literal(memory_limit)}")
        con.execute(f"SET threads = {int(max(1, threads))}")
        if temp_directory is not None:
            temp_directory.mkdir(parents=True, exist_ok=True)
            con.execute(f"SET temp_directory = {_quote_literal(str(temp_directory))}")

        before_schema = _describe_parquet(con, before_lit)
        after_schema = _describe_parquet(con, after_lit)

        before_cols = list(before_schema.keys())
        after_cols = list(after_schema.keys())
        before_set = set(before_cols)
        after_set = set(after_cols)

        added_columns = [c for c in after_cols if c not in before_set]
        removed_columns = [c for c in before_cols if c not in after_set]
        common_columns = [c for c in before_cols if c in after_set]

        before_row_count = int(
            con.execute(f"SELECT COUNT(*) FROM read_parquet({before_lit})").fetchone()[0]
        )
        after_row_count = int(
            con.execute(f"SELECT COUNT(*) FROM read_parquet({after_lit})").fetchone()[0]
        )

        use_keys = bool(
            key_columns
            and all(k in before_set and k in after_set for k in key_columns)
        )

        if use_keys:
            assert key_columns is not None
            key_list = list(key_columns)
            part_cols = ", ".join(_quote_ident(k) for k in key_list)
            # Pair duplicate keys deterministically via input row order to prevent fanout.
            con.execute(
                f"CREATE TEMP VIEW _before_raw AS "
                f"SELECT row_number() OVER () AS _orig_rn, * FROM read_parquet({before_lit})"
            )
            con.execute(
                f"CREATE TEMP VIEW _after_raw AS "
                f"SELECT row_number() OVER () AS _orig_rn, * FROM read_parquet({after_lit})"
            )
            con.execute(
                f"CREATE TEMP VIEW _before_m AS "
                f"SELECT 1 AS _b_present, "
                f"row_number() OVER (PARTITION BY {part_cols} ORDER BY _orig_rn) AS _dup_rn, "
                f"* EXCLUDE (_orig_rn) FROM _before_raw"
            )
            con.execute(
                f"CREATE TEMP VIEW _after_m AS "
                f"SELECT 1 AS _a_present, "
                f"row_number() OVER (PARTITION BY {part_cols} ORDER BY _orig_rn) AS _dup_rn, "
                f"* EXCLUDE (_orig_rn) FROM _after_raw"
            )
            join_cond = " AND ".join(
                [
                    *(
                        f"b.{_quote_ident(k)} IS NOT DISTINCT FROM a.{_quote_ident(k)}"
                        for k in key_list
                    ),
                    "b._dup_rn = a._dup_rn",
                ]
            )
            key_expr = " || '|' || ".join(
                f"COALESCE(CAST(COALESCE(b.{_quote_ident(k)}, a.{_quote_ident(k)}) AS VARCHAR), '<NULL>')"
                for k in key_list
            )
            sort_expr = "_row_key"
            b_presence = "b._b_present IS NOT NULL"
            a_presence = "a._a_present IS NOT NULL"
            from_clause = f"_before_m b FULL OUTER JOIN _after_m a ON {join_cond}"
        else:
            key_list = []
            con.execute(
                f"CREATE TEMP VIEW _before_m AS "
                f"SELECT 1 AS _b_present, row_number() OVER () AS _rn, * FROM read_parquet({before_lit})"
            )
            con.execute(
                f"CREATE TEMP VIEW _after_m AS "
                f"SELECT 1 AS _a_present, row_number() OVER () AS _rn, * FROM read_parquet({after_lit})"
            )
            key_expr = "CAST(COALESCE(b._rn, a._rn) AS VARCHAR)"
            sort_expr = "COALESCE(b._rn, a._rn)"
            b_presence = "b._b_present IS NOT NULL"
            a_presence = "a._a_present IS NOT NULL"
            from_clause = "_before_m b FULL OUTER JOIN _after_m a ON b._rn = a._rn"

        counts_row = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE {b_presence} AND {a_presence}) AS matched,
                COUNT(*) FILTER (WHERE NOT ({b_presence}) AND {a_presence}) AS added,
                COUNT(*) FILTER (WHERE {b_presence} AND NOT ({a_presence})) AS removed
            FROM {from_clause}
            """
        ).fetchone()
        matched_rows = int(counts_row[0])
        rows_added = int(counts_row[1])
        rows_removed = int(counts_row[2])

        before_nulls_map: dict[str, int] = {}
        if before_cols:
            exprs = ", ".join(
                f"COUNT(*) FILTER (WHERE {_quote_ident(c)} IS NULL)" for c in before_cols
            )
            row = con.execute(f"SELECT {exprs} FROM read_parquet({before_lit})").fetchone()
            before_nulls_map = {c: int(row[idx]) for idx, c in enumerate(before_cols)}

        after_nulls_map: dict[str, int] = {}
        if after_cols:
            exprs = ", ".join(
                f"COUNT(*) FILTER (WHERE {_quote_ident(c)} IS NULL)" for c in after_cols
            )
            row = con.execute(f"SELECT {exprs} FROM read_parquet({after_lit})").fetchone()
            after_nulls_map = {c: int(row[idx]) for idx, c in enumerate(after_cols)}

        column_diffs: list[ColumnDiff] = []
        dtype_failures: list[str] = []

        # Metrics for common columns in a single streaming aggregation query
        common_changed_map: dict[str, tuple[int, int]] = {}
        if common_columns and matched_rows > 0:
            agg_parts: list[str] = []
            for c in common_columns:
                qc = _quote_ident(c)
                if before_schema[c] != after_schema[c]:
                    b_expr = f"CAST(b.{qc} AS VARCHAR)"
                    a_expr = f"CAST(a.{qc} AS VARCHAR)"
                else:
                    b_expr = f"b.{qc}"
                    a_expr = f"a.{qc}"
                agg_parts.append(
                    f"COUNT(*) FILTER (WHERE {b_presence} AND {a_presence} AND {b_expr} IS DISTINCT FROM {a_expr})"
                )
                agg_parts.append(
                    f"COUNT(*) FILTER (WHERE {b_presence} AND {a_presence} AND b.{qc} IS NOT NULL AND a.{qc} IS NULL)"
                )
            agg_row = con.execute(
                f"SELECT {', '.join(agg_parts)} FROM {from_clause}"
            ).fetchone()
            for idx, c in enumerate(common_columns):
                common_changed_map[c] = (int(agg_row[idx * 2]), int(agg_row[idx * 2 + 1]))

        ordered_all_cols = list(before_cols) + added_columns
        for c in ordered_all_cols:
            b_dtype = before_schema.get(c)
            a_dtype = after_schema.get(c)
            dtype_changed = b_dtype is not None and a_dtype is not None and b_dtype != a_dtype
            b_nulls = before_nulls_map.get(c, 0)
            a_nulls = after_nulls_map.get(c, 0)

            if c in common_changed_map:
                changed_cells, new_nulls = common_changed_map[c]
                compared = matched_rows
                pct = (changed_cells / compared * 100.0) if compared > 0 else 0.0
            elif c in added_columns:
                compared = after_row_count
                changed_cells = after_row_count
                pct = 100.0 if after_row_count > 0 else 0.0
                new_nulls = a_nulls
            else:
                compared = before_row_count
                changed_cells = before_row_count
                pct = 100.0 if before_row_count > 0 else 0.0
                new_nulls = 0

            passed, err = _check_dtype_assertion(c, a_dtype, dtype_expectations)
            if not passed and err is not None:
                dtype_failures.append(err)

            column_diffs.append(
                ColumnDiff(
                    column=c,
                    before_dtype=b_dtype,
                    after_dtype=a_dtype,
                    dtype_changed=dtype_changed,
                    compared_rows=compared,
                    changed_cells=changed_cells,
                    pct_cells_changed=round(pct, 4),
                    before_nulls=b_nulls,
                    after_nulls=a_nulls,
                    new_nulls_introduced=new_nulls,
                    dtype_assertion_passed=passed,
                    dtype_assertion_error=err,
                )
            )

        # Also check expectations referencing columns completely absent from both files
        if dtype_expectations:
            seen_cols = set(ordered_all_cols)
            for col_name in dtype_expectations:
                if col_name not in seen_cols:
                    passed, err = _check_dtype_assertion(col_name, None, dtype_expectations)
                    if not passed and err is not None:
                        dtype_failures.append(err)

        worst_samples: list[DiffSampleRow] = []
        if common_columns and matched_rows > 0 and max_sample_diffs > 0:
            diff_terms: list[str] = []
            select_cols: list[str] = [f"{key_expr} AS _row_key", f"{sort_expr} AS _sort_key"]
            for idx, c in enumerate(common_columns):
                qc = _quote_ident(c)
                if before_schema[c] != after_schema[c]:
                    b_expr = f"CAST(b.{qc} AS VARCHAR)"
                    a_expr = f"CAST(a.{qc} AS VARCHAR)"
                else:
                    b_expr = f"b.{qc}"
                    a_expr = f"a.{qc}"
                is_diff = f"({b_expr} IS DISTINCT FROM {a_expr})"
                diff_terms.append(f"(CASE WHEN {is_diff} THEN 1 ELSE 0 END)")
                select_cols.append(f"CAST(b.{qc} AS VARCHAR) AS _b_{idx}")
                select_cols.append(f"CAST(a.{qc} AS VARCHAR) AS _a_{idx}")
                select_cols.append(f"{is_diff} AS _d_{idx}")
            changed_sum_expr = " + ".join(diff_terms)
            sample_sql = f"""
                SELECT {changed_sum_expr} AS _diff_count, {', '.join(select_cols)}
                FROM {from_clause}
                WHERE {b_presence} AND {a_presence} AND ({changed_sum_expr}) > 0
                ORDER BY _diff_count DESC, _sort_key ASC
                LIMIT {int(max_sample_diffs)}
            """
            for row in con.execute(sample_sql).fetchall():
                diff_count = int(row[0])
                row_key = str(row[1])
                before_vals: dict[str, str | None] = {}
                after_vals: dict[str, str | None] = {}
                changed_cols_row: list[str] = []
                for idx, c in enumerate(common_columns):
                    b_val = _safe_str(row[3 + idx * 3])
                    a_val = _safe_str(row[4 + idx * 3])
                    if bool(row[5 + idx * 3]):
                        changed_cols_row.append(c)
                        before_vals[c] = b_val
                        after_vals[c] = a_val
                worst_samples.append(
                    DiffSampleRow(
                        row_key=row_key,
                        changed_columns=changed_cols_row,
                        changed_count=diff_count,
                        before=before_vals,
                        after=after_vals,
                    )
                )

        summary = (
            f"Rows: {before_row_count} -> {after_row_count} "
            f"(+{rows_added}/-{rows_removed}, matched={matched_rows}); "
            f"Columns: +{len(added_columns)}/-{len(removed_columns)}; "
            f"Dtype assertions: {'PASS' if not dtype_failures else 'FAIL'}"
        )
        return DiffReport(
            before_path=str(before),
            after_path=str(after),
            before_row_count=before_row_count,
            after_row_count=after_row_count,
            rows_added=rows_added,
            rows_removed=rows_removed,
            matched_rows=matched_rows,
            added_columns=added_columns,
            removed_columns=removed_columns,
            column_diffs=column_diffs,
            worst_case_samples=worst_samples,
            all_dtype_assertions_passed=not dtype_failures,
            dtype_failures=dtype_failures,
            summary=summary,
        )
    finally:
        con.close()
