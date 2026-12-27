"""Unified JSON envelope and JSON-safe serializer shared across CLI, graph, and MCP."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

EnvelopeStatus = Literal["ok", "failed", "error", "clarification_required"]

DEFAULT_MAX_ROWS = 50
DEFAULT_MAX_ITEMS = 200
DEFAULT_MAX_STR_CHARS = 4000


def to_json_safe(
    value: Any,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_items: int = DEFAULT_MAX_ITEMS,
    max_str_chars: int = DEFAULT_MAX_STR_CHARS,
    _depth: int = 0,
) -> tuple[Any, bool]:
    """Convert Python/Pandas/NumPy objects into strictly JSON-safe values with truncation flag."""
    if _depth > 8:
        return "<max_depth>", True

    if value is None or isinstance(value, bool):
        return value, False
    if value is pd.NaT:
        return None, False
    if isinstance(value, (np.bool_,)):
        return bool(value), False
    if isinstance(value, (int, np.integer)):
        return int(value), False
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None, False
        return fval, False
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None, False
        try:
            fval = float(value)
            if math.isfinite(fval):
                return fval, False
        except (OverflowError, ValueError):
            pass
        return str(value), False
    try:
        if not isinstance(value, (pd.DataFrame, pd.Series, np.ndarray, Mapping, list, tuple, set, frozenset)):
            if pd.isna(value):
                return None, False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date, dt.time)):
        return value.isoformat(), False
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(value)}>", False
    if isinstance(value, Path):
        return str(value), False
    if isinstance(value, str):
        if len(value) > max_str_chars:
            return value[:max_str_chars], True
        return value, False

    if isinstance(value, pd.DataFrame):
        clamped_rows = max(0, max_rows)
        truncated = len(value) > clamped_rows
        preview = value.head(clamped_rows)
        rows: list[dict[str, Any]] = []
        for record in preview.to_dict(orient="records"):
            safe_row: dict[str, Any] = {}
            for k, v in record.items():
                sv, st = to_json_safe(
                    v,
                    max_rows=max_rows,
                    max_items=max_items,
                    max_str_chars=max_str_chars,
                    _depth=_depth + 1,
                )
                safe_row[str(k)] = sv
                truncated = truncated or st
            rows.append(safe_row)
        return {
            "columns": [str(c) for c in value.columns],
            "rows": rows,
            "row_count": int(len(value)),
            "column_count": int(len(value.columns)),
            "truncated": truncated,
        }, truncated

    if isinstance(value, pd.Series):
        truncated = len(value) > max_items
        sliced = value.head(max_items)
        items: list[Any] = []
        for v in sliced.tolist():
            sv, st = to_json_safe(
                v,
                max_rows=max_rows,
                max_items=max_items,
                max_str_chars=max_str_chars,
                _depth=_depth + 1,
            )
            items.append(sv)
            truncated = truncated or st
        return {
            "name": None if value.name is None else str(value.name),
            "length": int(len(value)),
            "values": items,
            "truncated": truncated,
        }, truncated

    if isinstance(value, np.ndarray):
        flat_truncated = value.size > max_items
        sample = value.flat[:max_items] if flat_truncated else value.tolist()
        converted, nested_trunc = to_json_safe(
            list(sample) if flat_truncated else sample,
            max_rows=max_rows,
            max_items=max_items,
            max_str_chars=max_str_chars,
            _depth=_depth + 1,
        )
        return converted, flat_truncated or nested_trunc

    if isinstance(value, Mapping):
        truncated = len(value) > max_items
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= max_items:
                break
            sv, st = to_json_safe(
                v,
                max_rows=max_rows,
                max_items=max_items,
                max_str_chars=max_str_chars,
                _depth=_depth + 1,
            )
            out[str(k)] = sv
            truncated = truncated or st
        return out, truncated

    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        truncated = len(seq) > max_items
        out_list: list[Any] = []
        for item in seq[:max_items]:
            si, st = to_json_safe(
                item,
                max_rows=max_rows,
                max_items=max_items,
                max_str_chars=max_str_chars,
                _depth=_depth + 1,
            )
            out_list.append(si)
            truncated = truncated or st
        return out_list, truncated

    try:
        if pd.isna(value):
            return None, False
    except (TypeError, ValueError):
        pass

    text = str(value)
    if len(text) > max_str_chars:
        return text[:max_str_chars], True
    return text, False


def make_envelope(
    status: EnvelopeStatus,
    *,
    error: str | None = None,
    error_type: str | None = None,
    truncated: bool = False,
    code: str | None = None,
    stdout: str = "",
    stderr: str = "",
    result: Any = None,
    artifacts: list[str] | None = None,
    tables: list[dict[str, Any]] | None = None,
    clarification: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Construct a unified JSON-serializable tool envelope shared across CLI, graph, and MCP."""
    clamped_rows = max(0, max_rows)
    safe_result, result_truncated = to_json_safe(result, max_rows=clamped_rows)
    safe_meta, meta_truncated = to_json_safe(meta or {}, max_rows=clamped_rows)
    return {
        "status": status,
        "error": error,
        "error_type": error_type,
        "truncated": bool(truncated or result_truncated or meta_truncated),
        "code": code,
        "stdout": stdout,
        "stderr": stderr,
        "result": safe_result,
        "artifacts": list(artifacts or []),
        "tables": list(tables or []),
        "clarification": clarification,
        "meta": safe_meta,
    }


def envelope_exit_code(envelope: Mapping[str, Any]) -> int:
    """Map envelope status to CLI exit code: 0 for ok/clarification_required, 1 otherwise."""
    return 0 if envelope.get("status") in {"ok", "clarification_required"} else 1


def graph_result_to_envelope(
    state: Mapping[str, Any],
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Convert a LangGraph workflow result dict into the unified JSON envelope."""
    raw_status = str(state.get("status", "failed"))
    last_error_type = state.get("last_error_type")
    last_error_message = state.get("last_error_message")

    if raw_status == "succeeded":
        status: EnvelopeStatus = "ok"
        error = None
        error_type = None
    elif raw_status == "needs_clarification":
        status = "clarification_required"
        error = None
        error_type = None
    elif last_error_type == "INFRA_SANDBOX_ERROR" or raw_status == "error":
        status = "error"
        error = last_error_message or "Infrastructure error"
        error_type = str(last_error_type or "INFRA_SANDBOX_ERROR")
    else:
        status = "failed"
        error = last_error_message or f"Workflow ended with status '{raw_status}'"
        error_type = str(last_error_type or raw_status.upper())

    result_payload: Any = state.get("scalar_result")
    staged_path = state.get("staged_path")
    truncated = bool(
        state.get("stdout_truncated")
        or state.get("stderr_truncated")
        or state.get("result_truncated")
    )

    if result_payload is None and state.get("diff_report") is not None:
        result_payload = state.get("diff_report")

    clar_payload = state.get("clarification_required") if status == "clarification_required" else None
    meta: dict[str, Any] = {
        "thread_id": state.get("thread_id"),
        "caller_type": state.get("caller_type"),
        "proposal_id": state.get("proposal_id"),
        "staged_path": staged_path,
        "staged_sha256": state.get("staged_sha256"),
        "retry_count": int(state.get("retry_count", 0)),
        "circuit_breaker_tripped": bool(state.get("circuit_breaker_tripped", False)),
        "token_usage": state.get("token_usage") or {},
        "latency_seconds": state.get("latency_seconds", 0.0),
    }
    if state.get("diff_report") is not None:
        meta["diff_report"] = state.get("diff_report")

    return make_envelope(
        status,
        error=error,
        error_type=error_type,
        truncated=truncated,
        code=state.get("generated_code") or None,
        stdout=str(state.get("stdout") or ""),
        stderr=str(state.get("stderr") or state.get("last_traceback") or ""),
        result=result_payload,
        artifacts=list(state.get("artifacts") or []),
        tables=list(state.get("tables") or []),
        clarification=clar_payload,
        meta=meta,
        max_rows=max_rows,
    )
