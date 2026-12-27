"""Pipeline nodes (interpret, confirm, generate, guard, execute) enforcing dual-caller HITL and bounded self-healing."""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langgraph.types import interrupt

from core.ast_guard import check_code
from core.config import LLMClient, LLMClientError
from core.contracts import (
    MAX_RETRIES_INFRA,
    MAX_RETRIES_SEMANTIC,
    RETRY_CLASS,
    ErrorTaxonomy,
    IntentInterpretation,
    RawOutcome,
    RetryClass,
    classify,
    error_signature,
)
from core.data_loader import file_fingerprint
from core.engine import SandboxEngine
from core.profiler import DatasetProfile, profile_dataset
from src.state import AgentState

InterpretFn = Callable[[AgentState, DatasetProfile], IntentInterpretation]
GenerateFn = Callable[[AgentState], str | tuple[str, dict[str, int]]]

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SLASH_DATE_SHAPE_RE = re.compile(r"^99/99/9999$")
_VAGUE_QUERY_TERMS = frozenset(
    {"clean it", "analyze", "analyse", "fix it", "do the thing", "summarize data", "process this"}
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _strip_code_fences(text: str) -> str:
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip() + "\n"
    cleaned = text.strip()
    return (cleaned + "\n") if cleaned else ""


def _extract_json_object(text: str) -> dict[str, Any]:
    match = _JSON_FENCE_RE.search(text)
    candidate = match.group(1).strip() if match else text.strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as first_exc:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                raise ValueError(f"LLM intent response was not valid JSON: {first_exc}") from first_exc
        else:
            raise ValueError(f"LLM intent response was not valid JSON: {first_exc}") from first_exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM intent response must be a JSON object")
    return parsed


def _compact_profile_for_prompt(
    profile_dict: dict[str, Any],
    *,
    max_columns: int = 40,
    max_top_k: int = 3,
    max_sample_rows: int = 2,
) -> str:
    """Serialize a bounded, always-valid JSON summary of a DatasetProfile."""
    raw_cols = list(profile_dict.get("columns") or [])
    compact_cols = [
        {
            "name": c.get("name"),
            "arrow_type": c.get("arrow_type"),
            "null_count": c.get("null_count"),
            "distinct_estimate": c.get("distinct_estimate"),
            "top_k_values": list(c.get("top_k_values") or [])[:max_top_k],
            "sentinel_candidates": list(c.get("sentinel_candidates") or [])[:max_top_k],
            "shape_clusters": list(c.get("shape_clusters") or [])[:max_top_k],
        }
        for c in raw_cols[:max_columns]
    ]
    payload: dict[str, Any] = {
        "row_count": profile_dict.get("row_count"),
        "column_count": profile_dict.get("column_count"),
        "columns_omitted": max(0, len(raw_cols) - len(compact_cols)),
        "columns": compact_cols,
        "sample_header_delimited": profile_dict.get("sample_header_delimited", ""),
        "sample_rows_delimited": list(profile_dict.get("sample_rows_delimited") or [])[:max_sample_rows],
    }
    return json.dumps(payload, indent=2)


def _append_trace(state: AgentState, node: str, detail: str, **extra: Any) -> list[dict[str, Any]]:
    trace = list(state.get("execution_trace") or [])
    entry: dict[str, Any] = {
        "node": node,
        "timestamp": _utc_now(),
        "detail": detail,
        "retry_count": int(state.get("retry_count", 0)),
    }
    entry.update(extra)
    trace.append(entry)
    return trace


def _merge_tokens(existing: dict[str, int] | None, delta: dict[str, int] | None) -> dict[str, int]:
    base = dict(existing or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    if not delta:
        return base
    prompt = base.get("prompt_tokens", 0) + int(delta.get("prompt_tokens", 0))
    completion = base.get("completion_tokens", 0) + int(delta.get("completion_tokens", 0))
    total = base.get("total_tokens", 0) + int(
        delta.get("total_tokens", int(delta.get("prompt_tokens", 0)) + int(delta.get("completion_tokens", 0)))
    )
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _heuristic_interpret(state: AgentState, profile: DatasetProfile) -> IntentInterpretation:
    """Deterministic host-grounded intent interpreter used when no LLM client is injected."""
    query = state["query"].strip()
    lower_q = query.lower()
    caller_type = state.get("caller_type", "human")
    human_response = state.get("human_response")

    matched_cols = [
        col.name for col in profile.columns if col.name.lower() in lower_q
    ]
    ambiguities: list[str] = []
    questions: list[str] = []
    date_hint: Literal["DMY", "MDY", "ISO", "unknown"] | None = None

    if not human_response:
        asks_about_date = bool(re.search(r"\bdates?\b", lower_q))
        for col in profile.columns:
            has_slash_date = any(_SLASH_DATE_SHAPE_RE.match(sc.shape) for sc in col.shape_clusters)
            col_mentioned = col.name.lower() in lower_q
            if has_slash_date and (col_mentioned or asks_about_date):
                if "dd/mm" not in lower_q and "mm/dd" not in lower_q and "dmy" not in lower_q and "mdy" not in lower_q:
                    ambiguities.append(f"Column '{col.name}' has ambiguous slash dates (DD/MM vs MM/DD).")
                    questions.append(f"Are dates in column '{col.name}' formatted as DD/MM/YYYY or MM/DD/YYYY?")
                    date_hint = "unknown"

        normalized_q = re.sub(r"[^\w\s]", "", lower_q).strip()
        if normalized_q in _VAGUE_QUERY_TERMS:
            ambiguities.append("Query does not specify a concrete target metric, column, or transformation.")
            questions.append("Which columns and transformation/metric should be computed?")

    requires_clarification = bool(ambiguities)
    summary = (
        f"I will run the requested analysis ('{query}') on {profile.row_count} rows "
        f"across {profile.column_count} columns"
        + (f", focusing on {', '.join(matched_cols)}." if matched_cols else ".")
    )
    assumptions: list[str] = []
    if human_response:
        assumptions.append(f"Caller clarification: {human_response}")

    return IntentInterpretation(
        original_query=query,
        objective=query,
        target_columns=matched_cols,
        assumptions=assumptions,
        ambiguities=ambiguities,
        date_format_hint=date_hint,
        requires_clarification=requires_clarification,
        clarification_questions=questions,
        in_my_own_words=summary,
        caller_type=caller_type,
        confidence=0.45 if requires_clarification else 0.9,
    )


def _llm_interpret(llm_client: LLMClient, state: AgentState, profile: DatasetProfile) -> IntentInterpretation:
    system_prompt = (
        "You are a careful analytics planner. Return ONLY a JSON object with keys: "
        "objective (str), target_columns (list[str]), assumptions (list[str]), "
        "ambiguities (list[str]), date_format_hint ('DMY'|'MDY'|'ISO'|'unknown'|null), "
        "requires_clarification (bool), clarification_questions (list[str]), "
        "in_my_own_words (str), confidence (float 0..1).\n"
        "Set requires_clarification=true (with concrete ambiguities and clarification_questions) whenever:\n"
        "- The query asks to parse/filter/group a date column whose shape_clusters show '99/99/9999' "
        "and neither the query nor clarification specifies DD/MM vs MM/DD (DMY vs MDY).\n"
        "- The request is vague or underspecified (e.g., 'clean it', 'fix it', 'analyze', no target metric or column).\n"
        "- The query asks to remove outliers, fix bad values, drop invalid rows, or deduplicate duplicates "
        "without specifying a concrete rule/threshold/tiebreaker (e.g., keep first/last/latest).\n"
        "When the query already gives explicit columns and rules (including explicit DD/MM/YYYY or MM/DD/YYYY "
        "or keep-first dedup), set requires_clarification=false."
    )
    profile_summary = _compact_profile_for_prompt(profile.model_dump())
    user_prompt = (
        f"Query: {state['query']}\n"
        f"Human clarification (if any): {state.get('human_response') or 'None'}\n"
        f"Dataset profile:\n{profile_summary}\n"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw_text = llm_client.complete(messages)
    try:
        parsed = _extract_json_object(raw_text)
    except ValueError:
        retry_text = llm_client.complete(
            [
                *messages,
                {"role": "assistant", "content": raw_text},
                {"role": "user", "content": "Return ONLY a valid JSON object with the required keys."},
            ]
        )
        parsed = _extract_json_object(retry_text)
    raw_conf = parsed.get("confidence")
    confidence = 0.5 if raw_conf is None else max(0.0, min(1.0, float(raw_conf)))

    ambiguities = list(parsed.get("ambiguities") or [])
    questions = list(parsed.get("clarification_questions") or [])
    requires_clarification = bool(parsed.get("requires_clarification", False))
    date_format_hint = parsed.get("date_format_hint")

    # Preserve deterministic host-detected ambiguities (slash dates, bare vague prompts) if the LLM missed them.
    if not state.get("human_response"):
        host_check = _heuristic_interpret(state, profile)
        if host_check.requires_clarification:
            requires_clarification = True
            for amb in host_check.ambiguities:
                if amb not in ambiguities:
                    ambiguities.append(amb)
            for q in host_check.clarification_questions:
                if q not in questions:
                    questions.append(q)
            if host_check.date_format_hint == "unknown":
                date_format_hint = "unknown"
            confidence = min(confidence, host_check.confidence)

    return IntentInterpretation(
        original_query=state["query"],
        objective=str(parsed.get("objective") or state["query"]),
        target_columns=list(parsed.get("target_columns") or []),
        assumptions=list(parsed.get("assumptions") or []),
        ambiguities=ambiguities,
        date_format_hint=date_format_hint,
        requires_clarification=requires_clarification,
        clarification_questions=questions,
        in_my_own_words=str(parsed.get("in_my_own_words") or state["query"]),
        caller_type=state.get("caller_type", "human"),
        confidence=confidence,
    )


def _llm_generate(llm_client: LLMClient, state: AgentState) -> tuple[str, dict[str, int]]:
    require_parquet = bool(state.get("require_parquet_output", True))
    if require_parquet:
        output_rule = (
            "An input DataFrame named `df` is preloaded. Assign your final output DataFrame to `result_df`. "
        )
    else:
        output_rule = (
            "An input DataFrame named `df` is preloaded (`pd` and `np` are NOT preloaded — import them explicitly). "
            "Assign your final answer (dict/scalar/list) to `result` and also print any requested formatted output. "
            "Only assign `result_df` if the task asks for a transformed table. "
        )
    system_prompt = (
        "Generate ONLY safe, standalone Python/Pandas code. "
        "Allowed imports ONLY: pandas, numpy, scipy, math, statistics, matplotlib, datetime, re, sklearn, statsmodels "
        "(no sklearn.datasets/externals or statsmodels.datasets/joblib). "
        "Do NOT import os, sys, io, time, subprocess, socket, pathlib, use wildcard imports, call open/eval/exec/__import__/type, "
        "or call file I/O or query methods (read_csv, to_csv, to_parquet, query, etc.). "
        "Use the string 'object' (not bare `object`) for dtypes such as select_dtypes(include='object') or astype('object'). "
        f"{output_rule}"
        "Output pure Python code only."
    )
    profile_json = _compact_profile_for_prompt(state.get("dataset_profile") or {})
    intent_dict = dict(state.get("intent") or {})
    intent_json = json.dumps(
        {
            "objective": intent_dict.get("objective"),
            "target_columns": intent_dict.get("target_columns") or [],
            "assumptions": intent_dict.get("assumptions") or [],
            "date_format_hint": intent_dict.get("date_format_hint"),
        },
        indent=2,
    )
    feedback = ""
    if state.get("last_error_type"):
        feedback = (
            f"\nPREVIOUS ATTEMPT FAILED (retry {state.get('retry_count', 0)}/{state.get('max_retries', 3)}):\n"
            f"Error type: {state.get('last_error_type')}\n"
            f"Message: {state.get('last_error_message')}\n"
            f"Traceback:\n{state.get('last_traceback') or state.get('last_error_message')}\n"
            f"Previous code:\n{state.get('generated_code')}\n"
            "Fix the exact error above and return corrected code.\n"
        )
    user_prompt = (
        f"Query: {state['query']}\n"
        f"Clarification: {state.get('human_response') or 'None'}\n"
        f"Intent:\n{intent_json}\n"
        f"Dataset profile:\n{profile_json}\n"
        f"{feedback}"
    )
    response = llm_client.chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    choices = response.get("choices") or []
    if not choices:
        raise LLMClientError("LLM response contained no choices")
    raw_content = (choices[0].get("message") or {}).get("content")
    content = raw_content if isinstance(raw_content, str) else ""
    usage = response.get("usage") or {}
    token_delta = {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }
    return _strip_code_fences(content), token_delta


@dataclass
class PipelineDeps:
    """Injected runtime dependencies for the 5-node LangGraph workflow."""

    engine: SandboxEngine
    llm_client: LLMClient | None = None
    interpret_fn: InterpretFn | None = None
    generate_fn: GenerateFn | None = None
    max_retries: int = MAX_RETRIES_SEMANTIC


def make_nodes(deps: PipelineDeps) -> dict[str, Callable[[AgentState], dict[str, Any]]]:
    """Create the 5 pipeline node callables bound to `deps`."""

    def interpret(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        raw_profile = state.get("dataset_profile")
        current_fp = file_fingerprint(state["dataset_path"])
        if raw_profile and state.get("dataset_fingerprint") == current_fp:
            profile = DatasetProfile.model_validate(raw_profile)
        else:
            profile = profile_dataset(state["dataset_path"])

        if state.get("skip_interpret"):
            intent = IntentInterpretation(
                original_query=state["query"],
                objective=state["query"],
                target_columns=[c.name for c in profile.columns],
                requires_clarification=False,
                in_my_own_words=state["query"],
                caller_type=state.get("caller_type", "llm"),
                confidence=1.0,
            )
        elif deps.interpret_fn is not None:
            intent = deps.interpret_fn(state, profile)
        elif deps.llm_client is not None:
            intent = _llm_interpret(deps.llm_client, state, profile)
        else:
            intent = _heuristic_interpret(state, profile)

        elapsed = float(state.get("latency_seconds", 0.0)) + (time.monotonic() - t0)
        tables = [
            {
                "name": Path(state["dataset_path"]).stem,
                "path": state["dataset_path"],
                "row_count": profile.row_count,
                "column_count": profile.column_count,
            }
        ]
        return {
            "dataset_fingerprint": current_fp,
            "dataset_profile": profile.model_dump(),
            "tables": tables,
            "intent": intent.model_dump(),
            "latency_seconds": elapsed,
            "execution_trace": _append_trace(
                state,
                "interpret",
                f"requires_clarification={intent.requires_clarification}",
            ),
        }

    def confirm(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        intent = IntentInterpretation.model_validate(state["intent"])
        caller_type = state.get("caller_type", "human")
        elapsed_base = float(state.get("latency_seconds", 0.0))

        # Clear query bypass or already confirmed by human
        if not intent.requires_clarification or state.get("human_confirmed"):
            return {
                "clarification_required": None,
                "latency_seconds": elapsed_base + (time.monotonic() - t0),
                "execution_trace": _append_trace(
                    state,
                    "confirm",
                    "bypass" if not intent.requires_clarification else "already_confirmed",
                ),
            }

        # LLM callers return immediately instead of waiting for interactive input.
        if caller_type == "llm":
            clar = intent.to_clarification_required()
            assert clar is not None
            return {
                "clarification_required": clar.model_dump(),
                "status": "needs_clarification",
                "latency_seconds": elapsed_base + (time.monotonic() - t0),
                "execution_trace": _append_trace(
                    state,
                    "confirm",
                    "returned_clarification_required_non_blocking",
                ),
            }

        # Human caller: pause via LangGraph interrupt() with "In My Own Words" Spec Card
        profile_dict = state.get("dataset_profile") or {}
        spec_card = {
            "title": "In My Own Words",
            "in_my_own_words": intent.in_my_own_words or intent.objective,
            "objective": intent.objective,
            "target_columns": intent.target_columns,
            "assumptions": intent.assumptions,
            "ambiguities": intent.ambiguities,
            "questions": intent.clarification_questions,
            "dataset_summary": {
                "row_count": profile_dict.get("row_count"),
                "column_count": profile_dict.get("column_count"),
            },
        }
        human_answer = interrupt(spec_card)
        answer_str = str(human_answer).strip() if human_answer is not None else ""
        updated_intent = intent.model_copy(
            update={
                "requires_clarification": False,
                "assumptions": [*intent.assumptions, f"Confirmed: {answer_str}" if answer_str else "Confirmed as proposed"],
            }
        )
        return {
            "human_confirmed": True,
            "human_response": answer_str,
            "intent": updated_intent.model_dump(),
            "clarification_required": None,
            "latency_seconds": elapsed_base + (time.monotonic() - t0),
            "execution_trace": _append_trace(
                state,
                "confirm",
                "human_resumed",
                response=answer_str,
            ),
        }

    def generate(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        token_delta: dict[str, int] | None = None
        if deps.generate_fn is not None:
            out = deps.generate_fn(state)
            if isinstance(out, tuple):
                code, token_delta = out
            else:
                code = out
        elif deps.llm_client is not None:
            code, token_delta = _llm_generate(deps.llm_client, state)
        else:
            raise RuntimeError("Neither generate_fn nor llm_client is configured for generate node")

        elapsed = float(state.get("latency_seconds", 0.0)) + (time.monotonic() - t0)
        return {
            "generated_code": code,
            "token_usage": _merge_tokens(state.get("token_usage"), token_delta),
            "latency_seconds": elapsed,
            "execution_trace": _append_trace(
                state,
                "generate",
                f"generated_chars={len(code)}",
                after_error=state.get("last_error_type"),
            ),
        }

    def guard(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        code = state.get("generated_code", "")
        result = check_code(code)
        elapsed = float(state.get("latency_seconds", 0.0)) + (time.monotonic() - t0)

        if result.allowed:
            return {
                "guard_allowed": True,
                "guard_violations": [],
                "guard_syntax_error": False,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(state, "guard", "allowed"),
            }

        violations = [v.model_dump() for v in result.violations]
        summary = "; ".join(v.message for v in result.violations)
        if result.syntax_error:
            raw = RawOutcome(exit_code=1, syntax_error=True, stderr=summary)
        else:
            raw = RawOutcome(
                exit_code=1,
                disallowed_operation=True,
                disallowed_reason=summary,
                stderr=f"DISALLOWED_OPERATION: {summary}",
            )
        err_type, err_msg = classify(raw)
        assert err_type is not None
        sig = error_signature(err_type, err_msg)
        seen_sigs = list(state.get("error_signatures") or [])

        # Policy/AST violations fail fast without retrying.
        if not result.syntax_error:
            seen_sigs.append(sig)
            return {
                "guard_allowed": False,
                "guard_violations": violations,
                "guard_syntax_error": False,
                "status": "disallowed",
                "last_error_type": err_type.value,
                "last_error_message": err_msg,
                "last_error_signature": sig,
                "last_traceback": summary,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "guard",
                    f"rejected:{err_type.value}",
                    signature=sig,
                ),
            }

        # Syntax errors are semantic and retryable up to max_retries (unless circuit-broken).
        if sig in seen_sigs:
            seen_sigs.append(sig)
            return {
                "guard_allowed": False,
                "guard_violations": violations,
                "guard_syntax_error": True,
                "status": "circuit_broken",
                "circuit_breaker_tripped": True,
                "last_error_type": err_type.value,
                "last_error_message": err_msg,
                "last_error_signature": sig,
                "last_traceback": summary,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "guard",
                    f"circuit_breaker_tripped:{err_type.value}",
                    signature=sig,
                ),
            }

        seen_sigs.append(sig)
        current_retries = int(state.get("retry_count", 0))
        effective_max = min(int(state.get("max_retries", deps.max_retries)), MAX_RETRIES_SEMANTIC)
        if current_retries >= effective_max:
            return {
                "guard_allowed": False,
                "guard_violations": violations,
                "guard_syntax_error": True,
                "status": "failed",
                "last_error_type": err_type.value,
                "last_error_message": err_msg,
                "last_error_signature": sig,
                "last_traceback": summary,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "guard",
                    f"retries_exhausted:{err_type.value}",
                    signature=sig,
                ),
            }

        next_retry = current_retries + 1
        return {
            "guard_allowed": False,
            "guard_violations": violations,
            "guard_syntax_error": True,
            "status": "running",
            "retry_count": next_retry,
            "last_error_type": err_type.value,
            "last_error_message": err_msg,
            "last_error_signature": sig,
            "last_traceback": summary,
            "error_signatures": seen_sigs,
            "latency_seconds": elapsed,
            "execution_trace": _append_trace(
                state,
                "guard",
                f"retry_{next_retry}:{err_type.value}",
                signature=sig,
            ),
        }

    def execute(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        prop = deps.engine.propose(
            state.get("generated_code", ""),
            state["dataset_path"],
            caller_type=state.get("caller_type", "human"),
            pre_approved=bool(state.get("pre_approved", False)),
            key_columns=state.get("key_columns"),
            dtype_expectations=state.get("dtype_expectations"),
            compute_diff=bool(state.get("compute_diff", True)),
            require_parquet_output=bool(state.get("require_parquet_output", True)),
        )
        elapsed = float(state.get("latency_seconds", 0.0)) + (time.monotonic() - t0)

        if prop.status == "STAGED":
            exec_ok = prop.exec_success
            return {
                "proposal_id": prop.proposal_id,
                "staged_path": prop.staged_path,
                "staged_sha256": prop.staged_sha256,
                "diff_report": prop.diff_report.model_dump() if prop.diff_report else None,
                "scalar_result": exec_ok.scalar_result if exec_ok else None,
                "result_truncated": bool(exec_ok.result_truncated) if exec_ok else False,
                "stdout": exec_ok.stdout if exec_ok else "",
                "stderr": exec_ok.stderr if exec_ok else "",
                "stdout_truncated": bool(exec_ok.stdout_truncated) if exec_ok else False,
                "stderr_truncated": bool(exec_ok.stderr_truncated) if exec_ok else False,
                "artifacts": list(exec_ok.artifacts) if exec_ok else [],
                "status": "succeeded",
                "last_error_type": None,
                "last_error_message": None,
                "last_error_signature": None,
                "last_traceback": None,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "execute",
                    "staged_success",
                    proposal_id=prop.proposal_id,
                ),
            }

        failure = prop.exec_failure
        assert failure is not None
        err_type = failure.error_type
        err_sig = failure.signature
        traceback_text = failure.stderr or failure.message
        seen_sigs = list(state.get("error_signatures") or [])

        if prop.status == "POLICY_DENIED" or RETRY_CLASS[err_type] == RetryClass.TERMINAL:
            seen_sigs.append(err_sig)
            return {
                "proposal_id": prop.proposal_id,
                "status": "policy_denied" if prop.status == "POLICY_DENIED" else "failed",
                "last_error_type": err_type.value,
                "last_error_message": failure.message,
                "last_error_signature": err_sig,
                "last_traceback": traceback_text,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "execute",
                    f"terminal:{err_type.value}",
                    signature=err_sig,
                ),
            }

        # Retry transient infra errors directly on execute (same code) without tripping the semantic breaker.
        is_deterministic_diff_err = bool(
            failure.raw_host_error and failure.raw_host_error.startswith("DIFF_ENGINE_FAILED:")
        )
        if RETRY_CLASS[err_type] == RetryClass.INFRA and not is_deterministic_diff_err:
            seen_sigs.append(err_sig)
            current_infra = int(state.get("infra_retry_count", 0))
            if current_infra >= MAX_RETRIES_INFRA:
                return {
                    "proposal_id": prop.proposal_id,
                    "status": "failed",
                    "last_error_type": err_type.value,
                    "last_error_message": failure.message,
                    "last_error_signature": err_sig,
                    "last_traceback": traceback_text,
                    "error_signatures": seen_sigs,
                    "latency_seconds": elapsed,
                    "execution_trace": _append_trace(
                        state,
                        "execute",
                        f"infra_retries_exhausted:{err_type.value}",
                        signature=err_sig,
                    ),
                }
            next_infra = current_infra + 1
            return {
                "proposal_id": prop.proposal_id,
                "status": "running",
                "infra_retry_count": next_infra,
                "last_error_type": err_type.value,
                "last_error_message": failure.message,
                "last_error_signature": err_sig,
                "last_traceback": traceback_text,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "execute",
                    f"infra_retry_{next_infra}:{err_type.value}",
                    signature=err_sig,
                ),
            }

        # Circuit breaker: halt early on repeated identical semantic error_signature()
        if err_sig in seen_sigs:
            seen_sigs.append(err_sig)
            return {
                "proposal_id": prop.proposal_id,
                "status": "circuit_broken",
                "circuit_breaker_tripped": True,
                "last_error_type": err_type.value,
                "last_error_message": failure.message,
                "last_error_signature": err_sig,
                "last_traceback": traceback_text,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "execute",
                    f"circuit_breaker_tripped:{err_type.value}",
                    signature=err_sig,
                ),
            }

        seen_sigs.append(err_sig)
        current_retries = int(state.get("retry_count", 0))
        effective_max = min(int(state.get("max_retries", deps.max_retries)), failure.max_retries)
        if current_retries >= effective_max:
            return {
                "proposal_id": prop.proposal_id,
                "status": "failed",
                "last_error_type": err_type.value,
                "last_error_message": failure.message,
                "last_error_signature": err_sig,
                "last_traceback": traceback_text,
                "error_signatures": seen_sigs,
                "latency_seconds": elapsed,
                "execution_trace": _append_trace(
                    state,
                    "execute",
                    f"retries_exhausted:{err_type.value}",
                    signature=err_sig,
                ),
            }

        next_retry = current_retries + 1
        return {
            "proposal_id": prop.proposal_id,
            "status": "running",
            "retry_count": next_retry,
            "last_error_type": err_type.value,
            "last_error_message": failure.message,
            "last_error_signature": err_sig,
            "last_traceback": traceback_text,
            "error_signatures": seen_sigs,
            "latency_seconds": elapsed,
            "execution_trace": _append_trace(
                state,
                "execute",
                f"retry_{next_retry}:{err_type.value}",
                signature=err_sig,
            ),
        }

    return {
        "interpret": interpret,
        "confirm": confirm,
        "generate": generate,
        "guard": guard,
        "execute": execute,
    }
