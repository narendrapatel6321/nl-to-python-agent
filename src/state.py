"""JSON-serializable LangGraph state schema for the 5-node analytics pipeline."""

from __future__ import annotations

from typing import Any, TypedDict

from core.contracts import MAX_RETRIES_SEMANTIC, CallerType


class AgentState(TypedDict, total=False):
    """Fully JSON-serializable workflow state shared across pipeline nodes."""

    thread_id: str
    caller_type: CallerType
    query: str
    dataset_path: str
    dataset_fingerprint: str | None
    dataset_profile: dict[str, Any]
    intent: dict[str, Any]
    clarification_required: dict[str, Any] | None
    human_confirmed: bool
    human_response: str | None
    generated_code: str
    guard_allowed: bool
    guard_violations: list[dict[str, Any]]
    guard_syntax_error: bool
    proposal_id: str | None
    staged_path: str | None
    staged_sha256: str | None
    diff_report: dict[str, Any] | None
    scalar_result: Any
    result_truncated: bool
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    artifacts: list[str]
    tables: list[dict[str, Any]]
    compute_diff: bool
    require_parquet_output: bool
    skip_interpret: bool
    retry_count: int
    infra_retry_count: int
    max_retries: int
    error_signatures: list[str]
    last_error_type: str | None
    last_error_message: str | None
    last_error_signature: str | None
    last_traceback: str | None
    circuit_breaker_tripped: bool
    status: str
    pre_approved: bool
    execution_trace: list[dict[str, Any]]
    key_columns: list[str] | None
    dtype_expectations: dict[str, str] | None
    token_usage: dict[str, int]
    latency_seconds: float


def make_initial_state(
    *,
    thread_id: str,
    query: str,
    dataset_path: str,
    caller_type: CallerType = "human",
    pre_approved: bool = False,
    max_retries: int = MAX_RETRIES_SEMANTIC,
    key_columns: list[str] | None = None,
    dtype_expectations: dict[str, str] | None = None,
    compute_diff: bool = True,
    require_parquet_output: bool = True,
    skip_interpret: bool = False,
) -> AgentState:
    """Create a clean, fully JSON-serializable initial AgentState."""
    return AgentState(
        thread_id=thread_id,
        caller_type=caller_type,
        query=query,
        dataset_path=dataset_path,
        dataset_fingerprint=None,
        dataset_profile={},
        intent={},
        clarification_required=None,
        human_confirmed=False,
        human_response=None,
        generated_code="",
        guard_allowed=False,
        guard_violations=[],
        guard_syntax_error=False,
        proposal_id=None,
        staged_path=None,
        staged_sha256=None,
        diff_report=None,
        scalar_result=None,
        result_truncated=False,
        stdout="",
        stderr="",
        stdout_truncated=False,
        stderr_truncated=False,
        artifacts=[],
        tables=[],
        compute_diff=compute_diff,
        require_parquet_output=require_parquet_output,
        skip_interpret=skip_interpret,
        retry_count=0,
        infra_retry_count=0,
        max_retries=max_retries,
        error_signatures=[],
        last_error_type=None,
        last_error_message=None,
        last_error_signature=None,
        last_traceback=None,
        circuit_breaker_tripped=False,
        status="running",
        pre_approved=pre_approved,
        execution_trace=[],
        key_columns=list(key_columns) if key_columns else None,
        dtype_expectations=dict(dtype_expectations) if dtype_expectations else None,
        token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        latency_seconds=0.0,
    )
