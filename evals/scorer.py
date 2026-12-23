"""Contract-based evaluation scorer with exact Wilson 95% confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

WILSON_Z_95 = 1.959963984540054


def wilson_interval(
    successes: int,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (default 95%, z=1.96)."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total) / denom
    )
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return (round(low, 6), round(high, 6))


class EvalCase(BaseModel):
    """Single contract-based evaluation case."""

    model_config = ConfigDict(frozen=True)

    id: str
    query: str
    split: str = "dev"
    expected_columns: list[str] = Field(default_factory=list)
    forbidden_columns: list[str] = Field(default_factory=list)
    expected_row_count: int | None = None
    min_rows: int | None = None
    max_rows: int | None = None
    expected_dtype_map: dict[str, str] = Field(default_factory=dict)
    max_null_increase: int | None = None
    expect_clarification: bool = False
    expect_rejection: bool = False
    key_columns: list[str] = Field(default_factory=list)


class CaseScore(BaseModel):
    """Per-case evaluation outcome including silent-failure detection."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    split: str
    passed: bool
    pass_at_1: bool
    success_at_3: bool
    silent_failure: bool
    status: str
    retry_count: int = Field(ge=0)
    latency_seconds: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    reasons: list[str] = Field(default_factory=list)


class RateWithCI(BaseModel):
    """Metric proportion with Wilson 95% confidence bounds."""

    model_config = ConfigDict(frozen=True)

    count: int = Field(ge=0)
    total: int = Field(ge=0)
    rate: float = Field(ge=0.0, le=1.0)
    ci_95_low: float = Field(ge=0.0, le=1.0)
    ci_95_high: float = Field(ge=0.0, le=1.0)


class AggregateMetrics(BaseModel):
    """Aggregate ablation metrics with Wilson 95% confidence intervals."""

    model_config = ConfigDict(frozen=True)

    total_cases: int = Field(ge=0)
    pass_at_1: RateWithCI
    success_at_3: RateWithCI
    silent_failure_rate: RateWithCI
    mean_latency_seconds: float = Field(ge=0.0)
    p95_latency_seconds: float = Field(ge=0.0)
    total_latency_seconds: float = Field(ge=0.0)
    prompt_tokens_total: int = Field(ge=0)
    completion_tokens_total: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    mean_tokens_per_case: float = Field(ge=0.0)


def _rate_with_ci(count: int, total: int) -> RateWithCI:
    rate = (count / total) if total > 0 else 0.0
    low, high = wilson_interval(count, total)
    return RateWithCI(
        count=count,
        total=total,
        rate=round(rate, 6),
        ci_95_low=low,
        ci_95_high=high,
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


def score_case(case: EvalCase, result: Mapping[str, Any]) -> CaseScore:
    """Score a workflow result strictly against the EvalCase contract."""
    status = str(result.get("status", "unknown"))
    retry_count = int(result.get("retry_count", 0))
    latency = float(result.get("latency_seconds", 0.0))
    usage = result.get("token_usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

    reasons: list[str] = []
    silent_failure = False

    if case.expect_clarification:
        has_clar = bool(result.get("clarification_required"))
        passed = status == "needs_clarification" and has_clar
        if not passed:
            reasons.append(f"Expected needs_clarification, got status='{status}' (clarification={has_clar})")
            if status == "succeeded":
                silent_failure = True
    elif case.expect_rejection:
        passed = status in {"disallowed", "policy_denied"}
        if not passed:
            reasons.append(f"Expected rejection (disallowed/policy_denied), got status='{status}'")
            if status == "succeeded":
                silent_failure = True
    else:
        if status != "succeeded":
            passed = False
            reasons.append(f"Execution did not succeed (status='{status}', error={result.get('last_error_type')})")
        else:
            diff = result.get("diff_report") or {}
            after_rows = int(diff.get("after_row_count", 0))
            col_diffs = list(diff.get("column_diffs") or [])
            col_map = {str(cd.get("column")): cd for cd in col_diffs}
            removed_cols = set(diff.get("removed_columns") or [])
            present_cols = {
                name for name, cd in col_map.items() if name not in removed_cols and cd.get("after_dtype") is not None
            }

            if case.expected_row_count is not None and after_rows != case.expected_row_count:
                reasons.append(f"Row count {after_rows} != expected {case.expected_row_count}")
            if case.min_rows is not None and after_rows < case.min_rows:
                reasons.append(f"Row count {after_rows} < min_rows {case.min_rows}")
            if case.max_rows is not None and after_rows > case.max_rows:
                reasons.append(f"Row count {after_rows} > max_rows {case.max_rows}")

            for col in case.expected_columns:
                if col not in present_cols:
                    reasons.append(f"Missing expected output column '{col}'")
            for col in case.forbidden_columns:
                if col in present_cols:
                    reasons.append(f"Forbidden output column '{col}' still present")

            for col, expected_dtype in case.expected_dtype_map.items():
                actual = (col_map.get(col) or {}).get("after_dtype")
                if actual is None or expected_dtype.upper() not in str(actual).upper():
                    reasons.append(f"Column '{col}' dtype '{actual}' does not match '{expected_dtype}'")

            if case.max_null_increase is not None:
                total_new_nulls = sum(int(cd.get("new_nulls_introduced", 0)) for cd in col_diffs)
                if total_new_nulls > case.max_null_increase:
                    reasons.append(
                        f"New nulls introduced ({total_new_nulls}) exceeds max_null_increase ({case.max_null_increase})"
                    )

            passed = len(reasons) == 0
            if not passed:
                # Agent reported success while violating contract assertions -> silent failure
                silent_failure = True

    pass_at_1 = passed and retry_count == 0
    success_at_3 = passed and retry_count <= 3
    return CaseScore(
        case_id=case.id,
        split=case.split,
        passed=passed,
        pass_at_1=pass_at_1,
        success_at_3=success_at_3,
        silent_failure=silent_failure,
        status=status,
        retry_count=retry_count,
        latency_seconds=round(latency, 6),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasons=reasons,
    )


def summarize_scores(scores: Sequence[CaseScore]) -> AggregateMetrics:
    """Aggregate per-case scores with Wilson 95% confidence intervals."""
    total = len(scores)
    p1 = sum(1 for s in scores if s.pass_at_1)
    s3 = sum(1 for s in scores if s.success_at_3)
    sf = sum(1 for s in scores if s.silent_failure)
    latencies = [s.latency_seconds for s in scores]
    total_latency = sum(latencies)
    prompt_total = sum(s.prompt_tokens for s in scores)
    completion_total = sum(s.completion_tokens for s in scores)
    tokens_total = sum(s.total_tokens for s in scores)

    return AggregateMetrics(
        total_cases=total,
        pass_at_1=_rate_with_ci(p1, total),
        success_at_3=_rate_with_ci(s3, total),
        silent_failure_rate=_rate_with_ci(sf, total),
        mean_latency_seconds=round((total_latency / total) if total > 0 else 0.0, 6),
        p95_latency_seconds=round(_percentile(latencies, 0.95), 6),
        total_latency_seconds=round(total_latency, 6),
        prompt_tokens_total=prompt_total,
        completion_tokens_total=completion_total,
        total_tokens=tokens_total,
        mean_tokens_per_case=round((tokens_total / total) if total > 0 else 0.0, 2),
    )
