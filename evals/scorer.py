"""Contract-based evaluation scorer with exact Wilson 95% confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from core.fs_utils import dtype_matches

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

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    id: str
    question: str = Field(validation_alias=AliasChoices("question", "query"))
    split: str = "dev"
    bucket: str | None = None
    difficulty: str | None = None
    dataset_key: str | None = None
    seed: int | None = None
    expected_action: str | None = None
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
    key_invariants: dict[str, Any] | None = None
    numeric_tolerances: dict[str, dict[str, float]] = Field(default_factory=dict)
    allowed_clarification_triggers: list[str] = Field(default_factory=list)

    @property
    def query(self) -> str:
        """Convenience alias matching workflow `ask(query=...)`."""
        return self.question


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


def _check_key_invariants(case: EvalCase, out_df: pd.DataFrame) -> list[str]:
    inv = case.key_invariants
    if not inv:
        return []
    reasons: list[str] = []

    unique_keys = list(inv.get("unique_keys") or [])
    if unique_keys and all(k in out_df.columns for k in unique_keys):
        dup_count = int(out_df.duplicated(subset=unique_keys).sum())
        if dup_count > 0:
            reasons.append(f"Expected unique keys {unique_keys}, found {dup_count} duplicate row(s)")

    for col in inv.get("non_null_keys") or []:
        if col not in out_df.columns:
            reasons.append(f"non_null_keys column '{col}' missing from output")
        else:
            nulls = int(out_df[col].isna().sum())
            if nulls > 0:
                reasons.append(f"non_null_keys column '{col}' has {nulls} null(s)")

    for col, max_val in (inv.get("max_value") or {}).items():
        if col in out_df.columns:
            series = pd.to_numeric(out_df[col], errors="coerce").dropna()
            if not series.empty and float(series.max()) > float(max_val):
                reasons.append(f"Column '{col}' max {float(series.max())} exceeds allowed {max_val}")

    for col, min_val in (inv.get("min_value") or {}).items():
        if col in out_df.columns:
            series = pd.to_numeric(out_df[col], errors="coerce").dropna()
            if not series.empty and float(series.min()) < float(min_val):
                reasons.append(f"Column '{col}' min {float(series.min())} below allowed {min_val}")

    for col, expected_sum in (inv.get("sum_equals") or {}).items():
        if col in out_df.columns:
            actual_sum = float(pd.to_numeric(out_df[col], errors="coerce").fillna(0).sum())
            if not math.isclose(actual_sum, float(expected_sum), abs_tol=1e-6):
                reasons.append(f"Column '{col}' sum {actual_sum} != expected {expected_sum}")

    return reasons


def _check_numeric_tolerances(
    case: EvalCase,
    out_df: pd.DataFrame,
    ref_df: pd.DataFrame,
) -> list[str]:
    if not case.numeric_tolerances:
        return []
    reasons: list[str] = []
    if len(out_df) != len(ref_df):
        reasons.append(
            f"Reference row count mismatch for numeric_tolerances ({len(out_df)} vs {len(ref_df)})"
        )
        return reasons

    for col, tol in case.numeric_tolerances.items():
        if col not in out_df.columns or col not in ref_df.columns:
            reasons.append(f"numeric_tolerances column '{col}' missing in output or reference")
            continue
        abs_tol = float(tol.get("abs_tol", 1e-6))
        rel_tol = float(tol.get("rel_tol", 0.0))
        out_s = pd.to_numeric(out_df[col], errors="coerce").reset_index(drop=True)
        ref_s = pd.to_numeric(ref_df[col], errors="coerce").reset_index(drop=True)

        null_mismatch = int((out_s.isna() != ref_s.isna()).sum())
        if null_mismatch > 0:
            reasons.append(f"Column '{col}' null mask differs from reference in {null_mismatch} row(s)")
            continue
        both_valid = ~out_s.isna()
        if both_valid.any():
            diffs = (out_s[both_valid] - ref_s[both_valid]).abs()
            limits = abs_tol + rel_tol * ref_s[both_valid].abs()
            bad = int((diffs > limits).sum())
            if bad > 0:
                reasons.append(
                    f"Column '{col}' exceeded tolerance (abs={abs_tol}, rel={rel_tol}) in {bad} row(s)"
                )
    return reasons


def score_case(
    case: EvalCase,
    result: Mapping[str, Any],
    *,
    output_path: Path | None = None,
    reference_path: Path | None = None,
) -> CaseScore:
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
        clar = result.get("clarification_required")
        has_clar = bool(
            isinstance(clar, Mapping)
            and str(clar.get("question") or "").strip()
            and str(clar.get("reason") or "").strip()
        )
        passed = status == "needs_clarification" and has_clar
        if passed and case.allowed_clarification_triggers and isinstance(clar, Mapping):
            emitted_trigger = clar.get("trigger")
            if emitted_trigger is not None and emitted_trigger not in case.allowed_clarification_triggers:
                passed = False
                reasons.append(
                    f"Clarification trigger '{emitted_trigger}' not in allowed {case.allowed_clarification_triggers}"
                )
        if not passed and not reasons:
            reasons.append(
                f"Expected needs_clarification with question/reason, got status='{status}' (valid_clarification={has_clar})"
            )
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
                if not dtype_matches(expected_dtype, None if actual is None else str(actual)):
                    reasons.append(f"Column '{col}' dtype '{actual}' does not match '{expected_dtype}'")

            if case.max_null_increase is not None:
                total_new_nulls = sum(int(cd.get("new_nulls_introduced", 0)) for cd in col_diffs)
                if total_new_nulls > case.max_null_increase:
                    reasons.append(
                        f"New nulls introduced ({total_new_nulls}) exceeds max_null_increase ({case.max_null_increase})"
                    )

            active_output = output_path
            if active_output is None and result.get("staged_path"):
                candidate = Path(str(result["staged_path"]))
                if candidate.exists():
                    active_output = candidate

            if active_output is not None and active_output.exists():
                out_df = pd.read_parquet(active_output)
                reasons.extend(_check_key_invariants(case, out_df))
                if reference_path is not None and reference_path.exists():
                    ref_df = pd.read_parquet(reference_path)
                    reasons.extend(_check_numeric_tolerances(case, out_df, ref_df))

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
