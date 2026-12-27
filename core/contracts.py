"""Host-verified execution contracts, error classification, and sandbox protocol."""

from __future__ import annotations

import hashlib
import re
import threading
from enum import Enum
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, computed_field

CallerType = Literal["human", "llm"]
MemoryCapKind = Literal["none", "rlimit", "watchdog", "job_object", "cgroup", "microvm"]


class ErrorTaxonomy(str, Enum):
    """Canonical failure taxonomy for sandbox executions."""

    POLICY_DENIED = "POLICY_DENIED"
    INFRA_SANDBOX_ERROR = "INFRA_SANDBOX_ERROR"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    OOM = "OOM"
    DISALLOWED_OPERATION = "DISALLOWED_OPERATION"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    RUNTIME_EXCEPTION = "RUNTIME_EXCEPTION"
    OUTPUT_MISSING = "OUTPUT_MISSING"
    OUTPUT_TOO_LARGE = "OUTPUT_TOO_LARGE"
    OUTPUT_INVALID_PARQUET = "OUTPUT_INVALID_PARQUET"


class RetryClass(str, Enum):
    """Retry policy category mapped from ErrorTaxonomy."""

    TERMINAL = "TERMINAL"
    INFRA = "INFRA"
    SEMANTIC = "SEMANTIC"


MAX_RETRIES_INFRA = 2
MAX_RETRIES_SEMANTIC = 3

RETRY_CLASS: dict[ErrorTaxonomy, RetryClass] = {
    ErrorTaxonomy.POLICY_DENIED: RetryClass.TERMINAL,
    ErrorTaxonomy.INFRA_SANDBOX_ERROR: RetryClass.INFRA,
    ErrorTaxonomy.CANCELLED: RetryClass.TERMINAL,
    ErrorTaxonomy.TIMEOUT: RetryClass.SEMANTIC,
    ErrorTaxonomy.OOM: RetryClass.SEMANTIC,
    ErrorTaxonomy.DISALLOWED_OPERATION: RetryClass.TERMINAL,
    ErrorTaxonomy.SYNTAX_ERROR: RetryClass.SEMANTIC,
    ErrorTaxonomy.RUNTIME_EXCEPTION: RetryClass.SEMANTIC,
    ErrorTaxonomy.OUTPUT_MISSING: RetryClass.SEMANTIC,
    ErrorTaxonomy.OUTPUT_TOO_LARGE: RetryClass.SEMANTIC,
    ErrorTaxonomy.OUTPUT_INVALID_PARQUET: RetryClass.SEMANTIC,
}

MAX_RETRIES_BY_CLASS: dict[RetryClass, int] = {
    RetryClass.TERMINAL: 0,
    RetryClass.INFRA: MAX_RETRIES_INFRA,
    RetryClass.SEMANTIC: MAX_RETRIES_SEMANTIC,
}

_DISALLOWED_STDERR_RE = re.compile(
    r"^DISALLOWED_OPERATION:\s",
    re.MULTILINE,
)
_SYNTAX_ERROR_STDERR_RE = re.compile(
    r"^(?:SyntaxError|IndentationError|TabError):",
    re.MULTILINE,
)
_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_LINE_NO_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


class ExecutionLimits(BaseModel):
    """Hard resource and output bounds enforced on sandbox jobs."""

    model_config = ConfigDict(frozen=True)

    timeout_seconds: float = Field(default=30.0, gt=0)
    memory_limit_bytes: int = Field(default=1024 * 1024 * 1024, gt=0)
    max_output_bytes: int = Field(default=256 * 1024 * 1024, gt=0)
    max_pids: int = Field(default=64, gt=0)
    max_tmpfs_bytes: int = Field(default=128 * 1024 * 1024, gt=0)
    max_decompression_ratio: float = Field(default=25.0, gt=0)
    max_parquet_rows: int = Field(default=10_000_000, gt=0)
    max_parquet_columns: int = Field(default=1_000, gt=0)
    max_stdio_bytes: int = Field(default=256 * 1024, gt=0)
    max_result_json_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    max_artifacts: int = Field(default=20, gt=0)
    max_artifact_bytes: int = Field(default=10 * 1024 * 1024, gt=0)


class RawOutcome(BaseModel):
    """Host-observed execution and output-inspection facts for classification."""

    model_config = ConfigDict(frozen=True)

    host_error: str | None = None
    cancelled: bool = False
    timed_out: bool = False
    watchdog_tripped: bool = False
    exit_code: int | None = None
    term_signal: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    disallowed_operation: bool = False
    disallowed_reason: str = ""
    syntax_error: bool = False
    out_is_symlink_or_special: bool = False
    out_exists: bool = False
    out_size_bytes: int = Field(default=0, ge=0)
    parquet_footer_valid: bool = False
    parquet_error: str = ""
    duration_seconds: float = Field(default=0.0, ge=0.0)
    peak_memory_bytes: int | None = Field(default=None, ge=0)
    out_path: str | None = None
    out_sha256: str | None = None
    require_parquet_output: bool = True
    result_json_path: str | None = None
    scalar_result: object = None
    result_truncated: bool = False
    artifacts: list[str] = Field(default_factory=list)


def _is_disallowed_op(raw: RawOutcome) -> bool:
    if raw.disallowed_operation:
        return True
    return bool(raw.stderr and _DISALLOWED_STDERR_RE.search(raw.stderr))


def _is_syntax_error(raw: RawOutcome) -> bool:
    if raw.syntax_error:
        return True
    return bool(raw.stderr and _SYNTAX_ERROR_STDERR_RE.search(raw.stderr))


def _tail(text: str, limit: int = 500) -> str:
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[-limit:]


def classify(
    raw: RawOutcome,
    limits: ExecutionLimits | None = None,
) -> tuple[ErrorTaxonomy | None, str]:
    """Classify a RawOutcome into an ErrorTaxonomy entry or (None, "") on success."""
    active_limits = limits if limits is not None else ExecutionLimits()

    # 1. host_error == "POLICY_DENIED"
    if raw.host_error == "POLICY_DENIED":
        return (ErrorTaxonomy.POLICY_DENIED, "Execution denied by sandbox policy")

    # 2. host_error is not None
    if raw.host_error is not None:
        return (ErrorTaxonomy.INFRA_SANDBOX_ERROR, f"Host sandbox error: {raw.host_error}")

    # 3. cancelled
    if raw.cancelled:
        return (ErrorTaxonomy.CANCELLED, "Execution was cancelled")

    # 4. timed_out
    if raw.timed_out:
        return (
            ErrorTaxonomy.TIMEOUT,
            f"Execution timed out after {active_limits.timeout_seconds}s",
        )

    # 5. watchdog_tripped
    if raw.watchdog_tripped:
        return (ErrorTaxonomy.OOM, "Memory watchdog tripped")

    # 6. term_signal == 9 or exit_code == 137
    if raw.term_signal == 9 or raw.exit_code == 137:
        return (
            ErrorTaxonomy.INFRA_SANDBOX_ERROR,
            f"Process terminated with SIGKILL (term_signal={raw.term_signal}, exit_code={raw.exit_code})",
        )

    nonzero_exit = raw.exit_code is not None and raw.exit_code != 0

    # 7. exit_code != 0 + blocked import/disallowed op
    if nonzero_exit and _is_disallowed_op(raw):
        detail = raw.disallowed_reason or _tail(raw.stderr) or "Blocked import or disallowed operation"
        return (ErrorTaxonomy.DISALLOWED_OPERATION, detail)

    # 8. exit_code != 0 + Python SyntaxError
    if nonzero_exit and _is_syntax_error(raw):
        detail = _tail(raw.stderr) or "Python SyntaxError"
        return (ErrorTaxonomy.SYNTAX_ERROR, detail)

    # 9. exit_code != 0
    if nonzero_exit:
        detail = _tail(raw.stderr) or f"Process exited with code {raw.exit_code}"
        return (ErrorTaxonomy.RUNTIME_EXCEPTION, detail)

    # 10. out_is_symlink_or_special
    if raw.out_is_symlink_or_special:
        return (
            ErrorTaxonomy.OUTPUT_INVALID_PARQUET,
            "Output path is a symlink or special file",
        )

    # 11. When Parquet output is optional (Q&A / scalar / chart runs), allow exit 0 without out.parquet.
    if not raw.require_parquet_output and (not raw.out_exists or raw.out_size_bytes == 0):
        return (None, "")

    # 11b. not out_exists or out_size_bytes == 0
    if not raw.out_exists or raw.out_size_bytes == 0:
        return (
            ErrorTaxonomy.OUTPUT_MISSING,
            "Output Parquet file is missing or empty",
        )

    # 12. out_size_bytes > limits.max_output_bytes
    if raw.out_size_bytes > active_limits.max_output_bytes:
        return (
            ErrorTaxonomy.OUTPUT_TOO_LARGE,
            f"Output size {raw.out_size_bytes} bytes exceeds limit {active_limits.max_output_bytes} bytes",
        )

    # 13. Host Parquet footer check fails
    if not raw.parquet_footer_valid or raw.parquet_error:
        detail = raw.parquet_error or "Host Parquet footer verification failed"
        return (ErrorTaxonomy.OUTPUT_INVALID_PARQUET, detail)

    # 14. Success
    return (None, "")


def error_signature(error_type: ErrorTaxonomy, detail: str) -> str:
    """Compute a normalized, deterministic signature for retry-loop deduplication."""
    normalized = detail.strip().lower()
    normalized = _ADDR_RE.sub("<addr>", normalized)
    normalized = _LINE_NO_RE.sub("line <n>", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    digest = hashlib.sha256(f"{error_type.value}|{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"{error_type.value}:{digest}"


class ExecSuccess(BaseModel):
    """Host-verified successful sandbox execution result."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    output_path: str | None = None
    output_sha256: str | None = None
    output_size_bytes: int = Field(default=0, ge=0)
    scalar_result: object = None
    result_truncated: bool = False
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_seconds: float = Field(default=0.0, ge=0.0)
    peak_memory_bytes: int | None = Field(default=None, ge=0)
    artifacts: list[str] = Field(default_factory=list)


class ExecFailure(BaseModel):
    """Host-verified failed sandbox execution result."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[False] = False
    error_type: ErrorTaxonomy
    retry_class: RetryClass
    message: str
    signature: str
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    exit_code: int | None = None
    term_signal: int | None = None
    duration_seconds: float = Field(default=0.0, ge=0.0)
    peak_memory_bytes: int | None = Field(default=None, ge=0)
    raw_host_error: str | None = None

    @property
    def is_retryable(self) -> bool:
        return self.retry_class != RetryClass.TERMINAL

    @property
    def max_retries(self) -> int:
        return MAX_RETRIES_BY_CLASS[self.retry_class]

    @classmethod
    def from_classification(
        cls,
        raw: RawOutcome,
        error_type: ErrorTaxonomy,
        message: str,
    ) -> ExecFailure:
        return cls(
            error_type=error_type,
            retry_class=RETRY_CLASS[error_type],
            message=message,
            signature=error_signature(error_type, message),
            stdout=raw.stdout,
            stderr=raw.stderr,
            stdout_truncated=raw.stdout_truncated,
            stderr_truncated=raw.stderr_truncated,
            exit_code=raw.exit_code,
            term_signal=raw.term_signal,
            duration_seconds=raw.duration_seconds,
            peak_memory_bytes=raw.peak_memory_bytes,
            raw_host_error=raw.host_error,
        )


ExecResult = ExecSuccess | ExecFailure


class SandboxCapabilities(BaseModel):
    """Empirical sandbox security capabilities populated via canary probes."""

    model_config = ConfigDict(frozen=True)

    backend_name: str
    network_blocked: bool
    fs_read_isolated: bool
    fs_write_isolated: bool
    same_uid_as_host: bool
    memory_cap_kind: MemoryCapKind
    probe_errors: list[str] = Field(default_factory=list)

    @computed_field
    @property
    def untrusted_code_safe(self) -> bool:
        return (
            self.network_blocked
            and self.fs_read_isolated
            and self.fs_write_isolated
            and not self.same_uid_as_host
            and self.memory_cap_kind in {"cgroup", "microvm"}
        )


@runtime_checkable
class SandboxBackend(Protocol):
    """Protocol implemented by every sandbox execution backend."""

    @property
    def name(self) -> str:
        """Human-readable backend identifier for logs and reporting."""
        ...

    def probe(self) -> SandboxCapabilities:
        """Run canary probes and report observed isolation capabilities."""
        ...

    def execute(
        self,
        code: str,
        input_parquet_path: Path,
        job_dir: Path,
        limits: ExecutionLimits,
        *,
        cancel_event: threading.Event | None = None,
        require_parquet_output: bool = True,
    ) -> RawOutcome:
        """Execute generated code in the sandbox and return host-observed facts."""
        ...


class ClarificationRequired(BaseModel):
    """Structured ambiguity payload returned immediately for caller_type='llm'."""

    model_config = ConfigDict(frozen=True)

    question: str
    reason: str
    options: list[str] = Field(default_factory=list)
    spec_summary: str = ""
    ambiguities: list[str] = Field(default_factory=list)
    trigger: str | None = None


class IntentInterpretation(BaseModel):
    """Structured interpretation of a user/caller analytics request."""

    model_config = ConfigDict(frozen=True)

    original_query: str
    objective: str
    target_columns: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    date_format_hint: Literal["DMY", "MDY", "ISO", "unknown"] | None = None
    requires_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    in_my_own_words: str = ""
    caller_type: CallerType = "human"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    def to_clarification_required(self) -> ClarificationRequired | None:
        if not self.requires_clarification:
            return None
        question = (
            self.clarification_questions[0]
            if self.clarification_questions
            else "Please clarify the ambiguous requirements before execution."
        )
        reason = (
            "; ".join(self.ambiguities)
            if self.ambiguities
            else "Ambiguous request requires clarification"
        )
        return ClarificationRequired(
            question=question,
            reason=reason,
            spec_summary=self.in_my_own_words or self.objective,
            ambiguities=list(self.ambiguities),
        )
