"""Core contracts, configuration, AST guard, profiler, diff engine, and sandbox engine."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALLOWED_TOP_LEVEL_IMPORTS": ("core.ast_guard", "ALLOWED_TOP_LEVEL_IMPORTS"),
    "BLOCKED_ATTR_NAMES": ("core.ast_guard", "BLOCKED_ATTR_NAMES"),
    "BLOCKED_CALL_NAMES": ("core.ast_guard", "BLOCKED_CALL_NAMES"),
    "DisallowedOperationError": ("core.ast_guard", "DisallowedOperationError"),
    "GuardResult": ("core.ast_guard", "GuardResult"),
    "GuardViolation": ("core.ast_guard", "GuardViolation"),
    "assert_code_safe": ("core.ast_guard", "assert_code_safe"),
    "check_code": ("core.ast_guard", "check_code"),
    "DailyRateLimitExceeded": ("core.config", "DailyRateLimitExceeded"),
    "DailyRPDCounter": ("core.config", "DailyRPDCounter"),
    "LLMClient": ("core.config", "LLMClient"),
    "LLMClientError": ("core.config", "LLMClientError"),
    "LLMHTTPError": ("core.config", "LLMHTTPError"),
    "Settings": ("core.config", "Settings"),
    "TokenBucket": ("core.config", "TokenBucket"),
    "get_settings": ("core.config", "get_settings"),
    "MAX_RETRIES_BY_CLASS": ("core.contracts", "MAX_RETRIES_BY_CLASS"),
    "MAX_RETRIES_INFRA": ("core.contracts", "MAX_RETRIES_INFRA"),
    "MAX_RETRIES_SEMANTIC": ("core.contracts", "MAX_RETRIES_SEMANTIC"),
    "RETRY_CLASS": ("core.contracts", "RETRY_CLASS"),
    "CallerType": ("core.contracts", "CallerType"),
    "ClarificationRequired": ("core.contracts", "ClarificationRequired"),
    "ErrorTaxonomy": ("core.contracts", "ErrorTaxonomy"),
    "ExecFailure": ("core.contracts", "ExecFailure"),
    "ExecResult": ("core.contracts", "ExecResult"),
    "ExecSuccess": ("core.contracts", "ExecSuccess"),
    "ExecutionLimits": ("core.contracts", "ExecutionLimits"),
    "IntentInterpretation": ("core.contracts", "IntentInterpretation"),
    "MemoryCapKind": ("core.contracts", "MemoryCapKind"),
    "RawOutcome": ("core.contracts", "RawOutcome"),
    "RetryClass": ("core.contracts", "RetryClass"),
    "SandboxBackend": ("core.contracts", "SandboxBackend"),
    "SandboxCapabilities": ("core.contracts", "SandboxCapabilities"),
    "classify": ("core.contracts", "classify"),
    "error_signature": ("core.contracts", "error_signature"),
    "DiffReport": ("core.diff_engine", "DiffReport"),
    "diff_parquet": ("core.diff_engine", "diff_parquet"),
    "CommitResult": ("core.engine", "CommitResult"),
    "ProposalResult": ("core.engine", "ProposalResult"),
    "ReplayVerifyResult": ("core.engine", "ReplayVerifyResult"),
    "SandboxEngine": ("core.engine", "SandboxEngine"),
    "PARQUET_MAGIC": ("core.fs_utils", "PARQUET_MAGIC"),
    "dtype_matches": ("core.fs_utils", "dtype_matches"),
    "make_writable_tree": ("core.fs_utils", "make_writable_tree"),
    "open_regular_file_nofollow": ("core.fs_utils", "open_regular_file_nofollow"),
    "sha256_file": ("core.fs_utils", "sha256_file"),
    "DatasetProfile": ("core.profiler", "DatasetProfile"),
    "profile_dataset": ("core.profiler", "profile_dataset"),
    "profile_parquet": ("core.profiler", "profile_parquet"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    mod_name, attr_name = target
    return getattr(importlib.import_module(mod_name), attr_name)
