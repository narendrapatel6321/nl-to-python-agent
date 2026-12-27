"""Unit tests for core.contracts (14-step classify, schemas, protocol) and core.config."""

from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from core.config import (
    DailyRateLimitExceeded,
    DailyRPDCounter,
    LLMClient,
    LLMHTTPError,
    Settings,
    TokenBucket,
)
from core.contracts import (
    MAX_RETRIES_INFRA,
    MAX_RETRIES_SEMANTIC,
    RETRY_CLASS,
    ErrorTaxonomy,
    ExecFailure,
    ExecSuccess,
    ExecutionLimits,
    IntentInterpretation,
    RawOutcome,
    RetryClass,
    SandboxBackend,
    SandboxCapabilities,
    classify,
    error_signature,
)


def _valid_outcome(**overrides: Any) -> RawOutcome:
    """Return a RawOutcome that passes all 14 steps as ExecSuccess by default."""
    base: dict[str, Any] = {
        "host_error": None,
        "cancelled": False,
        "timed_out": False,
        "watchdog_tripped": False,
        "exit_code": 0,
        "term_signal": None,
        "out_is_symlink_or_special": False,
        "out_exists": True,
        "out_size_bytes": 1024,
        "parquet_footer_valid": True,
        "parquet_error": "",
    }
    base.update(overrides)
    return RawOutcome(**base)


class TestRetryClassMapping:
    def test_every_taxonomy_member_has_retry_class(self) -> None:
        assert set(RETRY_CLASS.keys()) == set(ErrorTaxonomy)

    def test_expected_retry_classes(self) -> None:
        assert RETRY_CLASS[ErrorTaxonomy.POLICY_DENIED] == RetryClass.TERMINAL
        assert RETRY_CLASS[ErrorTaxonomy.CANCELLED] == RetryClass.TERMINAL
        assert RETRY_CLASS[ErrorTaxonomy.DISALLOWED_OPERATION] == RetryClass.TERMINAL
        assert RETRY_CLASS[ErrorTaxonomy.INFRA_SANDBOX_ERROR] == RetryClass.INFRA
        for tax in (
            ErrorTaxonomy.TIMEOUT,
            ErrorTaxonomy.OOM,
            ErrorTaxonomy.SYNTAX_ERROR,
            ErrorTaxonomy.RUNTIME_EXCEPTION,
            ErrorTaxonomy.OUTPUT_MISSING,
            ErrorTaxonomy.OUTPUT_TOO_LARGE,
            ErrorTaxonomy.OUTPUT_INVALID_PARQUET,
        ):
            assert RETRY_CLASS[tax] == RetryClass.SEMANTIC

    def test_exec_failure_retry_limits(self) -> None:
        raw = _valid_outcome(host_error="POLICY_DENIED")
        err, msg = classify(raw)
        assert err == ErrorTaxonomy.POLICY_DENIED
        terminal = ExecFailure.from_classification(raw, err, msg)
        assert not terminal.is_retryable
        assert terminal.max_retries == 0

        infra_raw = _valid_outcome(host_error="docker daemon unreachable")
        err, msg = classify(infra_raw)
        assert err == ErrorTaxonomy.INFRA_SANDBOX_ERROR
        infra = ExecFailure.from_classification(infra_raw, err, msg)
        assert infra.is_retryable
        assert infra.max_retries == MAX_RETRIES_INFRA == 2

        sem_raw = _valid_outcome(exit_code=1, stderr="ValueError: bad column")
        err, msg = classify(sem_raw)
        assert err == ErrorTaxonomy.RUNTIME_EXCEPTION
        sem = ExecFailure.from_classification(sem_raw, err, msg)
        assert sem.is_retryable
        assert sem.max_retries == MAX_RETRIES_SEMANTIC == 3


class TestClassify14StepPrecedence:
    def test_step_01_policy_denied_beats_everything(self) -> None:
        raw = RawOutcome(
            host_error="POLICY_DENIED",
            cancelled=True,
            timed_out=True,
            watchdog_tripped=True,
            term_signal=9,
            exit_code=137,
            stderr="SyntaxError: invalid syntax",
            out_is_symlink_or_special=True,
        )
        assert classify(raw)[0] == ErrorTaxonomy.POLICY_DENIED

    def test_step_02_other_host_error_beats_cancelled(self) -> None:
        raw = RawOutcome(
            host_error="container_create_failed",
            cancelled=True,
            timed_out=True,
            watchdog_tripped=True,
        )
        assert classify(raw)[0] == ErrorTaxonomy.INFRA_SANDBOX_ERROR

    def test_step_03_cancelled_beats_timeout_and_oom(self) -> None:
        raw = RawOutcome(
            cancelled=True,
            timed_out=True,
            watchdog_tripped=True,
            term_signal=9,
            exit_code=137,
        )
        assert classify(raw)[0] == ErrorTaxonomy.CANCELLED

    def test_step_04_timed_out_beats_watchdog_and_sigkill(self) -> None:
        raw = RawOutcome(
            timed_out=True,
            watchdog_tripped=True,
            term_signal=9,
            exit_code=137,
        )
        assert classify(raw)[0] == ErrorTaxonomy.TIMEOUT

    def test_step_05_watchdog_tripped_beats_sigkill(self) -> None:
        raw = RawOutcome(
            watchdog_tripped=True,
            term_signal=9,
            exit_code=137,
        )
        assert classify(raw)[0] == ErrorTaxonomy.OOM

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"term_signal": 9, "exit_code": 1},
            {"term_signal": None, "exit_code": 137},
            {"term_signal": 9, "exit_code": 137},
        ],
    )
    def test_step_06_sigkill_or_137_is_infra_not_oom(self, kwargs: dict[str, Any]) -> None:
        raw = _valid_outcome(**kwargs, stderr="SyntaxError: ignored")
        assert classify(raw)[0] == ErrorTaxonomy.INFRA_SANDBOX_ERROR

    def test_step_07_disallowed_op_beats_syntax_error(self) -> None:
        raw = _valid_outcome(
            exit_code=1,
            disallowed_operation=True,
            stderr="SyntaxError: should not win",
        )
        assert classify(raw)[0] == ErrorTaxonomy.DISALLOWED_OPERATION

        raw_stderr = _valid_outcome(
            exit_code=1,
            stderr="DISALLOWED_OPERATION: Blocked import 'os'",
        )
        assert classify(raw_stderr)[0] == ErrorTaxonomy.DISALLOWED_OPERATION

    def test_step_08_syntax_error_beats_runtime_exception(self) -> None:
        raw_flag = _valid_outcome(exit_code=1, syntax_error=True, stderr="oops")
        assert classify(raw_flag)[0] == ErrorTaxonomy.SYNTAX_ERROR

        raw_stderr = _valid_outcome(
            exit_code=1,
            stderr="File '<string>', line 2\nSyntaxError: invalid syntax",
        )
        assert classify(raw_stderr)[0] == ErrorTaxonomy.SYNTAX_ERROR

        raw_indent = _valid_outcome(
            exit_code=1,
            stderr="IndentationError: unexpected indent",
        )
        assert classify(raw_indent)[0] == ErrorTaxonomy.SYNTAX_ERROR

    def test_step_09_runtime_message_mentioning_syntax_or_blocked_import_stays_runtime(self) -> None:
        raw_syntax_msg = _valid_outcome(
            exit_code=1,
            stderr="ValueError: cannot parse SyntaxError text in column",
        )
        assert classify(raw_syntax_msg)[0] == ErrorTaxonomy.RUNTIME_EXCEPTION

        raw_blocked_msg = _valid_outcome(
            exit_code=1,
            stderr="RuntimeError: user note mentions blocked import foo",
        )
        assert classify(raw_blocked_msg)[0] == ErrorTaxonomy.RUNTIME_EXCEPTION

    def test_step_09_nonzero_exit_is_runtime_exception(self) -> None:
        raw = _valid_outcome(
            exit_code=1,
            stderr="KeyError: 'revenue'",
            out_is_symlink_or_special=True,
        )
        err, msg = classify(raw)
        assert err == ErrorTaxonomy.RUNTIME_EXCEPTION
        assert "KeyError" in msg

    def test_step_10_symlink_or_special_beats_missing(self) -> None:
        raw = _valid_outcome(
            out_is_symlink_or_special=True,
            out_exists=False,
            out_size_bytes=0,
        )
        assert classify(raw)[0] == ErrorTaxonomy.OUTPUT_INVALID_PARQUET

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"out_exists": False, "out_size_bytes": 100},
            {"out_exists": True, "out_size_bytes": 0},
        ],
    )
    def test_step_11_missing_or_empty_output(self, kwargs: dict[str, Any]) -> None:
        raw = _valid_outcome(**kwargs, parquet_footer_valid=False)
        assert classify(raw)[0] == ErrorTaxonomy.OUTPUT_MISSING

    def test_step_12_output_too_large_beats_invalid_footer(self) -> None:
        limits = ExecutionLimits(max_output_bytes=500)
        raw = _valid_outcome(out_size_bytes=501, parquet_footer_valid=False)
        assert classify(raw, limits)[0] == ErrorTaxonomy.OUTPUT_TOO_LARGE

    def test_step_13_invalid_parquet_footer(self) -> None:
        raw = _valid_outcome(parquet_footer_valid=False, parquet_error="bad magic bytes")
        err, msg = classify(raw)
        assert err == ErrorTaxonomy.OUTPUT_INVALID_PARQUET
        assert "magic bytes" in msg

        raw_err_only = _valid_outcome(
            parquet_footer_valid=True,
            parquet_error="decompression ratio exceeded",
        )
        assert classify(raw_err_only)[0] == ErrorTaxonomy.OUTPUT_INVALID_PARQUET

    def test_step_14_success(self) -> None:
        assert classify(_valid_outcome()) == (None, "")


class TestCapabilitiesAndModels:
    def test_untrusted_code_safe_true_for_cgroup_and_microvm(self) -> None:
        for cap_kind in ("cgroup", "microvm"):
            caps = SandboxCapabilities(
                backend_name="isolated",
                network_blocked=True,
                fs_read_isolated=True,
                fs_write_isolated=True,
                same_uid_as_host=False,
                memory_cap_kind=cap_kind,
            )
            assert caps.untrusted_code_safe is True
            assert caps.model_dump()["untrusted_code_safe"] is True

    @pytest.mark.parametrize(
        "override",
        [
            {"network_blocked": False},
            {"fs_read_isolated": False},
            {"fs_write_isolated": False},
            {"same_uid_as_host": True},
            {"memory_cap_kind": "none"},
            {"memory_cap_kind": "rlimit"},
            {"memory_cap_kind": "watchdog"},
            {"memory_cap_kind": "job_object"},
        ],
    )
    def test_untrusted_code_safe_false_when_any_condition_fails(
        self, override: dict[str, Any]
    ) -> None:
        base: dict[str, Any] = {
            "backend_name": "test",
            "network_blocked": True,
            "fs_read_isolated": True,
            "fs_write_isolated": True,
            "same_uid_as_host": False,
            "memory_cap_kind": "cgroup",
        }
        base.update(override)
        assert SandboxCapabilities(**base).untrusted_code_safe is False

    def test_sandbox_backend_protocol(self) -> None:
        class DummyBackend:
            @property
            def name(self) -> str:
                return "dummy"

            def probe(self) -> SandboxCapabilities:
                return SandboxCapabilities(
                    backend_name="dummy",
                    network_blocked=False,
                    fs_read_isolated=False,
                    fs_write_isolated=False,
                    same_uid_as_host=True,
                    memory_cap_kind="watchdog",
                )

            def execute(
                self,
                code: str,
                input_parquet_path: Path,
                job_dir: Path,
                limits: ExecutionLimits,
                *,
                cancel_event: threading.Event | None = None,
            ) -> RawOutcome:
                return _valid_outcome()

        assert isinstance(DummyBackend(), SandboxBackend)

    def test_exec_success_model(self) -> None:
        res = ExecSuccess(
            output_path="/tmp/out.parquet",
            output_sha256="abc123",
            output_size_bytes=2048,
        )
        assert res.ok is True
        assert res.output_size_bytes == 2048

    def test_intent_interpretation_clarification(self) -> None:
        clear = IntentInterpretation(
            original_query="Compute mean revenue",
            objective="Return mean of revenue column",
        )
        assert clear.to_clarification_required() is None

        ambiguous = IntentInterpretation(
            original_query="Parse date column and sum sales",
            objective="Aggregate sales by date",
            ambiguities=["Ambiguous date format: DD/MM vs MM/DD"],
            date_format_hint="unknown",
            requires_clarification=True,
            clarification_questions=["Are dates DD/MM/YYYY or MM/DD/YYYY?"],
            in_my_own_words="I will parse dates and sum sales once format is confirmed.",
            caller_type="llm",
        )
        clar = ambiguous.to_clarification_required()
        assert clar is not None
        assert clar.question == "Are dates DD/MM/YYYY or MM/DD/YYYY?"
        assert "DD/MM vs MM/DD" in clar.reason

    def test_error_signature_normalizes_volatile_tokens(self) -> None:
        s1 = error_signature(
            ErrorTaxonomy.RUNTIME_EXCEPTION,
            "TypeError at 0x7f1a2b3c, line 12: bad   value",
        )
        s2 = error_signature(
            ErrorTaxonomy.RUNTIME_EXCEPTION,
            "typeerror at 0xdeadbeef, line 99: bad value",
        )
        s3 = error_signature(
            ErrorTaxonomy.SYNTAX_ERROR,
            "TypeError at 0x7f1a2b3c, line 12: bad value",
        )
        assert s1 == s2
        assert s1 != s3
        assert s1.startswith("RUNTIME_EXCEPTION:")


class TestConfigAndLLMClient:
    def test_retries_429_and_5xx_with_backoff_and_succeeds(self) -> None:
        responses = [
            (429, {"Retry-After": "1.5"}, {"error": "rate_limited"}),
            (503, {}, {"error": "overloaded"}),
            (200, {}, {"choices": [{"message": {"content": "ok"}}]}),
        ]
        calls: list[dict[str, Any]] = []
        sleeps: list[float] = []

        def transport(
            url: str,
            headers: Any,
            payload: dict[str, Any],
            timeout: float,
        ) -> tuple[int, dict[str, str], dict[str, Any]]:
            calls.append(payload)
            return responses[len(calls) - 1]

        settings = Settings(
            _env_file=None,
            llm_api_key=SecretStr("sk-test"),
            llm_model="primary-model",
            llm_rpm=6000.0,
            llm_rpd_cap=10,
            llm_max_retries=3,
            llm_base_backoff_seconds=0.5,
            llm_max_backoff_seconds=10.0,
        )
        client = LLMClient(
            settings,
            transport=transport,
            sleep_fn=sleeps.append,
            rng_fn=lambda a, b: 0.0,
        )
        text = client.complete([{"role": "user", "content": "hi"}])
        assert text == "ok"
        assert len(calls) == 3
        assert sleeps == [1.5, 1.0]
        assert client.rpd_used == 3
        assert client.rpd_remaining == 7

    def test_fallback_model_used_after_retryable_exhaustion(self) -> None:
        models_called: list[str] = []

        def transport(
            url: str,
            headers: Any,
            payload: dict[str, Any],
            timeout: float,
        ) -> tuple[int, dict[str, str], dict[str, Any]]:
            models_called.append(payload["model"])
            if payload["model"] == "primary":
                return (502, {}, {"error": "bad gateway"})
            return (200, {}, {"choices": [{"message": {"content": "from-fallback"}}]})

        settings = Settings(
            _env_file=None,
            llm_model="primary",
            fallback_model="backup",
            llm_max_retries=1,
            llm_base_backoff_seconds=0.0,
            llm_rpm=6000.0,
            llm_rpd_cap=10,
        )
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        assert client.complete([{"role": "user", "content": "ping"}]) == "from-fallback"
        assert models_called == ["primary", "primary", "backup"]

    def test_non_retryable_4xx_fails_immediately(self) -> None:
        attempts = 0

        def transport(
            url: str,
            headers: Any,
            payload: dict[str, Any],
            timeout: float,
        ) -> tuple[int, dict[str, str], dict[str, Any]]:
            nonlocal attempts
            attempts += 1
            return (400, {}, {"error": "bad request"})

        settings = Settings(_env_file=None, llm_max_retries=3, llm_rpm=6000.0, llm_rpd_cap=10)
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        with pytest.raises(LLMHTTPError) as exc_info:
            client.complete([{"role": "user", "content": "bad"}])
        assert exc_info.value.status_code == 400
        assert attempts == 1

    def test_daily_rpd_cap_and_date_rollover(self) -> None:
        current_day = dt.date(2026, 12, 23)
        counter = DailyRPDCounter(cap=2, date_fn=lambda: current_day)
        assert counter.consume() == 1
        assert counter.consume() == 2
        with pytest.raises(DailyRateLimitExceeded):
            counter.consume()

        current_day = dt.date(2026, 12, 24)
        assert counter.used == 0
        assert counter.remaining == 2
        assert counter.consume() == 1

    def test_token_bucket_paces_requests(self) -> None:
        now = 0.0
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now

        def fake_sleep(seconds: float) -> None:
            nonlocal now
            sleeps.append(seconds)
            now += seconds

        bucket = TokenBucket(rate_per_minute=60.0, capacity=1.0, clock_fn=fake_clock, sleep_fn=fake_sleep)
        assert bucket.acquire() == 0.0
        waited = bucket.acquire()
        assert pytest.approx(waited, abs=1e-6) == 1.0
        assert len(sleeps) == 1
        with pytest.raises(ValueError, match="exceed bucket capacity"):
            bucket.acquire(tokens=2.0)

    def test_retry_after_above_max_backoff_is_honored(self) -> None:
        responses = [
            (429, {"Retry-After": "45"}, {"error": "rate_limited"}),
            (200, {}, {"choices": [{"message": {"content": "ok"}}]}),
        ]
        sleeps: list[float] = []

        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            return responses.pop(0)

        settings = Settings(
            _env_file=None,
            llm_rpm=6000.0,
            llm_rpd_cap=10,
            llm_max_retries=2,
            llm_base_backoff_seconds=0.5,
            llm_max_backoff_seconds=30.0,
        )
        client = LLMClient(settings, transport=transport, sleep_fn=sleeps.append, rng_fn=lambda a, b: 0.0)
        assert client.complete([{"role": "user", "content": "hi"}]) == "ok"
        assert sleeps == [45.0]

    def test_transient_transport_error_retries_and_uses_fallback(self) -> None:
        import urllib.error

        called_models: list[str] = []

        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            called_models.append(payload["model"])
            if payload["model"] == "primary":
                raise urllib.error.URLError("temporary dns blip")
            return (200, {}, {"choices": [{"message": {"content": "recovered"}}]})

        settings = Settings(
            _env_file=None,
            llm_model="primary",
            fallback_model="backup",
            llm_rpm=6000.0,
            llm_rpd_cap=10,
            llm_max_retries=1,
            llm_base_backoff_seconds=0.0,
        )
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        assert client.complete([{"role": "user", "content": "hi"}]) == "recovered"
        assert called_models == ["primary", "primary", "backup"]

    def test_blank_temperature_and_max_tokens_omitted_for_reasoning_models(self) -> None:
        captured: list[dict[str, Any]] = []

        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            captured.append(payload)
            return (200, {}, {"choices": [{"message": {"content": "ok"}}]})

        settings = Settings(
            _env_file=None,
            llm_temperature="",  # type: ignore[arg-type]
            llm_max_tokens="",  # type: ignore[arg-type]
            llm_rpm=6000.0,
            llm_rpd_cap=10,
        )
        assert settings.llm_temperature is None
        assert settings.llm_max_tokens is None
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        assert client.complete([{"role": "user", "content": "hi"}]) == "ok"
        assert "temperature" not in captured[0]
        assert "max_tokens" not in captured[0]

    def test_multi_api_key_failover_on_429(self) -> None:
        seen_auth: list[str] = []

        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            seen_auth.append(headers.get("Authorization", ""))
            if headers.get("Authorization") == "Bearer key-one":
                return (429, {}, {"error": "quota exhausted"})
            return (200, {}, {"choices": [{"message": {"content": "from-key-two"}}]})

        settings = Settings(
            _env_file=None,
            llm_api_keys=SecretStr("key-one, key-two"),
            llm_rpm=6000.0,
            llm_rpd_cap=5,
            llm_max_retries=0,
            llm_base_backoff_seconds=0.0,
        )
        assert settings.resolved_api_keys() == ["key-one", "key-two"]
        assert len(settings.key_fingerprints()) == 2
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        assert client.complete([{"role": "user", "content": "hi"}]) == "from-key-two"
        assert seen_auth == ["Bearer key-one", "Bearer key-two"]
        # Subsequent request must stick to healthy key-two without re-hitting exhausted key-one
        assert client.complete([{"role": "user", "content": "hi2"}]) == "from-key-two"
        assert seen_auth == ["Bearer key-one", "Bearer key-two", "Bearer key-two"]

    def test_daily_quota_429_rotates_immediately_without_retries_or_sleep(self) -> None:
        seen_auth: list[str] = []
        sleeps: list[float] = []

        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            seen_auth.append(headers.get("Authorization", ""))
            if headers.get("Authorization") == "Bearer key-dead":
                return (429, {}, {"error": "Quota exceeded: GenerateRequestsPerDayPerProject"})
            return (200, {}, {"choices": [{"message": {"content": "recovered"}}]})

        settings = Settings(
            _env_file=None,
            llm_api_key=SecretStr("key-dead"),
            llm_api_key_2=SecretStr("key-alive"),
            llm_rpm=6000.0,
            llm_rpd_cap=5,
            llm_max_retries=4,
            llm_base_backoff_seconds=5.0,
        )
        client = LLMClient(settings, transport=transport, sleep_fn=sleeps.append)
        assert client.complete([{"role": "user", "content": "hi"}]) == "recovered"
        assert seen_auth == ["Bearer key-dead", "Bearer key-alive"]
        assert sleeps == []
        assert client.exhausted_key_count == 1

    def test_all_keys_exhausted_raises_daily_rate_limit_exceeded(self) -> None:
        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            return (429, {}, {"error": "requests per day exceeded"})

        settings = Settings(
            _env_file=None,
            llm_api_keys=SecretStr("k1, k2,"),
            llm_rpm=6000.0,
            llm_rpd_cap=5,
            llm_max_retries=3,
        )
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        with pytest.raises(DailyRateLimitExceeded):
            client.complete([{"role": "user", "content": "hi"}])
        assert client.exhausted_key_count == 2

    def test_transient_429_does_not_poison_key_or_block_fallback(self) -> None:
        calls: list[tuple[str, str]] = []

        def transport(url: str, headers: Any, payload: dict[str, Any], timeout: float) -> Any:
            calls.append((payload["model"], headers.get("Authorization", "")))
            if payload["model"] == "primary":
                return (429, {}, {"error": "rate limit", "request_id": "req_aRpd99"})
            return (200, {}, {"choices": [{"message": {"content": "from-fallback"}}]})

        settings = Settings(
            _env_file=None,
            llm_api_key=SecretStr("only-key"),
            llm_model="primary",
            fallback_model="backup",
            llm_rpm=6000.0,
            llm_rpd_cap=10,
            llm_max_retries=0,
            llm_base_backoff_seconds=0.0,
        )
        client = LLMClient(settings, transport=transport, sleep_fn=lambda _: None)
        assert client.complete([{"role": "user", "content": "hi"}]) == "from-fallback"
        assert client.exhausted_key_count == 0
        assert calls == [("primary", "Bearer only-key"), ("backup", "Bearer only-key")]
