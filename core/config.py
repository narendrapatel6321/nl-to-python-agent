"""Configuration via pydantic-settings and OpenAI-compatible LLM client."""

from __future__ import annotations

import datetime as dt
import json
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

TransportFn = Callable[
    [str, Mapping[str, str], dict[str, Any], float],
    tuple[int, Mapping[str, str], dict[str, Any]],
]


class Settings(BaseSettings):
    """Control-plane settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    fallback_model: str | None = None
    llm_rpm: float = Field(default=60.0, gt=0)
    llm_rpd_cap: int = Field(default=1000, gt=0)
    llm_max_retries: int = Field(default=4, ge=0)
    llm_base_backoff_seconds: float = Field(default=0.5, ge=0)
    llm_max_backoff_seconds: float = Field(default=30.0, ge=0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    trust_generated_code: bool = False
    mcp_allowed_data_root: str | None = None
    mcp_workspace_dir: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached control-plane Settings instance."""
    return Settings()


class LLMClientError(RuntimeError):
    """Base error raised by LLMClient."""


class DailyRateLimitExceeded(LLMClientError):
    """Raised when the daily RPD stop-counter reaches its configured cap."""


class LLMHTTPError(LLMClientError):
    """Raised when an HTTP error response from the LLM endpoint is not recovered."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        body: str = "",
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.retry_after = retry_after


class TokenBucket:
    """Thread-safe token bucket limiter for request pacing."""

    def __init__(
        self,
        rate_per_minute: float,
        *,
        capacity: float | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be > 0")
        self._rate_per_second = rate_per_minute / 60.0
        self._capacity = capacity if capacity is not None else max(1.0, min(rate_per_minute, 60.0))
        self._tokens = self._capacity
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._last_refill = self._clock()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> float:
        """Wait until `tokens` are available; return total seconds slept."""
        if tokens > self._capacity:
            raise ValueError(
                f"Requested tokens ({tokens}) exceed bucket capacity ({self._capacity})"
            )
        slept = 0.0
        while True:
            with self._lock:
                now = self._clock()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_second)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return slept
                deficit = tokens - self._tokens
                wait_seconds = deficit / self._rate_per_second
            self._sleep(wait_seconds)
            slept += wait_seconds


class DailyRPDCounter:
    """Thread-safe UTC daily request-per-day stop-counter."""

    def __init__(
        self,
        cap: int,
        *,
        date_fn: Callable[[], dt.date] | None = None,
    ) -> None:
        if cap <= 0:
            raise ValueError("cap must be > 0")
        self._cap = cap
        self._date_fn = date_fn or (lambda: dt.datetime.now(dt.timezone.utc).date())
        self._current_date = self._date_fn()
        self._count = 0
        self._lock = threading.Lock()

    def _roll_if_needed(self) -> None:
        today = self._date_fn()
        if today != self._current_date:
            self._current_date = today
            self._count = 0

    @property
    def cap(self) -> int:
        return self._cap

    @property
    def used(self) -> int:
        with self._lock:
            self._roll_if_needed()
            return self._count

    @property
    def remaining(self) -> int:
        with self._lock:
            self._roll_if_needed()
            return max(0, self._cap - self._count)

    def consume(self) -> int:
        """Increment today's count or raise DailyRateLimitExceeded."""
        with self._lock:
            self._roll_if_needed()
            if self._count >= self._cap:
                raise DailyRateLimitExceeded(
                    f"Daily LLM request cap ({self._cap}) reached for {self._current_date.isoformat()}"
                )
            self._count += 1
            return self._count


def _default_transport(
    url: str,
    headers: Mapping[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> tuple[int, Mapping[str, str], dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw_body) if raw_body else {}
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, parsed
    except urllib.error.HTTPError as exc:
        raw_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            parsed = json.loads(raw_body) if raw_body else {"error": raw_body}
        except json.JSONDecodeError:
            parsed = {"error": raw_body}
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return int(exc.code), resp_headers, parsed
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMClientError(f"LLM transport error: {exc}") from exc


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                parsed = float(value.strip())
                return parsed if parsed >= 0 else None
            except ValueError:
                return None
    return None


_RETRY_AFTER_MAX_SECONDS = 120.0


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


class LLMClient:
    """OpenAI-compatible chat-completions client with pacing, backoff, and daily RPD cap."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: TransportFn | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        date_fn: Callable[[], dt.date] | None = None,
        rng_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._transport = transport or _default_transport
        self._sleep = sleep_fn
        self._rng = rng_fn
        self._bucket = TokenBucket(
            self._settings.llm_rpm,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )
        self._rpd = DailyRPDCounter(self._settings.llm_rpd_cap, date_fn=date_fn)

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def rpd_used(self) -> int:
        return self._rpd.used

    @property
    def rpd_remaining(self) -> int:
        return self._rpd.remaining

    def _endpoint_url(self) -> str:
        return f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self._settings.llm_api_key.get_secret_value()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _backoff_delay(self, attempt: int, retry_after: float | None) -> float:
        exp_delay = min(
            self._settings.llm_max_backoff_seconds,
            self._settings.llm_base_backoff_seconds * (2**attempt),
        )
        jitter = self._rng(0.0, exp_delay * 0.5) if exp_delay > 0 else 0.0
        delay = min(self._settings.llm_max_backoff_seconds, exp_delay + jitter)
        if retry_after is not None:
            ceiling = max(self._settings.llm_max_backoff_seconds, _RETRY_AFTER_MAX_SECONDS)
            delay = min(ceiling, max(delay, retry_after))
        return delay

    def _call_model_with_retries(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        url = self._endpoint_url()
        headers = self._headers()
        last_error: LLMClientError | None = None

        for attempt in range(self._settings.llm_max_retries + 1):
            self._rpd.consume()
            self._bucket.acquire()
            try:
                status, resp_headers, body = self._transport(
                    url,
                    headers,
                    payload,
                    self._settings.llm_timeout_seconds,
                )
            except (LLMClientError, TimeoutError, urllib.error.URLError, OSError) as exc:
                last_error = exc if isinstance(exc, LLMClientError) else LLMClientError(f"LLM transport error: {exc}")
                if attempt >= self._settings.llm_max_retries:
                    raise last_error
                delay = self._backoff_delay(attempt, None)
                if delay > 0:
                    self._sleep(delay)
                continue

            if 200 <= status < 300:
                return body

            retry_after = _parse_retry_after(resp_headers)
            error_msg = f"LLM HTTP {status} for model={model}"
            last_error = LLMHTTPError(
                status,
                error_msg,
                body=json.dumps(body),
                retry_after=retry_after,
            )

            if not _is_retryable_status(status) or attempt >= self._settings.llm_max_retries:
                raise last_error

            delay = self._backoff_delay(attempt, retry_after)
            if delay > 0:
                self._sleep(delay)

        assert last_error is not None
        raise last_error

    def chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Execute a chat completion with retries and optional fallback model."""
        primary_model = model or self._settings.llm_model
        try:
            return self._call_model_with_retries(
                primary_model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except LLMHTTPError as exc:
            fallback = self._settings.fallback_model
            if fallback and fallback != primary_model and _is_retryable_status(exc.status_code):
                return self._call_model_with_retries(
                    fallback,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            raise
        except LLMClientError as exc:
            fallback = self._settings.fallback_model
            if fallback and fallback != primary_model and not isinstance(exc, DailyRateLimitExceeded):
                return self._call_model_with_retries(
                    fallback,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            raise

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Return assistant text content from a chat completion."""
        response = self.chat_completion(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choices = response.get("choices") or []
        if not choices:
            raise LLMClientError("LLM response contained no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMClientError("LLM response choice message content is missing or non-string")
        return content
