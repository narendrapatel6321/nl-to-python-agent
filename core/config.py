"""Configuration via pydantic-settings and OpenAI-compatible LLM client."""

from __future__ import annotations

import datetime as dt
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
_UNSET: Any = object()

TransportFn = Callable[
    [str, Mapping[str, str], dict[str, Any], float],
    tuple[int, Mapping[str, str], dict[str, Any]],
]


class Settings(BaseSettings):
    """Control-plane settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", Path(".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_api_key_2: SecretStr = SecretStr("")
    llm_api_keys: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    fallback_model: str | None = None
    llm_temperature: float | None = None
    llm_max_tokens: int | None = None
    llm_rpm: float = Field(default=60.0, gt=0)
    llm_rpd_cap: int = Field(default=1000, gt=0)
    llm_max_retries: int = Field(default=4, ge=0)
    llm_base_backoff_seconds: float = Field(default=0.5, ge=0)
    llm_max_backoff_seconds: float = Field(default=30.0, ge=0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    trust_generated_code: bool = False
    sandbox_backend: Literal["local", "docker"] = "local"
    sandbox_docker_image: str = "nl-to-python-agent-sandbox:latest"
    mcp_disable_llm: bool = False
    mcp_allowed_data_root: str | None = None
    mcp_allowed_output_root: str | None = None
    mcp_workspace_dir: str | None = None

    @field_validator("llm_temperature", "llm_max_tokens", "fallback_model", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("sandbox_backend", mode="before")
    @classmethod
    def _validate_sandbox_backend(cls, value: Any) -> Any:
        if not isinstance(value, str) or value not in {"local", "docker"}:
            raise ValueError(
                f"Invalid SANDBOX_BACKEND={value!r}; expected strictly 'local' or 'docker'."
            )
        return value

    @field_validator("sandbox_docker_image", mode="before")
    @classmethod
    def _validate_sandbox_docker_image(cls, value: Any) -> Any:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("SANDBOX_DOCKER_IMAGE must be a non-empty image reference.")
        return value.strip()

    def resolved_api_keys(self) -> list[str]:
        """Return deduplicated API keys from LLM_API_KEYS, LLM_API_KEY, and LLM_API_KEY_2."""
        raw_pool = self.llm_api_keys.get_secret_value()
        keys: list[str] = []
        seen: set[str] = set()
        candidates = [
            *(part.strip() for part in raw_pool.split(",")),
            self.llm_api_key.get_secret_value().strip(),
            self.llm_api_key_2.get_secret_value().strip(),
        ]
        for cleaned in candidates:
            if cleaned and cleaned not in seen:
                keys.append(cleaned)
                seen.add(cleaned)
        return keys

    def key_fingerprints(self) -> list[str]:
        """Return short non-secret SHA-256 prefixes to verify distinct configured keys."""
        import hashlib

        return [hashlib.sha256(k.encode("utf-8")).hexdigest()[:6] for k in self.resolved_api_keys()]


def load_settings(load_env_file: bool = True) -> Settings:
    """Load control-plane Settings, optionally skipping .env files (zero-LLM mode)."""
    if load_env_file:
        return Settings()
    return Settings(_env_file=None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached control-plane Settings instance."""
    return load_settings(load_env_file=True)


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
            try:
                parsed = json.loads(raw_body) if raw_body else {}
            except json.JSONDecodeError as exc:
                raise LLMClientError(f"LLM returned invalid JSON: {exc}") from exc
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


_DAILY_QUOTA_RE = re.compile(
    r"(?:requests\s*per\s*day|requests_per_day|requestsperday|per\s+day|per_day|\brpd\b)",
    re.IGNORECASE,
)


def _is_daily_quota_429(body: Mapping[str, Any], retry_after: float | None) -> bool:
    """Detect daily-quota 429 responses that should rotate keys immediately."""
    if retry_after is not None and retry_after > 300.0:
        return True
    blob = json.dumps(body)
    return bool(_DAILY_QUOTA_RE.search(blob))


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
        self._api_keys = self._settings.resolved_api_keys()
        slot_count = max(1, len(self._api_keys))
        self._buckets = [
            TokenBucket(
                self._settings.llm_rpm,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
            )
            for _ in range(slot_count)
        ]
        self._bucket = self._buckets[0]
        self._key_index = 0
        self._exhausted_keys: set[int] = set()
        self._key_lock = threading.Lock()
        self._rpd_counters = [
            DailyRPDCounter(self._settings.llm_rpd_cap, date_fn=date_fn)
            for _ in range(slot_count)
        ]
        self._rpd = self._rpd_counters[0]

    @property
    def settings(self) -> Settings:
        return self._settings

    def _clear_rolled_exhausted_locked(self) -> None:
        for idx in list(self._exhausted_keys):
            if self._rpd_counters[idx].used == 0 and self._rpd_counters[idx].remaining > 0:
                self._exhausted_keys.discard(idx)

    @property
    def rpd_used(self) -> int:
        return sum(counter.used for counter in self._rpd_counters)

    @property
    def rpd_remaining(self) -> int:
        with self._key_lock:
            self._clear_rolled_exhausted_locked()
            return sum(
                counter.remaining
                for idx, counter in enumerate(self._rpd_counters)
                if idx not in self._exhausted_keys
            )

    @property
    def exhausted_key_count(self) -> int:
        with self._key_lock:
            self._clear_rolled_exhausted_locked()
            return len(self._exhausted_keys)

    def _endpoint_url(self) -> str:
        return f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"

    def _headers(self, api_key: str | None = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        resolved = api_key if api_key is not None else (
            self._api_keys[self._key_index] if self._api_keys else ""
        )
        if resolved:
            headers["Authorization"] = f"Bearer {resolved}"
        return headers

    def _current_key_slot(
        self,
        *,
        skip_indices: set[int] | None = None,
    ) -> tuple[int, str, DailyRPDCounter, TokenBucket]:
        with self._key_lock:
            self._clear_rolled_exhausted_locked()
            slot_count = len(self._rpd_counters)
            skipped = skip_indices or set()
            for offset in range(slot_count):
                idx = (self._key_index + offset) % slot_count
                if idx not in self._exhausted_keys and idx not in skipped:
                    self._key_index = idx
                    self._rpd = self._rpd_counters[idx]
                    self._bucket = self._buckets[idx]
                    key = self._api_keys[idx] if self._api_keys else ""
                    return idx, key, self._rpd_counters[idx], self._buckets[idx]
            raise DailyRateLimitExceeded("All configured LLM API keys are exhausted for this run")

    def _next_transient_key_exists(self, tried_keys: set[int]) -> bool:
        with self._key_lock:
            self._clear_rolled_exhausted_locked()
            return any(
                idx not in self._exhausted_keys and idx not in tried_keys
                for idx in range(len(self._rpd_counters))
            )

    def _mark_key_exhausted(self, failed_idx: int) -> bool:
        """Mark a key dead for the rest of the run; return True if another healthy key exists."""
        with self._key_lock:
            self._exhausted_keys.add(failed_idx)
            slot_count = len(self._rpd_counters)
            for offset in range(1, slot_count):
                cand = (failed_idx + offset) % slot_count
                if cand not in self._exhausted_keys:
                    self._key_index = cand
                    self._rpd = self._rpd_counters[cand]
                    self._bucket = self._buckets[cand]
                    return True
            return False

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
        temperature: float | None,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        url = self._endpoint_url()
        last_error: LLMClientError | None = None
        tried_keys: set[int] = set()
        max_key_attempts = max(1, len(self._api_keys))

        while len(tried_keys) < max_key_attempts:
            key_idx, api_key, rpd_counter, bucket = self._current_key_slot(skip_indices=tried_keys)
            tried_keys.add(key_idx)
            headers = self._headers(api_key)
            rotate_key = False

            for attempt in range(self._settings.llm_max_retries + 1):
                try:
                    rpd_counter.consume()
                except DailyRateLimitExceeded as exc:
                    last_error = exc
                    if self._mark_key_exhausted(key_idx):
                        rotate_key = True
                        break
                    raise DailyRateLimitExceeded(
                        "All configured LLM API keys reached their daily request cap"
                    ) from exc
                bucket.acquire()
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
                    if not isinstance(body, dict):
                        raise LLMClientError("LLM returned non-object JSON response")
                    return body

                retry_after = _parse_retry_after(resp_headers)
                error_msg = f"LLM HTTP {status} for model={model}"
                last_error = LLMHTTPError(
                    status,
                    error_msg,
                    body=json.dumps(body),
                    retry_after=retry_after,
                )

                if not _is_retryable_status(status):
                    raise last_error

                # Daily quota 429: mark this key dead and rotate immediately without sleeping.
                if status == 429 and _is_daily_quota_429(body, retry_after):
                    if self._mark_key_exhausted(key_idx):
                        rotate_key = True
                        break
                    raise DailyRateLimitExceeded(
                        "All configured LLM API keys hit daily quota (HTTP 429)"
                    ) from last_error

                if attempt >= self._settings.llm_max_retries:
                    # Transient 429: rotate only for THIS call; do not permanently poison the key.
                    if status == 429 and self._next_transient_key_exists(tried_keys):
                        rotate_key = True
                        break
                    raise last_error

                delay = self._backoff_delay(attempt, retry_after)
                if delay > 0:
                    self._sleep(delay)

            if not rotate_key:
                break

        assert last_error is not None
        raise last_error

    def _resolve_temperature(self, temperature: Any) -> float | None:
        return self._settings.llm_temperature if temperature is _UNSET else temperature

    def _resolve_max_tokens(self, max_tokens: Any) -> int | None:
        return self._settings.llm_max_tokens if max_tokens is _UNSET else max_tokens

    def chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: Any = _UNSET,
        max_tokens: Any = _UNSET,
    ) -> dict[str, Any]:
        """Execute a chat completion with retries, optional key rotation, and fallback model."""
        primary_model = model or self._settings.llm_model
        eff_temp = self._resolve_temperature(temperature)
        eff_max_tokens = self._resolve_max_tokens(max_tokens)
        try:
            return self._call_model_with_retries(
                primary_model,
                messages,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
            )
        except LLMHTTPError as exc:
            fallback = self._settings.fallback_model
            if fallback and fallback != primary_model and _is_retryable_status(exc.status_code):
                return self._call_model_with_retries(
                    fallback,
                    messages,
                    temperature=eff_temp,
                    max_tokens=eff_max_tokens,
                )
            raise
        except LLMClientError as exc:
            fallback = self._settings.fallback_model
            if fallback and fallback != primary_model and not isinstance(exc, DailyRateLimitExceeded):
                return self._call_model_with_retries(
                    fallback,
                    messages,
                    temperature=eff_temp,
                    max_tokens=eff_max_tokens,
                )
            raise

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: Any = _UNSET,
        max_tokens: Any = _UNSET,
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
