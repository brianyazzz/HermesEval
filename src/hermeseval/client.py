"""Async Nous Research API client wrapping the OpenAI SDK with retry logic and rate limiting."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import AsyncOpenAI, APIError, RateLimitError, APITimeoutError, APIConnectionError

from hermeseval.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Tracks token usage for a single request."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    timestamp: float = field(default_factory=time.time)

    @property
    def cost_estimate(self) -> float:
        """Rough cost estimate based on default pricing."""
        return (self.prompt_tokens * 0.001 + self.completion_tokens * 0.002) / 1000


@dataclass
class RateLimiter:
    """Token bucket rate limiter for API calls."""

    max_requests_per_minute: int = 60
    max_tokens_per_minute: int = 100_000
    _request_timestamps: list[float] = field(default_factory=list)
    _token_counts: list[tuple[float, int]] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def acquire(self, estimated_tokens: int = 0) -> None:
        """Wait until rate limit allows the request."""
        async with self._lock:
            now = time.time()
            window_start = now - 60.0

            # Clean old entries
            self._request_timestamps = [
                ts for ts in self._request_timestamps if ts > window_start
            ]
            self._token_counts = [
                (ts, count) for ts, count in self._token_counts if ts > window_start
            ]

            # Check request rate
            if len(self._request_timestamps) >= self.max_requests_per_minute:
                sleep_time = self._request_timestamps[0] - window_start
                if sleep_time > 0:
                    logger.debug("Rate limited (requests), sleeping %.2fs", sleep_time)
                    await asyncio.sleep(sleep_time)

            # Check token rate
            current_tokens = sum(count for _, count in self._token_counts)
            if current_tokens + estimated_tokens > self.max_tokens_per_minute:
                sleep_time = self._token_counts[0][0] - window_start if self._token_counts else 1.0
                if sleep_time > 0:
                    logger.debug("Rate limited (tokens), sleeping %.2fs", sleep_time)
                    await asyncio.sleep(sleep_time)

            self._request_timestamps.append(time.time())
            if estimated_tokens > 0:
                self._token_counts.append((time.time(), estimated_tokens))

    def record_usage(self, tokens: int) -> None:
        """Record actual token usage after a request completes."""
        self._token_counts.append((time.time(), tokens))


class NousClient:
    """Async client for the Nous Research API with retry logic and token tracking."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.eval_config.timeout_seconds,
        )
        self._rate_limiter = RateLimiter()
        self._usage_history: list[TokenUsage] = []
        self._lock = asyncio.Lock()

    @property
    def total_tokens_used(self) -> int:
        """Total tokens used across all requests."""
        return sum(u.total_tokens for u in self._usage_history)

    @property
    def total_cost_estimate(self) -> float:
        """Total estimated cost across all requests."""
        return sum(u.cost_estimate for u in self._usage_history)

    async def chat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Make a chat completion request with retry logic and rate limiting.

        Returns the full response dict including usage information.
        """
        estimated_tokens = sum(len(m.get("content", "")) // 4 for m in messages)
        await self._rate_limiter.acquire(estimated_tokens)

        last_error: Optional[Exception] = None
        max_retries = self.settings.eval_config.max_retries
        base_delay = self.settings.eval_config.retry_base_delay

        for attempt in range(max_retries + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop=stop,
                    **kwargs,
                )

                # Track usage
                usage = TokenUsage(
                    prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
                    completion_tokens=response.usage.completion_tokens if response.usage else 0,
                    total_tokens=response.usage.total_tokens if response.usage else 0,
                    model=model,
                )
                async with self._lock:
                    self._usage_history.append(usage)

                self._rate_limiter.record_usage(usage.total_tokens)

                logger.debug(
                    "Completion for %s: %d tokens (attempt %d)",
                    model,
                    usage.total_tokens,
                    attempt + 1,
                )

                return {
                    "id": response.id,
                    "model": response.model,
                    "content": response.choices[0].message.content if response.choices else "",
                    "finish_reason": response.choices[0].finish_reason if response.choices else None,
                    "usage": {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    },
                }

            except RateLimitError as e:
                last_error = e
                delay = base_delay * (2 ** attempt) * 2  # Extra backoff for rate limits
                logger.warning(
                    "Rate limited on attempt %d/%d for %s, retrying in %.1fs",
                    attempt + 1,
                    max_retries + 1,
                    model,
                    delay,
                )
                await asyncio.sleep(delay)

            except (APITimeoutError, APIConnectionError) as e:
                last_error = e
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    "Transient error on attempt %d/%d for %s: %s, retrying in %.1fs",
                    attempt + 1,
                    max_retries + 1,
                    model,
                    type(e).__name__,
                    delay,
                )
                await asyncio.sleep(delay)

            except APIError as e:
                if e.status_code and e.status_code >= 500:
                    last_error = e
                    delay = base_delay * (2 ** attempt)
                    logger.warning(
                        "Server error %d on attempt %d/%d for %s, retrying in %.1fs",
                        e.status_code,
                        attempt + 1,
                        max_retries + 1,
                        model,
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error("Non-retryable API error for %s: %s", model, e)
                    raise

        logger.error("All %d attempts failed for %s", max_retries + 1, model)
        raise last_error  # type: ignore[misc]

    async def check_budget(self) -> bool:
        """Check if we're within the token budget."""
        budget = self.settings.token_budget
        total = self.total_tokens_used

        if total >= budget.daily_limit:
            logger.error("Daily token budget exceeded: %d / %d", total, budget.daily_limit)
            return False

        if total >= budget.daily_limit * budget.alert_threshold:
            logger.warning(
                "Approaching daily token budget: %d / %d (%.0f%%)",
                total,
                budget.daily_limit,
                (total / budget.daily_limit) * 100,
            )

        return True

    async def list_models(self) -> list[str]:
        """List available models from the API."""
        try:
            models = await self._client.models.list()
            return [m.id for m in models.data]
        except APIError as e:
            logger.error("Failed to list models: %s", e)
            raise

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    async def __aenter__(self) -> "NousClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    def get_usage_summary(self) -> dict[str, Any]:
        """Get a summary of token usage."""
        by_model: dict[str, int] = {}
        for usage in self._usage_history:
            by_model[usage.model] = by_model.get(usage.model, 0) + usage.total_tokens

        return {
            "total_requests": len(self._usage_history),
            "total_tokens": self.total_tokens_used,
            "total_cost_estimate": self.total_cost_estimate,
            "by_model": by_model,
        }
