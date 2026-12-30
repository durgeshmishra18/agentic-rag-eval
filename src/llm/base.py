"""Abstract LLM provider interface with structured outputs, timeouts, and bounded retries."""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from src.observability.cost_tracker import estimate_cost_usd
from src.observability.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

MessageRole = Literal["system", "user", "assistant"]


class LLMError(RuntimeError):
    """Base error raised by LLM provider clients."""


class LLMConfigurationError(LLMError):
    """Raised when provider configuration or credentials are missing/invalid."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds its configured timeout."""


class LLMStructuredOutputError(LLMError):
    """Raised when the model output cannot be parsed into the target Pydantic schema."""


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """Provider-agnostic chat message."""

    role: MessageRole
    content: str


@dataclass(frozen=True, slots=True)
class LLMUsage:
    """Token and cost accounting for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @classmethod
    def from_counts(
        cls,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
    ) -> LLMUsage:
        total = total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            estimated_cost_usd=cost,
        )


@dataclass(slots=True)
class LLMResponse(Generic[T]):
    """Normalized response returned by every LLM provider."""

    content: str
    provider: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    latency_ms: float = 0.0
    parsed: T | None = None
    raw: dict[str, Any] = field(default_factory=dict)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_payload(text: str) -> str:
    """Extract a JSON object/array string from raw model output."""
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        return stripped

    fence_match = _JSON_FENCE_RE.search(stripped)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if candidate.startswith(("{", "[")):
            return candidate

    # Fallback: locate outermost JSON object braces
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]

    return stripped


def validate_structured_output(text: str, schema: type[T]) -> T:
    """Parse raw model text as JSON and validate against a Pydantic v2 model."""
    payload_str = extract_json_payload(text)
    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        raise LLMStructuredOutputError(
            f"Invalid JSON for schema {schema.__name__}: {exc}. Raw output: {text[:400]!r}"
        ) from exc

    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise LLMStructuredOutputError(
            f"Schema validation failed for {schema.__name__}: {exc}"
        ) from exc


class BaseLLMClient(ABC):
    """Base async LLM client enforcing timeouts, bounded retries, and Pydantic outputs."""

    provider: str

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        max_output_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_output_tokens = max_output_tokens

    @abstractmethod
    async def _call_provider(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_output_tokens: int,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> LLMResponse[Any]:
        """Execute one provider HTTP/SDK call without retries."""

    async def _execute_with_retry(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> LLMResponse[Any]:
        temp = self.temperature if temperature is None else temperature
        max_tokens = self.max_output_tokens if max_output_tokens is None else max_output_tokens

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = await asyncio.wait_for(
                    self._call_provider(
                        messages,
                        temperature=temp,
                        max_output_tokens=max_tokens,
                        json_schema=json_schema,
                        schema_name=schema_name,
                    ),
                    timeout=self.timeout_seconds,
                )
                if response.latency_ms <= 0:
                    response.latency_ms = (time.perf_counter() - start) * 1000.0
                return response
            except TimeoutError as exc:
                last_exc = LLMTimeoutError(
                    f"{self.provider}:{self.model} timed out after {self.timeout_seconds}s "
                    f"(attempt {attempt + 1}/{self.max_retries + 1})"
                )
                logger.warning(
                    "llm_timeout",
                    extra={
                        "provider": self.provider,
                        "model": self.model,
                        "attempt": attempt + 1,
                        "timeout_seconds": self.timeout_seconds,
                    },
                )
                if attempt >= self.max_retries:
                    raise last_exc from exc
            except LLMConfigurationError:
                raise
            except LLMError as exc:
                last_exc = exc
                logger.warning(
                    "llm_call_failed",
                    extra={
                        "provider": self.provider,
                        "model": self.model,
                        "attempt": attempt + 1,
                        "error": str(exc),
                    },
                )
                if attempt >= self.max_retries:
                    raise

            await asyncio.sleep(min(2.0**attempt * 0.5, 4.0))

        assert last_exc is not None
        raise last_exc

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[None]:
        """Generate a free-form text completion."""
        return await self._execute_with_retry(
            messages,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[T]:
        """Generate and validate a response strictly matching a Pydantic schema."""
        json_schema = schema.model_json_schema()
        schema_instruction = (
            f"Respond ONLY with a valid JSON object matching this JSON Schema "
            f"({schema.__name__}):\n{json.dumps(json_schema)}"
        )

        augmented_messages = list(messages)
        if augmented_messages and augmented_messages[0].role == "system":
            augmented_messages[0] = LLMMessage(
                role="system",
                content=f"{augmented_messages[0].content}\n\n{schema_instruction}",
            )
        else:
            augmented_messages.insert(0, LLMMessage(role="system", content=schema_instruction))

        last_err: LLMStructuredOutputError | None = None
        for attempt in range(self.max_retries + 1):
            call_messages = augmented_messages
            if last_err is not None:
                call_messages = [
                    *augmented_messages,
                    LLMMessage(
                        role="user",
                        content=(
                            f"Your previous response failed schema validation: {last_err}. "
                            f"Return ONLY valid JSON matching {schema.__name__}."
                        ),
                    ),
                ]
            response = await self._execute_with_retry(
                call_messages,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_schema=json_schema,
                schema_name=schema.__name__,
            )
            try:
                parsed = validate_structured_output(response.content, schema)
                return LLMResponse(
                    content=response.content,
                    provider=response.provider,
                    model=response.model,
                    usage=response.usage,
                    latency_ms=response.latency_ms,
                    parsed=parsed,
                    raw=response.raw,
                )
            except LLMStructuredOutputError as exc:
                last_err = exc
                logger.warning(
                    "llm_structured_output_invalid",
                    extra={
                        "provider": self.provider,
                        "model": self.model,
                        "schema": schema.__name__,
                        "attempt": attempt + 1,
                        "error": str(exc),
                    },
                )
                if attempt >= self.max_retries:
                    raise

        assert last_err is not None
        raise last_err

    async def aclose(self) -> None:
        """Optional hook to release underlying HTTP connections."""
        return None
