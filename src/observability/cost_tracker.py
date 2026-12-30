"""Token usage and estimated USD cost tracking per LLM call and RAG query."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Approximate pricing in USD per 1,000,000 tokens (input, output).
# Update as provider pricing changes; unknown models default to (0.0, 0.0).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Gemini
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    # Groq
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "mixtral-8x7b-32768": (0.24, 0.24),
    # Local Ollama (self-hosted)
    "llama3.2": (0.0, 0.0),
    "qwen2.5": (0.0, 0.0),
    "mistral": (0.0, 0.0),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a single model invocation."""
    normalized = model.lower().strip()
    pricing = MODEL_PRICING_PER_1M.get(normalized)
    if pricing is None:
        # Prefix match for versioned model aliases (e.g. gpt-4o-mini-2024-07-18)
        for prefix, rates in MODEL_PRICING_PER_1M.items():
            if normalized.startswith(prefix):
                pricing = rates
                break
    if pricing is None:
        return 0.0

    input_rate, output_rate = pricing
    return round(
        (prompt_tokens / 1_000_000.0) * input_rate + (completion_tokens / 1_000_000.0) * output_rate,
        8,
    )


@dataclass(slots=True)
class StepCostRecord:
    """Accounting entry for a single pipeline step or LLM call."""

    step: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float


@dataclass(slots=True)
class QueryCostAccumulator:
    """Accumulates latency, token counts, and estimated USD cost for one query."""

    records: list[StepCostRecord] = field(default_factory=list)

    def record(
        self,
        *,
        step: str,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        estimated_cost_usd: float | None = None,
    ) -> None:
        total = prompt_tokens + completion_tokens
        cost = (
            estimated_cost_usd
            if estimated_cost_usd is not None
            else estimate_cost_usd(model, prompt_tokens, completion_tokens)
        )
        self.records.append(
            StepCostRecord(
                step=step,
                model=model,
                provider=provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total,
                latency_ms=round(latency_ms, 2),
                estimated_cost_usd=cost,
            )
        )

    @property
    def prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.records)

    @property
    def completion_tokens(self) -> int:
        return sum(r.completion_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def estimated_cost_usd(self) -> float:
        return round(sum(r.estimated_cost_usd for r in self.records), 8)

    @property
    def llm_calls(self) -> int:
        return len(self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "llm_calls": self.llm_calls,
            "breakdown": [
                {
                    "step": r.step,
                    "provider": r.provider,
                    "model": r.model,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "total_tokens": r.total_tokens,
                    "latency_ms": r.latency_ms,
                    "estimated_cost_usd": r.estimated_cost_usd,
                }
                for r in self.records
            ],
        }
