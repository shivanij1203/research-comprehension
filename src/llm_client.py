"""Cached model client that routes to a hosted provider or local Ollama.

Every call goes through APICache → either hits cache (free) or makes a real
API call. Real cost is logged for the cost report.

Pricing table below is in USD per token; values were the published rates
at the time of build. Local model runs cost $0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .cache import APICache, CacheEntry

# Pricing in USD per token
PRICING = {
    "claude-haiku-4-5":   {"input": 1.00 / 1_000_000, "output": 5.00 / 1_000_000},
    "claude-sonnet-4-6":  {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "qwen2.5:7b-instruct": {"input": 0.0, "output": 0.0},
    "qwen2.5:7b":          {"input": 0.0, "output": 0.0},
}


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cached: bool
    model: str


def _calc_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING.get(model)
    if not rates:
        # Unknown model — log but don't crash. Return zero so we don't double-count.
        return 0.0
    return rates["input"] * input_tokens + rates["output"] * output_tokens


class LLMClient:
    def __init__(self, cache: APICache):
        self.cache = cache
        self._anthropic = None
        self._ollama = None

    def _get_anthropic(self):
        if self._anthropic is None:
            import anthropic
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not set in environment")
            self._anthropic = anthropic.Anthropic(api_key=api_key)
        return self._anthropic

    def _get_ollama(self):
        if self._ollama is None:
            import ollama
            base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
            self._ollama = ollama.Client(host=base)
        return self._ollama

    def call(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Make a cached model call. Routes by model name prefix."""
        params = {
            "system": system,
            "user": user,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if model.startswith("claude-"):
            provider = "anthropic"

            def call_fn() -> tuple[Any, float]:
                client = self._get_anthropic()
                response = client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                input_tokens = response.usage.input_tokens
                output_tokens = response.usage.output_tokens
                cost = _calc_cost(model, input_tokens, output_tokens)
                payload = {
                    "text": response.content[0].text if response.content else "",
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "stop_reason": response.stop_reason,
                }
                return payload, cost

        elif model.startswith("qwen") or "/" in model:
            provider = "ollama"

            def call_fn() -> tuple[Any, float]:
                client = self._get_ollama()
                response = client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    options={"temperature": temperature, "num_predict": max_tokens},
                )
                msg = response.get("message", {}).get("content", "")
                # Ollama reports prompt_eval_count and eval_count
                input_tokens = response.get("prompt_eval_count", 0)
                output_tokens = response.get("eval_count", 0)
                payload = {
                    "text": msg,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "stop_reason": "stop",
                }
                return payload, 0.0  # local = free
        else:
            raise ValueError(f"unknown model: {model}")

        entry: CacheEntry = self.cache.get_or_call(provider, model, params, call_fn)
        r = entry.response
        return LLMResponse(
            text=r["text"],
            input_tokens=r["input_tokens"],
            output_tokens=r["output_tokens"],
            cost_usd=entry.cost_usd,
            cached=entry.cached,
            model=model,
        )
