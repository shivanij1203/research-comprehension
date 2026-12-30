"""sha256-keyed disk cache for API calls.

Every model API call hashes its full inputs and writes the response to disk.
Re-runs hit the cache and cost $0. Critical for staying under the $30 cap
during iterative development.

Usage:
    cache = APICache("cache")
    entry = cache.get_or_call(
        provider="<provider>",
        model="<model-id>",
        params={"messages": [...], "max_tokens": 1024, "temperature": 0},
        call_fn=lambda: <make the call, return (response, cost_usd)>,
    )

Each cached entry stores:
    - the inputs (for audit)
    - the response (for replay)
    - cost in USD (for the cost report)
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class CacheEntry:
    key: str
    provider: str
    model: str
    params_hash: str
    response: Any
    cost_usd: float
    timestamp: float
    cached: bool


class APICache:
    """Disk-backed cache keyed by sha256(provider + model + params)."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cost_log_path = self.cache_dir / "_cost_log.jsonl"
        self._total_cost: float | None = None  # lazy-loaded

    @staticmethod
    def _hash_params(params: dict[str, Any]) -> str:
        canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _key(self, provider: str, model: str, params: dict[str, Any]) -> str:
        h = self._hash_params({"provider": provider, "model": model, **params})
        return h

    def _path(self, key: str) -> Path:
        # Shard into subdirectories by first 2 hex chars to avoid huge dirs
        return self.cache_dir / key[:2] / f"{key}.json"

    def get(self, provider: str, model: str, params: dict[str, Any]) -> CacheEntry | None:
        key = self._key(provider, model, params)
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            return None
        return CacheEntry(
            key=key,
            provider=data["provider"],
            model=data["model"],
            params_hash=data["params_hash"],
            response=data["response"],
            cost_usd=data["cost_usd"],
            timestamp=data["timestamp"],
            cached=True,
        )

    def put(
        self,
        provider: str,
        model: str,
        params: dict[str, Any],
        response: Any,
        cost_usd: float,
    ) -> CacheEntry:
        key = self._key(provider, model, params)
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "provider": provider,
            "model": model,
            "params_hash": self._hash_params(params),
            "params_preview": {k: v for k, v in params.items() if k != "messages"},
            "response": response,
            "cost_usd": cost_usd,
            "timestamp": time.time(),
        }
        path.write_text(json.dumps(entry, indent=2))
        self._log_cost(key, provider, model, cost_usd, entry["timestamp"])
        return CacheEntry(
            key=key, provider=provider, model=model,
            params_hash=entry["params_hash"], response=response,
            cost_usd=cost_usd, timestamp=entry["timestamp"], cached=False,
        )

    def _log_cost(self, key: str, provider: str, model: str, cost_usd: float, timestamp: float) -> None:
        with self._cost_log_path.open("a") as f:
            f.write(json.dumps({
                "key": key,
                "provider": provider,
                "model": model,
                "cost_usd": cost_usd,
                "timestamp": timestamp,
                "cached": False,
            }) + "\n")
        self._total_cost = None  # invalidate cache

    def get_or_call(
        self,
        provider: str,
        model: str,
        params: dict[str, Any],
        call_fn: Callable[[], tuple[Any, float]],
    ) -> CacheEntry:
        """Get from cache, or call the API and cache the result.

        call_fn must return (response_dict, cost_usd).
        """
        hit = self.get(provider, model, params)
        if hit is not None:
            return hit
        response, cost_usd = call_fn()
        return self.put(provider, model, params, response, cost_usd)

    def total_cost(self) -> float:
        """Total USD spent across all cached calls (excludes cache hits)."""
        if self._total_cost is not None:
            return self._total_cost
        if not self._cost_log_path.exists():
            self._total_cost = 0.0
            return 0.0
        total = 0.0
        with self._cost_log_path.open() as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    total += float(entry.get("cost_usd", 0))
                except (json.JSONDecodeError, ValueError):
                    continue
        self._total_cost = total
        return total

    def cost_breakdown(self) -> dict[str, float]:
        """Return total cost grouped by (provider, model)."""
        breakdown: dict[str, float] = {}
        if not self._cost_log_path.exists():
            return breakdown
        with self._cost_log_path.open() as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    label = f"{entry['provider']}/{entry['model']}"
                    breakdown[label] = breakdown.get(label, 0) + float(entry.get("cost_usd", 0))
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue
        return breakdown


class CostOnlyCache(APICache):
    """For questions about someone's own documents: logs what a call cost and keeps nothing else.

    APICache saves the prompt and the answer, and here both quote private files.
    The price of keeping nothing is that asking the same question again costs again.
    """

    def get(self, provider: str, model: str, params: dict[str, Any]) -> CacheEntry | None:
        return None

    def put(self, provider: str, model: str, params: dict[str, Any], response: Any, cost_usd: float) -> CacheEntry:
        now = time.time()
        self._log_cost("", provider, model, cost_usd, now)
        return CacheEntry(key="", provider=provider, model=model, params_hash="", response=response,
                          cost_usd=cost_usd, timestamp=now, cached=False)
