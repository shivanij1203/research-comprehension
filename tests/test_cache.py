"""Smoke test for the API cache layer."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cache import APICache


def test_cache_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        cache = APICache(tmp)
        params = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}

        call_count = {"n": 0}

        def call_fn():
            call_count["n"] += 1
            return ({"content": [{"text": "hello"}]}, 0.0001)

        # First call: miss, executes
        e1 = cache.get_or_call("anthropic", "claude-haiku-4-5", params, call_fn)
        assert call_count["n"] == 1
        assert e1.cached is False
        assert e1.cost_usd == 0.0001
        assert e1.response["content"][0]["text"] == "hello"

        # Second call: hit, no execution
        e2 = cache.get_or_call("anthropic", "claude-haiku-4-5", params, call_fn)
        assert call_count["n"] == 1, "second call should hit cache"
        assert e2.cached is True
        assert e2.response["content"][0]["text"] == "hello"

        # Different params → different key → miss
        params2 = {**params, "max_tokens": 20}
        e3 = cache.get_or_call("anthropic", "claude-haiku-4-5", params2, call_fn)
        assert call_count["n"] == 2
        assert e3.cached is False

        # Total cost reflects only fresh calls
        assert abs(cache.total_cost() - 0.0002) < 1e-9

        # Cost breakdown
        breakdown = cache.cost_breakdown()
        assert "anthropic/claude-haiku-4-5" in breakdown
        assert abs(breakdown["anthropic/claude-haiku-4-5"] - 0.0002) < 1e-9


def test_cache_persists_across_instances():
    with tempfile.TemporaryDirectory() as tmp:
        params = {"messages": [{"role": "user", "content": "hi"}]}

        cache1 = APICache(tmp)
        cache1.put("anthropic", "claude-haiku-4-5", params, {"text": "hi"}, 0.0005)

        # New instance, same dir → should find cached entry
        cache2 = APICache(tmp)
        hit = cache2.get("anthropic", "claude-haiku-4-5", params)
        assert hit is not None
        assert hit.response == {"text": "hi"}
        assert hit.cached is True


if __name__ == "__main__":
    test_cache_round_trip()
    test_cache_persists_across_instances()
    print("all cache tests passed ✓")
