"""What one model request costs, with cached input billed at its own rate."""
from __future__ import annotations

# USD per 1M tokens: {"input", "output", optional "cached_input", "cache_write"}.
# Prices change, so fill this in from your provider's pricing page. When a
# provider reports the cost of a request itself, that figure is used instead.
PRICING: dict[str, dict[str, float]] = {}


def estimate_cost(model: str, input_tokens: int, output_tokens: int,
                  cached: int = 0, cache_write: int = 0) -> float | None:
    """input_tokens is the total, cached tokens included. None if no price."""
    r = PRICING.get(model)
    if r is None:
        return None
    fresh = max(0, input_tokens - cached - cache_write)
    return (fresh * r["input"]
            + cached * r.get("cached_input", r["input"])
            + cache_write * r.get("cache_write", r["input"])
            + output_tokens * r["output"]) / 1_000_000
