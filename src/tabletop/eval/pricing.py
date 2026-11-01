"""List prices for cost estimates, USD per million tokens (input, output).

Estimates only: they ignore prompt-cache discounts and are not billed amounts.
"""

from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "oracle": (0.0, 0.0),
    "scripted": (0.0, 0.0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
