"""Provider-neutral token cost estimation."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import settings


@dataclass(frozen=True)
class CostEstimate:
    amount: float
    currency: str
    pricing_configured: bool


def estimate_cost(
    provider: str, model_name: str, input_tokens: int, output_tokens: int
) -> CostEstimate:
    if provider == "local":
        return CostEstimate(
            amount=0.0, currency=settings.cost_currency, pricing_configured=False
        )
    rates = settings.model_pricing.get(f"{provider}:{model_name}", {})
    input_rate = float(rates.get("input_per_token", 0))
    output_rate = float(rates.get("output_per_token", 0))
    cost = max(input_tokens, 0) * input_rate + max(output_tokens, 0) * output_rate
    if settings.cost_buffer_type == "percentage":
        cost += cost * settings.cost_buffer_amount
    else:
        cost += settings.cost_buffer_amount
    return CostEstimate(
        amount=round(max(cost, 0), 8),
        currency=settings.cost_currency,
        pricing_configured=bool(rates),
    )
