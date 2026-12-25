"""What a turn on Claude cost: priced by the model that ran, a call at a time."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from doc_assistant.providers.tracking import TokenCounter, claude_cost


def _reply(tokens_in: int, tokens_out: int) -> SimpleNamespace:
    usage = {"input_tokens": tokens_in, "output_tokens": tokens_out}
    return SimpleNamespace(
        generations=[[SimpleNamespace(message=SimpleNamespace(usage_metadata=usage))]]
    )


@pytest.mark.parametrize(
    ("model", "tokens_in", "tokens_out", "dollars"),
    [
        ("claude-haiku-5-5", 10_000, 1_000, 0.0015),
        ("claude-haiku-4-5-20251001", 10_000, 1_000, 0.015),  # a dated name is the same model
        ("claude-opus-5-6", 10_000, 1_000, 0.06),
        ("claude-haiku-5-5", 100_000, 0, 0.01),
        ("claude-haiku-5-5", 100_001, 1_000, 0.0525005),  # a long prompt pays the higher price
    ],
)
def test_a_request_costs_what_its_model_costs(
    model: str, tokens_in: int, tokens_out: int, dollars: float
) -> None:
    assert claude_cost(model, tokens_in, tokens_out) == pytest.approx(dollars)


def test_a_model_with_no_known_price_is_not_given_anothers() -> None:
    assert claude_cost("claude-haiku-9", 1_000, 1_000) is None


def test_the_counter_prices_each_call_on_the_model_in_use() -> None:
    counter = TokenCounter()
    counter.on_llm_end(_reply(500, 50))  # another provider: counted, never priced
    counter.claude_model = "claude-haiku-5-5"
    counter.on_llm_end(_reply(60_000, 0))
    counter.on_llm_end(_reply(60_000, 0))  # two short prompts are not one long one
    assert counter.cost_usd == pytest.approx(0.012)
    counter.claude_model = "claude-haiku-9"
    counter.on_llm_end(_reply(100, 10))
    assert counter.cost_usd == pytest.approx(0.012)
    assert (counter.unpriced_calls, counter.total()) == (1, 120_660)
