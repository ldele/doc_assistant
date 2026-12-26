"""Token usage tracking for LLM calls, and what Claude charges for them."""

import re
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

#: US dollars per million tokens (in, out) on the Claude API, from the published price list
#: (platform.claude.com/docs/en/about-claude/pricing), read 2026-12-24. A model that is not here
#: is said to have no known price: the price of another model was wrong by ten times.
_CLAUDE_PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-opus-4-5": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
#: What a request pays when its prompt is over the tokens named: (tokens, in, out).
_CLAUDE_LONG_PROMPT: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50)
}
_SNAPSHOT_DATE = re.compile(r"-\d{8}$")


def claude_cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """What one request to ``model`` costs in US dollars; ``None`` when its price is not known."""
    name = _SNAPSHOT_DATE.sub("", model.strip().lower())
    price = _CLAUDE_PRICES.get(name)
    if price is None:
        return None
    long_prompt = _CLAUDE_LONG_PROMPT.get(name)
    if long_prompt is not None and tokens_in > long_prompt[0]:
        price = long_prompt[1:]
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


class TokenCounter(BaseCallbackHandler):  # type: ignore[misc,unused-ignore]
    """Tracks tokens across all LLM calls in a session."""

    def __init__(self) -> None:
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.calls: int = 0
        #: The Claude model the calls go to now, set by the caller; ``None`` when Provenote has no
        #: price for the provider, and those calls add to the tokens only.
        self.claude_model: str | None = None
        self.cost_usd: float = 0.0
        #: Calls to a Claude model whose price is not known, so not in ``cost_usd``.
        self.unpriced_calls: int = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.calls += 1
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if msg and hasattr(msg, "usage_metadata") and msg.usage_metadata:
                    tokens_in = msg.usage_metadata.get("input_tokens", 0)
                    tokens_out = msg.usage_metadata.get("output_tokens", 0)
                    self.input_tokens += tokens_in
                    self.output_tokens += tokens_out
                    self._price(tokens_in, tokens_out)

    def _price(self, tokens_in: int, tokens_out: int) -> None:
        if self.claude_model is None:
            return
        cost = claude_cost(self.claude_model, tokens_in, tokens_out)
        if cost is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd += cost

    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def reset(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self.cost_usd = 0.0
        self.unpriced_calls = 0
