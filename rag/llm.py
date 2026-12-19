"""Step 4: call Claude with a grounded prompt, and price each call."""
from dataclasses import dataclass

import anthropic

from .config import PRICES

IDK = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered context passages the user provides.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge, even if you know the answer.
- After every sentence that states a fact, cite the passage(s) it came from in square brackets, e.g. [1] or [2][3].
- If the passages do not contain the answer, reply with exactly: "{IDK}" and nothing else.
- If the passages answer only part of the question, answer that part with citations and say what is missing.
- Be concise: a few sentences or a short list."""

# Models that accept server-side refusal fallbacks ("default" routes by refusal category)
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    stop_reason: str


def cost_of(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class ClaudeClient:
    def __init__(self, model: str, effort: str = "low", max_tokens: int = 4000, api_key: str | None = None):
        # With no api_key, the SDK reads ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> LLMResult:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}],
        )
        if self.model in _FALLBACK_MODELS:
            response = self.client.beta.messages.create(
                **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        else:
            response = self.client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            text = "The model declined to answer this question."
        else:
            text = "".join(b.text for b in response.content if b.type == "text").strip()

        u = response.usage
        return LLMResult(
            text=text,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cost_usd=cost_of(response.model, u.input_tokens, u.output_tokens),
            model=response.model,
            stop_reason=response.stop_reason,
        )
