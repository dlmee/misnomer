"""
Thin async client for DeepInfra's OpenAI-compatible chat completions endpoint
(https://api.deepinfra.com/v1/openai). Reads DEEPINFRA_PERSONAL from the
environment — never passed or logged anywhere else.

Mirrors engines.anthropic_engine.AnthropicEngine's interface (one `ask`
coroutine, semaphore-gated concurrency, returning {"content", "reasoning"})
so scripts/nli_server.py can treat both API engines identically.
"""

import asyncio
import os

import openai

BASE_URL = "https://api.deepinfra.com/v1/openai"

# DeepInfra's own allowed values (OpenAI-style `reasoning_effort` param) —
# not sent at all unless the caller explicitly picks one, so a non-reasoning
# model's request is unchanged from before this existed.
REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class DeepInfraEngine:
    def __init__(self, concurrency=20):
        api_key = os.environ.get("DEEPINFRA_PERSONAL")
        if not api_key:
            raise RuntimeError("DEEPINFRA_PERSONAL is not set in the environment")
        self.client = openai.AsyncOpenAI(base_url=BASE_URL, api_key=api_key)
        self.sem = asyncio.Semaphore(concurrency)

    async def ask(self, model, prompt, max_tokens=200, temperature=1.0, reasoning_effort=None):
        """reasoning_effort: one of REASONING_EFFORTS, or None/"" to omit the
        param entirely (the pre-reasoning-support default). Returns
        {"content": str, "reasoning": str | None, "stop_reason": str} —
        `reasoning` is whatever the model put in the response's
        reasoning_content field, if any, kept separate so callers parsing
        the final answer (see scripts/nli_server.py's /aggregate) never scan
        a thinking trace for stray numbers. `stop_reason` is the API's own
        finish_reason (e.g. "stop", "length") — lets a caller tell "the
        model deliberately said nothing" apart from "got cut off"."""
        async with self.sem:
            kwargs = dict(model=model, max_tokens=max_tokens, temperature=temperature,
                          messages=[{"role": "user", "content": prompt}])
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            resp = await self.client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            return {
                "content": (choice.message.content or "").strip(),
                "reasoning": getattr(choice.message, "reasoning_content", None),
                "stop_reason": choice.finish_reason,
            }
