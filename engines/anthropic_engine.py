"""
Thin async client for the Anthropic Messages API. Reads ANTHROPIC_PERSONAL_KEY
from the environment — never passed or logged anywhere else.

One AnthropicEngine per script; concurrency is gated by a semaphore since
these calls are I/O-bound, same pattern as engines.lm_studio.LMStudioEngine.
"""

import asyncio
import os

import anthropic

# Anthropic's own allowed values for the per-turn `output_config.effort`
# param — the current, recommended way to control thinking depth on the
# Claude 5-family models (replaces manually setting a thinking budget_tokens
# on those models; see https://docs.claude.com/en/docs/build-with-claude/effort).
# Not every model supports it (notably not Haiku) — rather than hardcode a
# model list that will go stale, an unsupported model just gets the API's
# own clear error back ("output_config.effort requires a model that
# supports per-turn effort; this model does not").
EFFORT_LEVELS = ["low", "medium", "high", "xhigh", "max"]

# Still beta as of this writing — required whenever output_config is set.
_EFFORT_BETA_HEADER = "mid-conversation-output-config-2026-07-01"


class AnthropicEngine:
    def __init__(self, concurrency=20):
        api_key = os.environ.get("ANTHROPIC_PERSONAL_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_PERSONAL_KEY is not set in the environment")
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.sem = asyncio.Semaphore(concurrency)

    async def ask(self, model, prompt, max_tokens=200, temperature=1.0, effort=None):
        """Single-turn prompt, no conversation history. Raises on failure —
        callers firing many concurrent trials (see scripts/nli_server.py's
        /aggregate) catch per-call errors themselves.

        effort: one of EFFORT_LEVELS, or None/"" to omit output_config
        entirely (the pre-effort-support default — model picks its own
        depth). Returns {"content": str, "reasoning": str | None,
        "stop_reason": str, "block_types": [str]} — same shape as
        engines.deepinfra_engine.DeepInfraEngine.ask (modulo the stop/finish
        key name), so a caller can treat both engines identically.
        `reasoning` surfaces the model's own thinking-block text whenever it
        thinks — which now happens adaptively based on `effort` even though
        we never set a manual thinking budget ourselves. `stop_reason` (e.g.
        "end_turn", "max_tokens") and `block_types` (the raw resp.content
        block types — catches anything neither "text" nor "thinking", which
        would otherwise silently vanish into an empty `content`) are there
        so a caller can tell "the model deliberately said nothing" apart
        from "got cut off" or "responded with a block type we don't
        handle"."""
        async with self.sem:
            kwargs = dict(model=model, max_tokens=max_tokens,
                          messages=[{"role": "user", "content": prompt}])
            # Newer models reject `temperature` outright ("deprecated for this
            # model"), so None omits it.
            if temperature is not None:
                kwargs["temperature"] = temperature
            if effort:
                kwargs["output_config"] = {"effort": effort}
                kwargs["extra_headers"] = {"anthropic-beta": _EFFORT_BETA_HEADER}
            resp = await self.client.messages.create(**kwargs)
            content = "".join(b.text for b in resp.content if b.type == "text")
            reasoning = "".join(getattr(b, "thinking", "") for b in resp.content if b.type == "thinking") or None
            return {
                "content": content, "reasoning": reasoning,
                "stop_reason": resp.stop_reason,
                "block_types": [b.type for b in resp.content],
            }
