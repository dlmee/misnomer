"""
Thin client for hitting a model served by LM Studio (OpenAI-compatible
/v1/chat/completions), same WSL -> Windows host-gateway trick used across
prism/gauge scripts.

One `LMStudioEngine` per script. Concurrency is async-native (a semaphore
gates in-flight requests) since these calls are I/O-bound; `ask_sync` is a
blocking wrapper around the same call for scripts that fan work out with a
ThreadPoolExecutor instead of asyncio.

`chat` is the core primitive — it sends a full message history (multi-turn,
caller-built) and is what `ask` (single-turn, prompt + optional system prompt)
builds on top of. Use `chat` directly for anything conversational.

Usage:
    engine = LMStudioEngine(system_prompt="...", max_tokens=800, concurrency=8)
    for coro in tqdm_asyncio.as_completed(engine.tasks(prompts), total=len(prompts)):
        prompt, answer = await coro
"""

import asyncio

import openai

DEFAULT_HOST  = "http://172.17.96.1:1234"
DEFAULT_MODEL = "google/gemma-4-e4b"


class LMStudioEngine:
    def __init__(self, host=DEFAULT_HOST, model=DEFAULT_MODEL, system_prompt=None,
                 max_tokens=800, concurrency=8):
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.client = openai.AsyncOpenAI(base_url=f"{host.rstrip('/')}/v1", api_key="lm-studio")
        self.sem = asyncio.Semaphore(concurrency)

    @staticmethod
    def _messages(prompt, system_prompt):
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        return messages

    async def _complete(self, messages, max_tokens, raw):
        resp = await self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=messages,
        )
        text = (resp.choices[0].message.content or "").strip()
        if raw:
            return text
        return text.replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()

    async def chat(self, messages, max_tokens=None, raw=False):
        """Send a full message history (list of {role, content} dicts), gated by
        the concurrency semaphore. Never raises.

        By default the reply has tabs/newlines squashed to spaces (so it's safe
        to drop straight into a TSV cell) — pass `raw=True` to keep it verbatim,
        e.g. for a multi-line structured response you're about to parse."""
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        async with self.sem:
            try:
                text = await self._complete(messages, max_tokens, raw)
                if not text:
                    # Reasoning-token spend before the answer is unpredictable (0 to 300+
                    # tokens observed) — one retry at double budget covers the long tail.
                    text = await self._complete(messages, max_tokens * 2, raw)
                return text if text else "[TRUNCATED: raise max_tokens]"
            except Exception as e:
                return f"[ERROR: {e}]"

    async def ask(self, prompt, system_prompt=None, raw=False):
        """Send one single-turn prompt. Never raises.

        `system_prompt` overrides the instance default for this call only, so one
        engine (one shared concurrency budget) can serve several roles against the
        same question — e.g. a correct-answer prompt and a wrong-answer prompt.
        """
        system_prompt = system_prompt if system_prompt is not None else self.system_prompt
        return await self.chat(self._messages(prompt, system_prompt), raw=raw)

    def ask_sync(self, prompt, system_prompt=None, raw=False):
        """Blocking wrapper around `ask`, for ThreadPoolExecutor-based scripts."""
        return asyncio.run(self.ask(prompt, system_prompt, raw))

    async def stream_chat(self, messages, max_tokens=None):
        """Stream a full message history chunk by chunk, gated by the concurrency
        semaphore for the whole call. Yields ("reasoning", text) for a reasoning
        model's thinking-trace deltas (LM Studio's `reasoning_content` field,
        absent on non-reasoning models) and ("content", text) for the actual
        answer, in arrival order. On failure yields a single ("error", text)
        instead of raising — there's no retry here (unlike `chat`), since a
        partial stream can't be cleanly redone once the client has rendered it."""
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        async with self.sem:
            try:
                stream = await self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=messages,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta
                    reasoning = getattr(delta, "reasoning_content", None)
                    if reasoning:
                        yield "reasoning", reasoning
                    if delta.content:
                        yield "content", delta.content
            except Exception as e:
                yield "error", str(e)

    def tasks(self, prompts):
        """One (prompt, answer) coroutine per prompt, ready for asyncio.as_completed."""
        async def tracked(p):
            return p, await self.ask(p)
        return [tracked(p) for p in prompts]
