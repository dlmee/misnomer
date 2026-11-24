"""
Client for a model served by vLLM's OpenAI-compatible server (see
scripts/serve_vllm.sh). This is the engine for bulk inference: vLLM batches
every in-flight request on the GPU, so the more requests you have in flight
at once, the higher the throughput. That's the opposite of
engines.local_engine.LocalEngine, which runs one request at a time.

The wire protocol is the same OpenAI chat-completions API LM Studio speaks,
so this reuses LMStudioEngine wholesale (chat / ask / ask_sync / stream_chat /
tasks, the semaphore, the never-raises contract) and only changes the
defaults: a localhost host (vLLM runs inside WSL, no Windows host-gateway hop),
the served model name, and a much higher concurrency.

Usage:
    engine = VLLMEngine(system_prompt="...", max_tokens=800)
    for coro in tqdm_asyncio.as_completed(engine.tasks(prompts), total=len(prompts)):
        prompt, answer = await coro
"""

from engines.lm_studio import LMStudioEngine

DEFAULT_HOST  = "http://localhost:8010"
DEFAULT_MODEL = "olmo-3-7b-instruct"  # scripts/serve_vllm.sh's --served-model-name


class VLLMEngine(LMStudioEngine):
    def __init__(self, host=DEFAULT_HOST, model=DEFAULT_MODEL, system_prompt=None,
                 max_tokens=800, concurrency=256):
        """`concurrency` is how many requests to keep in flight. vLLM queues
        anything past what its KV cache can hold, so setting this too high
        costs nothing on the server side; it just bounds client-side open
        connections. Measured on the 4090 with OLMo-3-7B and short prompts
        (~200 tokens each), throughput climbs from 64 -> 128 -> 256 in flight
        and plateaus there (~90 req/s, KV cache ~90% full). Longer prompts
        fill the cache sooner, so the plateau will come earlier."""
        super().__init__(host=host, model=model, system_prompt=system_prompt,
                         max_tokens=max_tokens, concurrency=concurrency)
