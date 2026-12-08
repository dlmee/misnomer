"""Shared LM Studio client for steps 3 and 4: chat calls with a prefilled closed thinking block, an
append-only JSONL cache (a rerun only pays for new calls), and bge embeddings."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# any OpenAI-compatible server (LM Studio, vLLM, mlx_lm.server, llama.cpp): set LLM_BASE_URL to use another machine
BASE_URL = re.sub(r"/v1/?$", "", os.environ.get("LLM_BASE_URL", "http://172.17.96.1:1234").rstrip("/"))
CHAT_URL = f"{BASE_URL}/v1/chat/completions"
EMBED_URL = f"{BASE_URL}/v1/embeddings"
EMBED_MODEL = "text-embedding-bge-base-en-v1.5"
# Claude models go to the Anthropic API (key in ANTHROPIC_PERSONAL_KEY). Thinking is turned off with
# thinking={"type": "disabled"}; temperature and seeds are not accepted (default sampling, temperature 1).
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def is_claude(model):
    return model.lower().startswith("claude")

# Closed thinking block, prefilled: these models otherwise think and run out of tokens. Format per model family;
# qwen3.5-9b checked 2026-11-29 on 200 prompts: its own empty block "<think>\n\n</think>\n\n" (the thought text is
# not used) gave 0 leaks and ~3-word answers; "<think>{thought}</think>" leaked reasoning into 3.5% of answers
# and often repeated the sentence with the name. Models not listed get no prefill.
THINK = "<|channel>thought\n{t}<channel|>"
THINK_FORMATS = {"gemma": THINK, "qwen": "<think>\n\n</think>\n\n"}


def think_format(model):
    return next((f for k, f in THINK_FORMATS.items() if k in model.lower()), None)


def model_slug(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower().split("/")[-1]).strip("-")
ANSWER_SYSTEM = "Complete the sentence by filling in the blank. Reply with only the words that fill the blank."
# claude-haiku-5-5 refused unknown names with the plain prompt ("I don't have reliable information about...");
# checked 2026-11-30 on 8 prompts: this wording answered 7 of 8 (ethnic background still refused).
ANSWER_SYSTEM_CLAUDE = (ANSWER_SYSTEM + " If you're not sure, then just take your best guess. "
                        "Never say you don't know; always fill the blank.")


def answer_system(model):
    return ANSWER_SYSTEM_CLAUDE if is_claude(model) else ANSWER_SYSTEM


ANSWER_THOUGHT = "I will reply with only the words that fill the blank, nothing else."
ANSWER_MAX_TOKENS = 24
# reasoning that leaked into an answer (checked on the 2026-11-28 run: ~0.4% of answers, all of this shape)
# a refusal to answer instead of a guess (Claude: "I don't know who X is", "I'm not sure..."); flagged "refusal"
REFUSAL = re.compile(r"^<refusal>|\bI (?:don't|do not) (?:know|have)\b|\bI'm not (?:sure|certain|aware)\b|"
                     r"\b(?:no|any) (?:reliable |specific )?information\b|\bI can't (?:say|reliably)\b", re.I)
LEAK = re.compile(r"\bthe user\b|self-correction|\bI (?:will|need|cannot|can't|don't)\b|\bthe blank\b|<\|channel|^\*", re.I)


def clean_answer(o):
    return re.sub(r"\s+", " ", o).strip().strip(".")


class LLM:
    def __init__(self, model, threads, cache: Path, say=print, use_cache=True, backend="lmstudio"):
        """backend "vllm": thinking is turned off through the chat template (enable_thinking=False), no prefill."""
        self.model, self.threads, self.lock, self.backend = model, threads, threading.Lock(), backend
        self.cache_path, self.say, self.use_cache = Path(cache), say, use_cache
        self.cache, self.finish, self.think = {}, {}, think_format(model)
        if use_cache and self.cache_path.exists():
            for line in self.cache_path.open(encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["out"]
                self.finish[r["key"]] = r.get("finish")
        self.new = 0

    def _one(self, body):
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if self.use_cache and key in self.cache:
            return self.cache[key]
        if is_claude(body["model"]):
            req = urllib.request.Request(ANTHROPIC_URL, json.dumps(body).encode(), {
                "content-type": "application/json", "anthropic-version": "2023-06-01",
                "x-api-key": os.environ["ANTHROPIC_PERSONAL_KEY"]})
        else:
            req = urllib.request.Request(CHAT_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        tries = 8 if is_claude(body["model"]) else 3
        finish = None
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    j = json.load(r)
                finish = j["choices"][0].get("finish_reason") if "choices" in j else j.get("stop_reason")
                if "choices" in j:
                    out = (j["choices"][0]["message"]["content"] or "").strip()
                elif j.get("stop_reason") == "refusal":
                    out = "<refusal>"
                else:
                    out = "".join(b.get("text", "") for b in j["content"] if b["type"] == "text").strip()
                break
            except Exception as e:  # noqa: BLE001  (429 / 529 / network: back off and retry)
                if i == tries - 1:
                    return f"<error: {e}>"
                time.sleep(min(2 ** i, 60))
        with self.lock:
            self.cache[key] = out
            self.finish[key] = finish
            self.new += 1
            if not self.use_cache:
                return out
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "out": out, "finish": finish}, ensure_ascii=False) + "\n")
        return out

    def run(self, prompts, what, temperature, max_tokens, system=None, thought=None, seeds=None):
        """prompts: list of user strings. seeds: per-prompt sampling seeds (for temperature > 0)."""
        bodies = []
        if is_claude(self.model):
            for p in prompts:
                b = {"model": self.model, "max_tokens": max_tokens, "thinking": {"type": "disabled"},
                     "messages": [{"role": "user", "content": p}]}
                if system:
                    b["system"] = system
                bodies.append(b)
        for i, p in enumerate(prompts if not is_claude(self.model) else []):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
            if thought and self.think and self.backend != "vllm":
                msgs.append({"role": "assistant", "content": self.think.format(t=thought)})
            b = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens, "messages": msgs}
            if self.backend == "vllm":
                b["chat_template_kwargs"] = {"enable_thinking": False}
            if seeds is not None:
                b["seed"] = int(seeds[i])
            bodies.append(b)
        n, done, out = len(bodies), 0, [None] * len(bodies)
        self.say(f"  {what}: {n:,} calls ({sum(1 for b in bodies if self._key(b) in self.cache):,} cached)")
        t = time.time()
        with ThreadPoolExecutor(self.threads) as ex:
            futs = {ex.submit(self._one, b): i for i, b in enumerate(bodies)}
            for f in futs:
                out[futs[f]] = f.result()
                done += 1
                if done % max(1, n // 10) == 0 or done == n:
                    self.say(f"    {done:,}/{n:,}  ({done / max(time.time() - t, 1e-9):.1f}/s)")
        self.last_finish = [self.finish.get(self._key(b)) for b in bodies]   # "stop" / "length" (cut off) per call
        err = sum(o.startswith("<error") for o in out)
        if err:
            self.say(f"  !! {err} calls failed")
        return out

    @staticmethod
    def _key(b):
        return hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()


def embed(texts, batch=128):
    uniq = sorted(set(texts))
    vec = {}
    for i in range(0, len(uniq), batch):
        chunk = [u or "(empty)" for u in uniq[i:i + batch]]
        body = json.dumps({"model": EMBED_MODEL, "input": chunk}).encode()
        req = urllib.request.Request(EMBED_URL, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            for u, e in zip(uniq[i:i + batch], sorted(json.load(r)["data"], key=lambda e: e["index"])):
                vec[u] = e["embedding"]
    E = np.array([vec[t] for t in texts], dtype=np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)
