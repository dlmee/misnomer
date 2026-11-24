"""
Direct-to-GPU inference engine using plain PyTorch + Hugging Face
transformers — no llama.cpp, no GGUF. Loads a model's original weights
straight onto CUDA and runs generation there.

Why this exists alongside engines.local_engine.LocalEngine: llama-cpp-python's
high-level API is single-sequence only, so with one loaded model the four
per-role replies in scripts/server.py could only ever generate one at a time
(LocalEngine works around that by loading four separate llama.cpp contexts,
one per role, at ~4x the memory). transformers' generate() batches natively
— four different prompts (with four different forced token sequences) can go
through the *same* loaded weights in one call, genuinely parallel on the GPU,
which is what generate_batch_stream does here.

Mirrors LocalEngine's tokenizer-side interface (default_tokenize,
restricted_tokenize, detokenize_text) so the same vocabulary-capping idea
works the same way; see that module's comments for why capping is done by
piece length/primitiveness rather than raw vocab id, and why a live probe is
needed to guarantee structural marker characters (e.g. SentencePiece's '▁')
are always available regardless of cap.
"""

import asyncio

import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, Qwen3_5ForConditionalGeneration

# google/gemma-4-E4B-it, NOT gemma-3n-E4B-it — an easy mix-up, since LM
# Studio's own naming ("google/gemma-4-e4b") doesn't distinguish them, but
# they're different model generations with different chat templates and
# even a different turn-marker convention (this one uses "<|turn>role\n...
# <turn|>", not Gemma 3's "<start_of_turn>role\n...<end_of_turn>").
#
# qwen3.5-9b: the full (non-GGUF) weights, already fully cached locally by
# huggingface_hub under ~/.cache/huggingface/hub — "Qwen/Qwen3.5-9B" resolves
# there with no network call needed. Loads much faster than the GGUF
# equivalent in engines.local_engine.MODELS (no llama.cpp quantized-load
# path); Qwen3_5ForConditionalGeneration is technically a multimodal class
# (it accepts image input), same situation as Gemma4 above — text-only use
# here works fine, it just never populates the image slots.
MODELS = {
    "gemma-4-e4b": ("/home/ocelot/models/gemma-4-E4B-it", Gemma4ForConditionalGeneration),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", Qwen3_5ForConditionalGeneration),
}
DEFAULT_MODEL = "gemma-4-e4b"


class TorchEngine:
    def __init__(self, model_key=DEFAULT_MODEL, device="cuda", dtype=torch.bfloat16):
        model_path, model_cls = MODELS.get(model_key, (model_key, None))
        if model_cls is None:
            raise ValueError(f"unknown model key {model_key!r} (known: {list(MODELS)})")
        self.model_key = model_key
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = model_cls.from_pretrained(model_path, torch_dtype=dtype).to(device)
        self.model.eval()
        self.n_vocab = len(self.tokenizer)
        self.lock = asyncio.Lock()
        self._build_vocab()

        # A chat-tuned model's real turn-ending signal is often NOT just
        # tokenizer.eos_token_id — Gemma, for instance, ends every assistant
        # turn with <end_of_turn> (id 106) and reserves <eos> (id 1) for
        # something rarer; model.generate() knows to treat both as stops
        # because it reads generation_config.eos_token_id (here: [1, 106]),
        # a list. The manual decode loop below doesn't go through generate(),
        # so it has to check the same set itself or it never stops cleanly.
        eos_cfg = getattr(self.model.generation_config, "eos_token_id", None)
        if eos_cfg is None:
            eos_cfg = self.tokenizer.eos_token_id
        self.eos_ids = set(eos_cfg) if isinstance(eos_cfg, (list, tuple, set)) else {eos_cfg}

        # This model supports an optional "thinking" pass (see
        # chat_template_glue's enable_thinking) — reasoning comes back
        # wrapped in <|channel>...<channel|>. Looked up rather than assumed
        # present, so a model without this concept just never tags anything
        # as reasoning (both come back None, and no token will ever match).
        vocab = self.tokenizer.get_vocab()
        self._channel_open_id = vocab.get("<|channel>")
        self._channel_close_id = vocab.get("<channel|>")

    def _build_vocab(self):
        vocab = self.tokenizer.get_vocab()  # {piece: id}, every entry including special/unused
        excluded = set(self.tokenizer.all_special_ids)

        pieces = [None] * self.n_vocab
        is_byte = [False] * self.n_vocab
        for piece, i in vocab.items():
            if i in excluded or (piece.startswith("<unused") and piece.endswith(">")):
                continue
            if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                # byte-fallback placeholder ("<0x41>") rather than the byte
                # it represents — decode() resolves it correctly, get_vocab()
                # does not (verified against this tokenizer directly).
                pieces[i] = self.tokenizer.decode([i])
                is_byte[i] = True
            else:
                pieces[i] = piece
        self.id_to_piece = pieces

        candidates = [i for i, p in enumerate(pieces) if p is not None]
        self._by_primitiveness = sorted(
            ((i, pieces[i]) for i in candidates),
            key=lambda t: (len(t[1]), 0 if is_byte[t[0]] else 1, t[0]),
        )

        # Guarantee whatever structural marker character(s) this tokenizer
        # relies on (e.g. '▁' for leading space) are always available
        # regardless of cap — probed live rather than hardcoded, since a
        # different tokenizer family might use something else. See
        # local_engine.LocalEngine._build_vocab for the fuller story: without
        # this, cap=256 segments a single word fine but fails on anything
        # with more than one.
        probe_ids = self.tokenizer("a b", add_special_tokens=False)["input_ids"]
        probe_str = "".join(pieces[i] for i in probe_ids if pieces[i] is not None)
        probe_chars = set(probe_str) - set("ab") - {chr(i) for i in range(256)}
        single_char_ids = {p: i for i, p in self._by_primitiveness if len(p) == 1}
        self._always_available = [(single_char_ids[c], c) for c in probe_chars if c in single_char_ids]

    def raw_tokenize(self, text, add_bos=False):
        """Tokenize plain template/glue text (no forcing) — used by callers
        (scripts/server.py's _build_prompt_ids) that need to stay engine-
        agnostic between this and engines.local_engine.LocalEngine."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if add_bos and self.tokenizer.bos_token_id is not None:
            ids = [self.tokenizer.bos_token_id] + ids
        return ids

    def chat_template_glue(self, roles, enable_thinking=False):
        """The literal text this model's real chat template inserts before,
        between, and after each message — len(roles)+1 segments — so a
        caller can splice each message's own (possibly forced) token ids in
        between them, rather than hand-rolling a plain-text prompt and
        missing the model's actual turn markers (verified: this model's are
        "<|turn>role\\n ... <turn|>", not Gemma 3's "<start_of_turn>").
        `enable_thinking` turns on this model's optional reasoning pass (off
        by default) — the template injects a <|think|> marker for it;
        generate_batch_stream tags anything the model then generates inside
        <|channel>...<channel|> as reasoning rather than the real reply.

        Works generically for whatever template the tokenizer defines: renders
        it once with a unique sentinel substituted for each message's content
        (`apply_chat_template` only ever sees text, never our token ids), then
        cuts the rendered text apart at those sentinels. `roles` only needs
        the role sequence — real content is spliced in by the caller after.
        """
        sentinels = [f"\x00MSG{i}\x00" for i in range(len(roles))]
        messages = [{"role": r, "content": s} for r, s in zip(roles, sentinels)]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=enable_thinking)
        segments = []
        pos = 0
        for s in sentinels:
            idx = rendered.index(s, pos)
            segments.append(rendered[pos:idx])
            pos = idx + len(s)
        segments.append(rendered[pos:])
        return segments

    def piece_text(self, token_id):
        """Human-readable text for a single token, e.g. '▁resigned' -> ' resigned'."""
        return self.tokenizer.decode([token_id])

    def default_tokenize(self, text):
        """The model's real tokenization of `text` — whatever it natively does."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [{"id": i, "piece": self.id_to_piece[i], "text": self.piece_text(i)} for i in ids]

    def detokenize_text(self, token_ids):
        """Real UTF-8 text for a run of token IDs (used to recover the literal
        span text a user selected from default tokens, for re-tokenizing)."""
        return self.tokenizer.decode(token_ids)

    def _to_byte_repr(self, text):
        """Map `text` into the piece alphabet id_to_piece uses (e.g. leading
        space -> '▁') by tokenizing normally and concatenating the resulting
        piece strings — pieces concatenate losslessly back to this
        representation, sidestepping re-deriving the mapping by hand."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return "".join(self.id_to_piece[i] for i in ids)

    def restricted_tokenize(self, text, cap):
        """Segment `text` using only the `cap` most primitive vocabulary
        entries, via a fewest-tokens DP (Viterbi shortest-segmentation) over
        the tokenizer's piece alphabet. The 256 raw byte values (plus
        whatever structural marker this tokenizer needs) always rank first,
        so cap=256 forces pure byte-level tokenization and every cap >= 256
        is guaranteed to find a segmentation.
        """
        cap = max(256, min(cap, len(self._by_primitiveness)))
        byte_str = self._to_byte_repr(text)
        pieces = {p: i for i, p in self._by_primitiveness[:cap]}
        for tid, c in self._always_available:
            pieces.setdefault(c, tid)

        L = len(byte_str)
        dp = [None] * (L + 1)
        dp[0] = (0, -1, None)
        for i in range(L):
            if dp[i] is None:
                continue
            count_i = dp[i][0]
            for j in range(L, i, -1):
                tid = pieces.get(byte_str[i:j])
                if tid is None:
                    continue
                cand = count_i + 1
                if dp[j] is None or cand < dp[j][0]:
                    dp[j] = (cand, i, tid)
        if dp[L] is None:
            raise RuntimeError(f"restricted_tokenize: no segmentation found for cap={cap}")
        out = []
        pos = L
        while pos > 0:
            _, prev, tid = dp[pos]
            out.append({"id": tid, "piece": byte_str[prev:pos], "text": self.piece_text(tid)})
            pos = prev
        out.reverse()
        return out

    def _sample(self, logits, temperature=0.8, top_k=40):
        """Per-row top-k temperature sampling. logits: (batch, vocab)."""
        logits = logits / temperature
        top_vals, top_idx = torch.topk(logits, top_k, dim=-1)
        probs = torch.softmax(top_vals, dim=-1)
        choice = torch.multinomial(probs, 1)
        return top_idx.gather(-1, choice).squeeze(-1)

    async def generate_stream(self, token_ids, max_tokens=200):
        """Single-sequence streaming generation — see generate_batch_stream
        for the real point of this engine (running several sequences
        through one model call); this exists so callers written against
        LocalEngine's interface (scripts/tokenizer_lab.py) work unchanged.
        """
        async for _, chunk in self.generate_batch_stream([token_ids], max_tokens=max_tokens):
            yield chunk

    async def generate_batch_stream(self, list_of_token_ids, max_tokens=200):
        """Stream generation for several independent sequences at once,
        genuinely batched through one shared forward pass per step — this is
        the capability llama-cpp-python's high-level API doesn't expose
        (see module docstring). Yields (index, {"id", "text", "kind"}) as
        each sequence produces a token, `index` matching the position of
        that sequence in `list_of_token_ids`; a finished sequence (hit EOS or
        max_tokens) simply stops yielding while the others continue. `kind`
        is "reasoning" for tokens generated inside a <|channel>...<channel|>
        thinking block (see chat_template_glue's enable_thinking), "content"
        otherwise — the channel markers themselves are consumed as state
        transitions, never yielded.

        Runs the blocking GPU loop in a worker thread; a thread-safe queue
        bridges its output back to this async generator. Never raises on a
        per-sequence basis — an error aborts the whole batch with a single
        id=None chunk on index -1.
        """
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()
        SENTINEL = object()
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else next(iter(self.eos_ids))

        def produce():
            try:
                batch = len(list_of_token_ids)
                maxlen = max(len(ids) for ids in list_of_token_ids)
                input_ids = torch.full((batch, maxlen), pad_id, dtype=torch.long, device=self.device)
                attention_mask = torch.zeros((batch, maxlen), dtype=torch.long, device=self.device)
                for i, ids in enumerate(list_of_token_ids):
                    # left-pad: real tokens flush to the end, so position 0
                    # of every row's *content* lines up at the same offset
                    input_ids[i, maxlen - len(ids):] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    attention_mask[i, maxlen - len(ids):] = 1

                finished = [False] * batch
                in_thinking = [False] * batch
                cur_ids, cur_mask, past = input_ids, attention_mask, None

                with torch.no_grad():
                    for _ in range(max_tokens):
                        out = self.model(input_ids=cur_ids, attention_mask=cur_mask,
                                          past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        next_ids = self._sample(out.logits[:, -1, :])

                        for i in range(batch):
                            if finished[i]:
                                continue
                            tid = next_ids[i].item()
                            if tid in self.eos_ids:
                                finished[i] = True
                            elif tid == self._channel_open_id:
                                in_thinking[i] = True
                            elif tid == self._channel_close_id:
                                in_thinking[i] = False
                            else:
                                text = self.tokenizer.decode([tid])
                                kind = "reasoning" if in_thinking[i] else "content"
                                loop.call_soon_threadsafe(queue.put_nowait, (i, {"id": tid, "text": text, "kind": kind}))
                        if all(finished):
                            break

                        next_ids = torch.where(torch.tensor(finished, device=self.device), pad_id, next_ids)
                        cur_ids = next_ids.unsqueeze(1)
                        cur_mask = torch.cat([cur_mask, torch.ones((batch, 1), dtype=torch.long, device=self.device)], dim=1)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, (-1, {"id": None, "text": f"[ERROR: {e}]"}))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, SENTINEL)

        async with self.lock:
            future = loop.run_in_executor(None, produce)
            while True:
                item = await queue.get()
                if item is SENTINEL:
                    break
                yield item
            await future
