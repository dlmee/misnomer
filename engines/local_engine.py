"""
Direct-to-GGUF inference engine for the tokenizer lab (scripts/tokenizer_lab.py).

Bypasses LM Studio entirely. LM Studio's OpenAI-compatible API only accepts a
text `prompt` — there is no /tokenize or /detokenize endpoint, and passing a
raw token-ID list gets silently stringified and re-tokenized as text (verified
against a live LM Studio server: `prompt: [9707]` came back with
`prompt_tokens: 4`, i.e. it tokenized the literal string "[9707]"). Forcing an
exact token sequence into generation therefore requires loading the GGUF
directly via llama-cpp-python, which accepts `prompt` as either a string or a
list of token IDs.

One LocalEngine per script, wrapping a single llama.cpp context. Not built for
fan-out concurrency like engines.lm_studio.LMStudioEngine — `lock` serializes
calls into the (single, stateful) llama.cpp context; callers await it rather
than assuming parallel generations.
"""

import asyncio
from pathlib import Path

from llama_cpp import Llama

# GGUF paths as LM Studio lays them out on disk (WSL view of the Windows
# host's LM Studio model folder). Any of these keys can be passed to
# LocalEngine(model_key=...); a raw path also works.
MODELS = {
    "olmo2-1b": "/mnt/c/Users/dillm/.lmstudio/models/allenai/OLMo-2-0425-1B-Instruct-GGUF/OLMo-2-0425-1B-Instruct-Q8_0.gguf",
    "qwen3-1.7b": "/mnt/c/Users/dillm/.lmstudio/models/lmstudio-community/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q6_K.gguf",
    "qwen3.5-9b": "/mnt/c/Users/dillm/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf",
    "gemma-4-e4b": "/mnt/c/Users/dillm/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf",
    "gemma-4-e2b": "/mnt/c/Users/dillm/.lmstudio/models/lmstudio-community/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf",
}
DEFAULT_MODEL = "olmo2-1b"

# llama.cpp token-attr bit flags (LLAMA_TOKEN_ATTR_*). NORMAL is an ordinary
# piece, as opposed to unused/padding, control, etc. — restricting to it
# keeps strings like "<|pad|>" or "[PAD100278]" out of the segmenter. BYTE
# marks a raw byte-fallback token (SentencePiece's escape hatch for bytes
# with no piece of their own, e.g. Gemma's <0x41>) — these are needed too,
# see _build_vocab.
NORMAL_ATTR = 4
BYTE_ATTR = 32


class LocalEngine:
    def __init__(self, model_key=DEFAULT_MODEL, n_ctx=4096, n_threads=None):
        """n_threads defaults to None, which llama.cpp resolves to "use every
        core" — fine for a single instance, but a caller running several
        LocalEngines side by side (see scripts/server.py's one-per-role
        setup) should pass an explicit share of the machine's cores each, or
        they'll all fight over every core at once instead of running
        cleanly in parallel."""
        model_path = MODELS.get(model_key, model_key)
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"{model_path} (unknown model key or missing GGUF; known keys: {list(MODELS)})"
            )
        self.model_key = model_key
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.n_vocab = self.llm.n_vocab()
        self.lock = asyncio.Lock()
        self._build_vocab()

    def _build_vocab(self):
        m = self.llm._model
        attrs = [m.token_get_attr(i) for i in range(self.n_vocab)]

        # token_get_text() returns the literal placeholder "<0x41>" for a
        # byte-fallback token rather than the byte it represents (verified:
        # llm.detokenize() resolves it to b'A', token_get_text() does not) —
        # decode those ourselves so every other piece of code that reads
        # id_to_piece sees real text. (Two-plus fallback tokens in a row for
        # one multi-byte UTF-8 character won't reassemble correctly this
        # way — each is decoded independently — but that only affects
        # non-ASCII input, which this tool doesn't target.)
        pieces = [None] * self.n_vocab
        for i in range(self.n_vocab):
            if attrs[i] == BYTE_ATTR:
                pieces[i] = chr(int(m.token_get_text(i)[3:5], 16))
            else:
                pieces[i] = m.token_get_text(i)
        self.id_to_piece = pieces

        # Rank candidate pieces by primitiveness — shortest first — rather
        # than by raw vocab id. For a byte-level BPE vocab (OLMo2, Qwen) id
        # order already tracks this closely (id 0..255 *is* the byte
        # alphabet), but a SentencePiece Unigram vocab (Gemma) assigns ids
        # by unigram score, completely decoupled from piece length — capping
        # by raw id there wouldn't restrict to smaller units at all (verified:
        # every cap up to 5000 failed to even segment "Nixon", because none
        # of its individual letters happened to have low ids). Byte-fallback
        # tokens are always length 1 and break ties ahead of same-length
        # ordinary tokens, which guarantees all 256 raw byte values sit
        # within any cap >= 256 regardless of tokenizer family.
        candidates = [i for i in range(self.n_vocab) if attrs[i] in (NORMAL_ATTR, BYTE_ATTR)]
        self._by_primitiveness = sorted(
            ((i, pieces[i]) for i in candidates),
            key=lambda t: (len(t[1]), 0 if attrs[t[0]] == BYTE_ATTR else 1, t[0]),
        )

        # The 256 byte values cover ASCII text fine on their own for a
        # byte-BPE vocab, but a SentencePiece vocab also relies on a
        # structural marker character with no byte-fallback equivalent —
        # Gemma's leading-space '▁' turned out to rank 257th, one past a
        # cap of 256, so any text with more than one word failed to
        # segment at that cap. Rather than hardcode '▁', probe for
        # whatever character(s) the *loaded* tokenizer actually relies on
        # by tokenizing a throwaway multi-word string and noting any
        # non-ASCII single-char piece it produces — then guarantee those
        # are always available, regardless of cap.
        probe_ids = self.llm.tokenize(b"a b", add_bos=False, special=False)
        probe_chars = set("".join(pieces[i] for i in probe_ids)) - set("ab") - {chr(i) for i in range(256)}
        single_char_ids = {p: i for i, p in self._by_primitiveness if len(p) == 1}
        self._always_available = [(single_char_ids[c], c) for c in probe_chars if c in single_char_ids]

    def raw_tokenize(self, text, add_bos=False):
        """Tokenize plain template/glue text (no forcing) — used by callers
        (scripts/server.py's _build_prompt_ids) that need to stay engine-
        agnostic between this and engines.torch_engine.TorchEngine."""
        return self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=False)

    def piece_text(self, token_id):
        """Human-readable text for a single token, e.g. 'Ġresigned' -> ' resigned'."""
        return self.llm.detokenize([token_id]).decode("utf-8", errors="replace")

    def default_tokenize(self, text):
        """The model's real tokenization of `text` — whatever it natively does."""
        ids = self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        return [{"id": i, "piece": self.id_to_piece[i], "text": self.piece_text(i)} for i in ids]

    def detokenize_text(self, token_ids):
        """Real UTF-8 text for a run of token IDs (used to recover the literal
        span text a user selected from default tokens, for re-tokenizing)."""
        return self.llm.detokenize(token_ids).decode("utf-8", errors="replace")

    def restricted_tokenize(self, text, cap):
        """Segment `text` using only the `cap` most primitive vocabulary
        entries (see _build_vocab), via a fewest-tokens DP
        (Viterbi shortest-segmentation) over llama.cpp's piece alphabet.

        The 256 raw byte values always rank first, so cap=256 forces pure
        byte-level tokenization and every cap >= 256 is guaranteed to find
        a segmentation, regardless of tokenizer family.
        """
        cap = max(256, min(cap, len(self._by_primitiveness)))
        byte_str = self._to_byte_repr(text)
        pieces = {p: i for i, p in self._by_primitiveness[:cap]}
        for tid, c in self._always_available:
            pieces.setdefault(c, tid)
        L = len(byte_str)
        # dp[j] = (fewest tokens to reach position j, previous position, token id used)
        dp = [None] * (L + 1)
        dp[0] = (0, -1, None)
        for i in range(L):
            if dp[i] is None:
                continue
            count_i = dp[i][0]
            # try longest pieces first so ties favor fewer, larger tokens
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

    def _to_byte_repr(self, text):
        """Map `text` into whatever piece alphabet this model's id_to_piece
        uses (e.g. leading space -> 'Ġ' for byte-BPE, '▁' for SentencePiece)
        by tokenizing it normally and concatenating the resulting piece
        strings — pieces concatenate losslessly back to this representation
        for either tokenizer family, sidestepping re-deriving the mapping
        by hand."""
        ids = self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        return "".join(self.id_to_piece[i] for i in ids)

    async def generate_stream(self, token_ids, max_tokens=200):
        """Stream a completion starting from an exact, caller-assembled token
        sequence (e.g. normal-tokenized prefix + vocab-restricted span +
        normal-tokenized suffix). Yields {"id": token_id, "text": delta_text}
        per generated token — the *actual* token the model produced, not a
        re-tokenization of the finished text after the fact (which can
        disagree with it at merge boundaries) — so callers can render a
        faithful "view output as tokenized" toggle.

        Uses the low-level `Llama.generate` token iterator rather than
        `create_completion`, since getting per-token ids out of the
        high-level API requires `logits_all=True` (full logit history —
        expensive) whereas the token stream itself is already token-by-token
        for free. Text is decoded by detokenizing the whole run-so-far and
        diffing against the previous decode, which keeps multi-byte UTF-8
        sequences that span two tokens intact.

        llama.cpp generation is blocking, so it runs in a worker thread; a
        thread-safe queue bridges its output back to this async generator.
        Never raises — on failure yields a single id=None error chunk.
        """
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()
        SENTINEL = object()
        eos = self.llm.token_eos()

        def produce():
            try:
                self.llm.reset()
                generated = []
                prev_text = ""
                for tid in self.llm.generate(token_ids, top_k=40, top_p=0.95, temp=0.8):
                    if tid == eos or len(generated) >= max_tokens:
                        break
                    generated.append(tid)
                    full_text = self.llm.detokenize(generated).decode("utf-8", errors="ignore")
                    delta = full_text[len(prev_text):]
                    prev_text = full_text
                    loop.call_soon_threadsafe(queue.put_nowait, {"id": tid, "text": delta})
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, {"id": None, "text": f"[ERROR: {e}]"})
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
