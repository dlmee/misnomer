#!/usr/bin/env python3
"""
Extract event propositions from a plain-text document with a local model served
by LM Studio.

The document is split into sentences, grouped into overlapping windows (5
sentences, sliding by 3 so consecutive windows share 2), and each window is sent
to the model concurrently. Overlap means an event near a window boundary gets
seen with context on both sides; the cost is duplicate propositions, which are
merged afterwards by token-set similarity (robust to the reordering the model
does: "In 1958, North Vietnam invaded Laos" vs "North Vietnam invaded Laos in
1958" are the same token set).

Output is one .txt file, one deduped proposition per line.

    IMPORTANT -- qwen3.5-9b is a reasoning model and this build ignores every
    documented switch for turning that off (/no_think, enable_thinking=false,
    reasoning_effort=none all still burn the whole budget on a thinking trace
    and return empty content). The lever that works is prefilling the assistant
    turn with an already-closed think block, so generation resumes after it:
    reasoning drops from ~600 tokens and 5.4s to 0 tokens and 0.3s. That is what
    THINK_PREFILL below does -- do not remove it without re-measuring.

Edit the ALL-CAPS block below to change what counts as a proposition.

Usage:
    python data/EventWiki/extract_propositions.py data/EventWiki/test_vietnam.txt
    python data/EventWiki/extract_propositions.py <file> --window 5 --overlap 2
    python data/EventWiki/extract_propositions.py <file> --show-chunks   # no model calls
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import math
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

from tqdm.asyncio import tqdm_asyncio

from engines.lm_studio import LMStudioEngine

HOST = "http://10.0.0.155:1234"
MODEL = "qwen3.5-9b"


# ====================== EDIT THESE ====================================== #

# What a proposition *is*. This is the definition the model works from.
PROPOSITION_DEFINITION = """\
A proposition is a single, self-contained, declarative statement that asserts \
that one event happened.

It must satisfy all of these:
  - ONE EVENT. Exactly one thing happening per proposition. If the source \
sentence reports three events, that is three propositions.
  - STANDALONE. Understandable with no access to the source text. Replace every \
pronoun and back-reference with the explicit name ("they" -> "North Vietnam", \
"the conflict" -> "the Vietnam War"). A reader who sees only this one line must \
know who did what.
  - GROUNDED. Asserts only what the source states. Add no dates, causes, \
motives, outcomes or participants that are not in the text.
  - SPECIFIC. Name the participants, and include the time and place when the \
source gives them.
  - A CHANGE, NOT A STATE. An event is something that happened or changed. \
Ongoing conditions, descriptions, definitions and categorisations are not \
events."""

# What makes a proposition strong enough to keep. The model is told to be
# conservative: a missed weak proposition costs nothing, a kept bad one does.
STRENGTH_RULES = """\
Return ONLY strong, clear propositions. Be conservative -- it is better to \
return two solid propositions than eight shaky ones.

KEEP a proposition only if the source asserts the event plainly and factually.

DROP it if any of the following apply:
  - HEDGED OR UNCERTAIN: the source says the event may, might, could, or is \
believed/reported/alleged to have happened.
  - NEGATED: the source says the event did not happen.
  - HYPOTHETICAL OR PLANNED: the event is a plan, intention, threat, prediction, \
proposal or condition rather than something that occurred.
  - OPINION OR EVALUATION: the source is judging, interpreting or characterising \
rather than reporting ("the war was a tragedy", "the plan was criminally \
incompetent").
  - VAGUE: the participants or the action cannot be pinned down ("tensions rose", \
"things deteriorated", "fighting continued").
  - GENERIC OR BACKGROUND: a recurring, habitual or scene-setting statement \
rather than one specific occurrence.
  - A BARE STATE: see "A CHANGE, NOT A STATE" above.
  - UNIDENTIFIABLE ACTOR: the text refers to the actor only as "they", "the \
delegation", "the committee", "officials" or similar, and the text does not say \
who they were. Do not emit the proposition with the bare reference left in, and \
do not guess. Drop it."""

# Scope: which events belong to the article's subject at all. Wikipedia articles
# carry a lot of material that is plainly stated and perfectly factual but is
# about how the event was later treated rather than about the event -- the Pan Am
# 103 article yields a proposition about a JoJo's Bizarre Adventure arc. Section
# filtering catches the obvious blocks; this catches the same material where it
# appears inline in otherwise narrative sections.
SCOPE_RULES = """\
Every proposition must be PART OF the subject event itself -- one of the things \
that happened as that event unfolded. Apply this test to each candidate: if \
someone asked "what was this event?", would this proposition be part of the \
answer? If it would instead be part of the answer to "what happened afterwards?" \
or "how is it remembered?", drop it.

KEEP what the event consisted of: the actions and occurrences inside its own \
span -- who did what to whom, where, when, in what order, and with what \
immediate effect.

DROP everything outside that span, however factual the source is and however \
clearly the event caused it:
  - LATER CONSEQUENCES: a trial, conviction, sentence, inquiry finding, treaty, \
resignation, election result, policy or regulatory change, compensation payment, \
lawsuit, reconstruction, reform, or a long-term outcome that unfolded once the \
event was over.
  - LATER TREATMENT: a documentary, film, television episode, book, song, game \
or artwork about the event, or a fictional work referencing it; a memorial, \
monument, museum, plaque, anniversary or commemoration; a study, report or \
analysis published afterwards; a historian's, journalist's or commentator's \
characterisation of the event.
  - DISTANT BACKGROUND: political, economic or historical context that preceded \
the event and is not itself part of it.
  - THE ARTICLE ITSELF: its sources, citations, images or editing.

The immediate response during the event is part of it -- an evacuation ordered \
while it was still unfolding, firefighters arriving at the scene. A response \
that only began after it ended is not."""

# Output discipline. Kept separate so the definition stays about meaning.
OUTPUT_RULES = """\
Write one proposition per line.
Use a short, plain, past-tense declarative sentence.
No numbering, no bullets, no quotation marks, no commentary, no preamble, no \
blank lines.
If the text contains no proposition that meets the bar, reply with exactly: NONE"""

# Worked examples. Abstract rules alone did not stop this model from emitting
# categorisations and definitions; every DROP line below is a real failure it
# produced on the Vietnam text before these examples were added.
EXAMPLES = """\
Examples of the distinction that matters most -- an event versus a state:

  DROP  The Vietnam War was a proxy war of the Cold War.
        (a categorisation of the war, not something that happened)
  DROP  The Vietnam War was the second of the Indochina wars.
        (classifying it in a sequence, not an occurrence)
  DROP  Vietnam syndrome is an aversion to American overseas military involvement.
        (a definition)
  DROP  The Tet Offensive was a tactical defeat.
        (an evaluation of an event, not the event)
  DROP  US forces relied on air supremacy and overwhelming firepower.
        (an ongoing disposition, no specific occurrence)
  DROP  Bloody fighting continued until 1975.
        (vague continuation, no identifiable event)

  KEEP  The PAVN and Viet Cong launched the Tet Offensive in 1968.
  KEEP  Diem was killed in a US-backed ARVN military coup in 1963.
  KEEP  North Vietnam invaded Laos in 1958.
  KEEP  Saigon fell to the PAVN in 1975.

Examples of scope -- part of the event versus after it:

  DROP  Abdelbaset al-Megrahi was convicted of 270 counts of murder.
        (a trial years later: a consequence, not part of the event)
  DROP  The remaining Chernobyl reactors were shut down by December 2000.
        (a later consequence)
  DROP  A 2019 HBO miniseries dramatised the Chernobyl disaster.
        (a portrayal)
  DROP  A memorial to the victims was unveiled in Lockerbie.
        (commemoration)
  DROP  Historians have described the response as criminally incompetent.
        (a characterisation)

  KEEP  Reactor 4 of the Chernobyl Nuclear Power Plant exploded on 26 April 1986.
  KEEP  The explosion released radioactive material across much of Europe.
  KEEP  Two plant workers died on the night of the explosion.
  KEEP  The Soviet government evacuated 49,000 residents from Pripyat on 27 April 1986.
        (the immediate response, while the event was still unfolding)

Splitting compound statements, one event each:

  Source: "Johnson launched a bombing campaign of the north and deployed combat
  troops, dramatically increasing deployment to 184,000 by 1966, and 536,000 by 1969."
  KEEP  Johnson launched a bombing campaign against North Vietnam.
  KEEP  Johnson deployed combat troops to Vietnam.
  KEEP  US deployment in Vietnam increased to 184,000 by 1966.
  KEEP  US deployment in Vietnam increased to 536,000 by 1969."""

SYSTEM_PROMPT = f"""\
You extract event propositions from text.

{PROPOSITION_DEFINITION}

{STRENGTH_RULES}

{SCOPE_RULES}

{EXAMPLES}

{OUTPUT_RULES}"""

USER_TEMPLATE = """\
{article}Text:
\"\"\"
{chunk}
\"\"\"

List the strong, clear event propositions in this text."""


def article_header(topic: str | None) -> str:
    """The `{article}` slot: names the article so the model can tell which event
    is the subject, without licensing it to invent unstated participants."""
    return f"The subject event of this article is: {topic}\n\n" if topic else ""

# Prefilling an already-closed think block is what stops this model from
# spending its entire token budget on a reasoning trace. See the module docstring.
THINK_PREFILL = "<think>\nI thought about this.\n</think>\n\n"

# ---- second pass: is each proposition actually attested by its source? ----
# The grader answers one token, Yes or No, and the decision is read from the
# token logprobs rather than the text -- that turns a binary verdict into a
# continuous confidence we can threshold. The explicit date/number clause is
# load-bearing: without it the grader waves through claims that reuse a date
# from elsewhere in the chunk ("Saigon fell to the PAVN in 1973", where 1973 is
# the Paris Peace Accords). A local hallucination-detection model (Vectara HHEM)
# scored that same claim 0.950, i.e. attested; this prompt scores it 0.001.
VERIFY_SYSTEM = """\
You verify whether a claim is fully supported by a source text.

A claim is supported only if EVERY element of it is stated in the source: the \
actors, the action, and every date and number. If the source gives a different \
date or number, or attaches that date or number to a different event, the claim \
is NOT supported. If the source does not state something the claim asserts, the \
claim is NOT supported.

One thing does NOT make a claim unsupported: spelling out a reference. The claim \
may replace a pronoun or back-reference from the source with the thing it refers \
to -- "In response, China invaded Vietnam" becomes "China invaded Vietnam in \
response to the Cambodian-Vietnamese War", or "they" becomes the named actor -- \
as long as the referent is identifiable in the source. Treat that as supported.

Answer only Yes or No."""

VERIFY_USER_TEMPLATE = """\
Source:
\"\"\"
{chunk}
\"\"\"

Claim: {claim}

Is the claim fully supported by the source? Answer Yes or No."""

# Measured on test_vietnam.txt, scoring real propositions against their own source
# window and then again with one element corrupted (a date, an actor, a place):
#
#     real propositions          0.953 - 0.981   (n=6)
#     one element corrupted      0.000 - 0.003   (n=6)
#     full pipeline output       floor moved between runs: 0.690 one run,
#                                0.856 the next; nothing below 0.69 in either
#
# The floor moves because the population moves, not just because scores jitter:
# dedup keeps whichever phrasing it saw first and extraction wording shifts
# slightly run to run, so a given proposition may not reappear at all. Treat the
# gap below as roughly located, not precisely measured.
#
# So fabrication is detected decisively and sits near zero, leaving everything
# from ~0.01 to ~0.69 empty in practice. What the 0.69-0.90 band actually measures is grounding
# tightness, not invention: "Johnson launched a bombing campaign against North
# Vietnam" scores 0.883 only because the source wrote "the north", while
# "estimates of Vietnamese soldiers killed..." scores 0.690 because it drops
# "and civilians" -- a real scope distortion. A threshold of 0.4 gates
# fabrication without also filtering paraphrase; raise it toward 0.9 to buy
# strictness about scope and wording, at the cost of real propositions.
VERIFY_SCORE_CALIBRATION = "see comment above"

# Token surfaces counted toward each verdict, lowercased and stripped.
YES_TOKENS = {"yes", "y", "true", "supported"}
NO_TOKENS = {"no", "n", "false", "unsupported"}

# A reply line that is really a refusal/meta-comment rather than a proposition.
REJECT_LINE = re.compile(
    r"^\s*(none|n/?a|no (strong |clear )?propositions?\b|here (are|is)\b|"
    r"the following\b|note:|sorry\b|i (cannot|can't)\b)",
    re.I,
)

# ======================================================================== #


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
_NLP = None


def _spacy_nlp():
    """Load en_core_web_sm once per process. Reloading it per document costs
    ~0.7s each, which is the difference between seconds and minutes over a corpus."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", exclude=["ner", "lemmatizer"])
    return _NLP


def split_sentences(text: str, use_spacy: bool) -> list[str]:
    """Sentence-split the document. spaCy handles the footnote markers and
    abbreviations in Wikipedia prose ("c. 1955[A 1]") that a regex splits wrongly."""
    if use_spacy:
        try:
            nlp = _spacy_nlp()
            doc = nlp(text)
            sents = [" ".join(s.text.split()) for s in doc.sents]
            return [s for s in sents if s]
        except (ImportError, OSError) as exc:
            print(f"  ! spaCy unavailable ({exc}); falling back to regex split",
                  file=sys.stderr)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text)
    return [" ".join(p.split()) for p in parts if p.strip()]


def windows(sentences: list[str], size: int, overlap: int) -> list[tuple[int, str]]:
    """Sliding windows of `size` sentences sharing `overlap` with the previous one.

    -> [(first_sentence_index, joined_text), ...]
    """
    if overlap >= size:
        sys.exit(f"--overlap ({overlap}) must be smaller than --window ({size})")
    step = size - overlap
    out = []
    for start in range(0, max(1, len(sentences)), step):
        chunk = sentences[start : start + size]
        if not chunk:
            break
        out.append((start, " ".join(chunk)))
        if start + size >= len(sentences):
            break          # this window already reached the end
    return out


# --------------------------------------------------------------------------- #
# dedup
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "by", "for",
        "with", "from", "as", "was", "were", "is", "are", "be", "been", "that",
        "this", "its", "their", "his", "her", "it", "which", "into", "during"}


def tokens(line: str) -> frozenset[str]:
    """Content-word token set, for order-insensitive similarity."""
    return frozenset(w for w in _WORD.findall(line.lower()) if w not in STOP)


_NUM = re.compile(r"\d[\d,.]*")


def numbers(line: str) -> frozenset[str]:
    """Numeric tokens, normalised. Two propositions that differ only in their
    numbers are different events ("184,000 by 1966" vs "536,000 by 1969") and
    must never be merged, however much wording they share."""
    return frozenset(m.group().rstrip(".").replace(",", "") for m in _NUM.finditer(line))


EMBED_MODEL = "text-embedding-bge-base-en-v1.5"


async def embed(engine, texts, model, batch=64):
    """text -> unit-normalised embedding, via LM Studio's /v1/embeddings.

    Same server as the generation passes, so this adds no dependency and no
    model download.
    """
    out: dict[str, list[float]] = {}
    uniq = sorted(set(texts))
    for i in range(0, len(uniq), batch):
        slice_ = uniq[i : i + batch]
        try:
            resp = await engine.client.embeddings.create(model=model, input=slice_)
        except Exception as exc:
            print(f"  ! embedding failed ({str(exc)[:80]}); "
                  f"falling back to token-only dedup", file=sys.stderr)
            return {}
        for item in sorted(resp.data, key=lambda d: d.index):
            vec = item.embedding
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out[slice_[item.index]] = [x / norm for x in vec]
    return out


def cosine(a, b):
    """Both inputs are already unit-normalised, so this is just the dot product."""
    return sum(x * y for x, y in zip(a, b))


def similarity(a: frozenset, b: frozenset) -> float:
    """Max of Jaccard and containment.

    Containment catches the case Jaccard misses: one proposition being a longer
    restatement of another ("The Vietnam War was a civil war." inside "... with
    civil warfare as a defining feature from the outset.").
    """
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return max(inter / len(a | b), inter / min(len(a), len(b)))


def dedupe(items: list[tuple[int, str]], threshold: float,
           vectors: dict | None = None, cos_threshold: float = 0.90):
    """items: [(window_start, proposition)] in document order.

    `vectors` adds a semantic check on top of the token one: token overlap misses
    paraphrases that share few words ("The war was marked by torture" vs "Torture
    occurred during the war", Jaccard 0.20 but cosine 0.94). Measured on this
    document, with the numeric guard applied, true paraphrases scored 0.938-0.979
    and genuinely distinct propositions 0.712-0.831 -- so the two are separable,
    but ONLY because the guard first removes minimal pairs that differ just in
    their numbers, which embeddings rate as near-identical (bge-base puts
    "184,000 by 1966" and "536,000 by 1969" at 0.845, nomic at 0.938).

    -> (kept, dropped) where kept entries are dicts with text/count/windows.
    Keeps the first phrasing of each event, counts how many windows produced it
    (a high count means several overlapping windows independently agreed), and
    remembers every window it came from so verification can use any of them as
    the premise.
    """
    kept: list[dict] = []
    dropped = []
    for start, line in items:
        tok, nums = tokens(line), numbers(line)
        hit = None
        vec = (vectors or {}).get(line)
        for entry in kept:
            # The numeric guard runs first and gates BOTH checks: two
            # propositions differing only in a date or quantity are different
            # events no matter how similar their wording or their embeddings.
            if entry["numbers"] != nums:
                continue
            if similarity(tok, entry["tokens"]) >= threshold:
                hit = entry
                break
            if vec is not None and entry.get("vector") is not None \
                    and cosine(vec, entry["vector"]) >= cos_threshold:
                hit = entry
                break
        if hit is not None:
            hit["count"] += 1
            if start not in hit["windows"]:
                hit["windows"].append(start)
            dropped.append((line, hit["text"]))
        else:
            kept.append({"text": line, "tokens": tok, "numbers": nums,
                         "vector": vec, "count": 1, "windows": [start]})
    for entry in kept:
        entry.pop("tokens"), entry.pop("numbers"), entry.pop("vector")
    return kept, dropped


# --------------------------------------------------------------------------- #
# preflight
# --------------------------------------------------------------------------- #
# LM Studio serves concurrent requests out of one shared KV cache sized at the
# model's *loaded* context length, which has nothing to do with what the model
# architecturally supports (qwen3.5-9b supports 262k but was loaded at 2000).
# Overflow surfaces only as `400 Context size has been exceeded` per request, so
# the arithmetic is worth doing up front.
CHARS_PER_TOKEN = 3.5          # deliberately conservative; real ratio is nearer 4


def loaded_context(host: str, model: str) -> int | None:
    """Loaded context length from LM Studio's native API, or None if unavailable."""
    import json
    import urllib.request
    try:
        url = f"{host.rstrip('/')}/api/v0/models"
        with urllib.request.urlopen(url, timeout=10) as fh:
            data = json.loads(fh.read())
    except Exception:
        return None
    for entry in data.get("data", []):
        if entry.get("id") == model:
            return entry.get("loaded_context_length")
    return None


def preflight(host, model, chunks, max_tokens, concurrency):
    """-> (extract_concurrency, verify_concurrency) that fit the context budget.

    The two passes cost very differently and so get separate caps. Extraction
    reserves 2x max_tokens because the engine retries an empty reply at double
    the budget; verification asks for exactly 2 tokens, which makes it ~3x
    cheaper per request and lets it run far wider in the same context. Sizing
    both from one worst-case number needlessly throttles the cheap pass.
    """
    biggest = max((len(c) for _, c in chunks), default=0)
    extract_prompt = len(SYSTEM_PROMPT) + len(USER_TEMPLATE.format(article=article_header("x" * 80), chunk="x" * biggest)) \
        + len(THINK_PREFILL)
    verify_prompt = len(VERIFY_SYSTEM) + len(THINK_PREFILL) + len(
        VERIFY_USER_TEMPLATE.format(chunk="x" * biggest, claim="x" * 200))
    extract_req = int(extract_prompt / CHARS_PER_TOKEN) + 2 * max_tokens
    verify_req = int(verify_prompt / CHARS_PER_TOKEN) + 2

    context = loaded_context(host, model)
    if context is None:
        print(f"  preflight: server context unknown; "
              f"~{extract_req} tok/extract, ~{verify_req} tok/verify")
        return concurrency, concurrency

    extract_fits = max(1, context // extract_req)
    verify_fits = max(1, context // verify_req)
    print(f"  preflight: server context {context:,} tok "
          f"(~{extract_req}/extract, ~{verify_req}/verify)")

    extract_conc = min(concurrency, extract_fits)
    # The cheap pass is allowed past --concurrency: that flag exists to respect
    # the context budget, and verification simply needs much less of it.
    verify_conc = max(extract_conc, verify_fits)
    note = "" if extract_fits >= concurrency else f" (clamped from {concurrency})"
    print(f"             extract concurrency {extract_conc}{note}, "
          f"verify concurrency {verify_conc}")
    if extract_fits == 1 and extract_req > context:
        print(f"             ! even one extract request exceeds the context. Reload "
              f"{model} with at least {extract_req + 256:,} tokens, or lower "
              f"--max-tokens / --window.", file=sys.stderr)
    return extract_conc, verify_conc


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
# The model sometimes ignores "one per line" and returns a paragraph; without
# this, a dozen propositions arrive glued into a single unusable entry.
_SENT_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")

# Periods that do not end a sentence. A single letter covers initials and "c."
# for circa; the rest are the abbreviations Wikipedia prose actually uses.
ABBREV = {"c", "ca", "no", "vs", "st", "mt", "mr", "mrs", "ms", "dr", "prof",
          "gen", "col", "lt", "sgt", "capt", "jr", "sr", "approx", "est",
          "e.g", "i.e", "etc", "u.s", "u.k", "inc", "ltd", "fig", "vol"}
_TRAILING_WORD = re.compile(r"([A-Za-z.]+)\.$")


def split_paragraph(line: str) -> list[str]:
    """Split a reply line into sentences, rejoining false breaks at abbreviations.

    "...fought from c. 1955 to 30 April 1975." must stay one proposition, while a
    genuine paragraph of several propositions still comes apart.
    """
    out: list[str] = []
    for part in _SENT_BREAK.split(line):
        if out:
            match = _TRAILING_WORD.search(out[-1])
            word = match.group(1).rstrip(".").lower() if match else ""
            if word and (len(word) == 1 or word in ABBREV):
                out[-1] = f"{out[-1]} {part}"
                continue
        out.append(part)
    return out


def parse_reply(reply: str) -> list[str]:
    """Pull proposition lines out of one reply, discarding meta-commentary."""
    if reply.startswith("[ERROR:") or reply.startswith("[TRUNCATED:"):
        return []
    lines = []
    for raw in reply.splitlines():
        lines.extend(split_paragraph(raw))
    out = []
    for raw in lines:
        line = raw.strip()
        line = re.sub(r"^[-*•]\s*", "", line)      # bullets
        line = re.sub(r"^\d+[.)]\s*", "", line)         # numbering
        line = line.strip().strip('"').strip()
        if len(line) < 12 or REJECT_LINE.match(line):
            continue
        out.append(line)
    return out


async def run(engine, chunks, max_tokens, topic=None):
    """-> ([(window_start, proposition)], n_failed), in document order."""
    header = article_header(topic)

    async def one(start, chunk):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(article=header, chunk=chunk)},
            {"role": "assistant", "content": THINK_PREFILL},
        ]
        reply = await engine.chat(messages, max_tokens=max_tokens, raw=True)
        return start, reply

    tasks = [one(s, c) for s, c in chunks]
    replies = {}
    for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="extracting"):
        start, reply = await coro
        replies[start] = reply

    items, failed = [], 0
    for start, _ in chunks:
        reply = replies.get(start, "")
        if reply.startswith("[ERROR:") or reply.startswith("[TRUNCATED:"):
            failed += 1
            print(f"  ! window at sentence {start}: {reply[:90]}", file=sys.stderr)
            continue
        for prop in parse_reply(reply):
            items.append((start, prop))
    return items, failed


async def verify_one(engine, chunk, claim, sem=None):
    """-> normalised P(Yes) in [0,1], or None if the grader answered neither.

    Goes at `engine.client` directly: the shared LMStudioEngine.chat() does not
    surface logprobs, and the point here is the distribution over the first
    token, not the text. The engine's semaphore is still respected so both
    passes share one concurrency budget.
    """
    messages = [
        {"role": "system", "content": VERIFY_SYSTEM},
        {"role": "user", "content": VERIFY_USER_TEMPLATE.format(chunk=chunk, claim=claim)},
        {"role": "assistant", "content": THINK_PREFILL},
    ]
    async with (sem if sem is not None else engine.sem):
        try:
            resp = await engine.client.chat.completions.create(
                model=engine.model, messages=messages, max_tokens=2, temperature=0,
                logprobs=True, top_logprobs=20,
            )
        except Exception as exc:
            print(f"  ! verify failed: {str(exc)[:90]}", file=sys.stderr)
            return None

    try:
        tops = resp.choices[0].logprobs.content[0].top_logprobs
    except (AttributeError, IndexError, TypeError):
        return None

    yes = no = 0.0
    for alt in tops:
        word = alt.token.strip().lower()
        prob = math.exp(alt.logprob)
        if word in YES_TOKENS:
            yes += prob
        elif word in NO_TOKENS:
            no += prob
    total = yes + no
    return yes / total if total > 0 else None


async def verify(engine, kept, chunk_by_start, sem=None):
    """Score every kept proposition against each window that produced it.

    A proposition is attested if SOME source window supports it, so the score is
    the max over its windows -- overlapping windows give an event more than one
    chance to be judged against the context that actually contains it.
    """
    pairs = [(i, start) for i, entry in enumerate(kept) for start in entry["windows"]]
    scores: dict[int, list[float]] = collections.defaultdict(list)

    async def one(i, start):
        return i, await verify_one(engine, chunk_by_start[start], kept[i]["text"], sem)

    tasks = [one(i, start) for i, start in pairs]
    for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="verifying"):
        i, score = await coro
        if score is not None:
            scores[i].append(score)

    for i, entry in enumerate(kept):
        entry["score"] = max(scores[i]) if scores.get(i) else None
    return len(pairs)


async def pipeline(args, engine, chunks):
    """Extraction then verification, in ONE event loop.

    LMStudioEngine creates its concurrency semaphore at construction time, so a
    second asyncio.run() would find that semaphore bound to a closed loop.
    """
    t0 = time.time()
    items, failed = await run(engine, chunks, args.max_tokens, topic=args.topic)
    extract_elapsed = time.time() - t0

    vectors = {}
    if not args.no_semantic_dedupe and items:
        vectors = await embed(engine, [line for _, line in items], args.embed_model)
        if vectors:
            print(f"  embedded {len(vectors)} distinct proposition(s) "
                  f"with {args.embed_model}")

    kept, dropped = dedupe(items, args.dedupe_threshold, vectors, args.cosine_threshold)

    print(f"\n{len(items)} raw proposition(s) from {len(chunks) - failed} chunk(s)"
          + (f", {failed} chunk(s) failed" if failed else ""))
    print(f"deduped to {len(kept)} ({len(dropped)} merged as duplicates)")
    print(f"extraction elapsed {extract_elapsed:.1f}s "
          f"({extract_elapsed / max(1, len(chunks)):.1f}s per chunk)")
    multi = sum(1 for e in kept if e["count"] > 1)
    print(f"{multi} proposition(s) came from more than one window "
          f"(independent agreement across the overlap)")

    n_calls, verify_elapsed = 0, 0.0
    if not args.no_verify:
        print()
        t0 = time.time()
        sem = asyncio.Semaphore(getattr(args, "_verify_concurrency", args.concurrency))
        n_calls = await verify(engine, kept, dict(chunks), sem)
        verify_elapsed = time.time() - t0

    return kept, n_calls, verify_elapsed


def histogram(scores, width=34):
    """Coarse distribution, so the threshold can be set from the data."""
    bands = [(0.0, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.5),
             (0.5, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 1.01)]
    out = []
    for lo, hi in bands:
        n = sum(1 for s in scores if s is not None and lo <= s < hi)
        label = f"{lo:.2f}-{hi if hi <= 1 else 1.0:.2f}"
        bar = "#" * round(width * n / max(1, len(scores)))
        out.append(f"    {label:<11} {n:>4}  {bar}")
    unscored = sum(1 for s in scores if s is None)
    if unscored:
        out.append(f"    {'unscored':<11} {unscored:>4}")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", type=pathlib.Path, help="plain-text document")
    p.add_argument("--output", type=pathlib.Path, default=None,
                   help="output .txt (default: <input stem>.propositions.txt)")
    p.add_argument("--host", default=HOST, help=f"LM Studio base host (default: {HOST})")
    p.add_argument("--model", default=MODEL, help=f"model id (default: {MODEL})")
    p.add_argument("--window", type=int, default=5, help="sentences per chunk (default: 5)")
    p.add_argument("--overlap", type=int, default=2,
                   help="sentences shared with the previous chunk (default: 2)")
    p.add_argument("--concurrency", type=int, default=8,
                   help="chunks in flight at once; clamped down by preflight if the "
                        "server's loaded context cannot hold that many (default: 8)")
    p.add_argument("--max-tokens", type=int, default=400,
                   help="reply budget per chunk. The engine retries an empty reply at "
                        "double this, so preflight budgets 2x (default: 400)")
    p.add_argument("--no-preflight", action="store_true",
                   help="skip the context-budget check and use --concurrency as given")
    p.add_argument("--dedupe-threshold", type=float, default=0.75,
                   help="similarity (max of token-set Jaccard and containment) at or "
                        "above which two propositions are the same event. Propositions "
                        "with different numbers are never merged regardless "
                        "(default: 0.75)")
    p.add_argument("--no-spacy", action="store_true",
                   help="use the regex sentence splitter instead of spaCy")
    p.add_argument("--show-chunks", action="store_true",
                   help="print the chunking and exit, making no model calls")
    p.add_argument("--topic", default=None,
                   help="the subject event of the document, shown to the model so the "
                        "scope rules have a referent (e.g. \"Chernobyl disaster\")")
    p.add_argument("--no-semantic-dedupe", action="store_true",
                   help="skip the embedding pass and dedupe on token overlap alone")
    p.add_argument("--embed-model", default=EMBED_MODEL,
                   help=f"LM Studio embedding model (default: {EMBED_MODEL}). bge-base "
                        f"separates paraphrase from minimal pairs better than "
                        f"nomic-embed-text on this task")
    p.add_argument("--cosine-threshold", type=float, default=0.90,
                   help="cosine at or above which two propositions are the same event. "
                        "Only consulted when their numbers match (default: 0.90)")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the second-pass attestation check and keep every proposition")
    p.add_argument("--verify-threshold", type=float, default=0.4,
                   help="keep a proposition only if P(attested) is at or above this. "
                        "See VERIFY_SCORE_CALIBRATION for why 0.4: fabrications land "
                        "near 0.001 and genuine propositions above 0.69, so this sits "
                        "in the empty gap between them (default: 0.4)")
    p.add_argument("--keep-counts", action="store_true",
                   help="prefix each output line with how many windows produced it")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.input.exists():
        sys.exit(f"no such file: {args.input}")

    text = args.input.read_text(encoding="utf-8")
    sentences = split_sentences(text, use_spacy=not args.no_spacy)
    chunks = windows(sentences, args.window, args.overlap)

    print(f"{args.input.name}: {len(text):,} chars, {len(sentences)} sentences")
    print(f"chunking: window {args.window}, overlap {args.overlap} "
          f"-> {len(chunks)} chunk(s), step {args.window - args.overlap}")

    if args.show_chunks:
        for start, chunk in chunks:
            print(f"\n--- chunk @ sentence {start} ({len(chunk)} chars) ---")
            print(chunk[:400] + ("…" if len(chunk) > 400 else ""))
        return 0

    print(f"model: {args.model} at {args.host}")
    concurrency, verify_concurrency = args.concurrency, args.concurrency
    if not args.no_preflight:
        concurrency, verify_concurrency = preflight(
            args.host, args.model, chunks, args.max_tokens, args.concurrency)
    print()
    engine = LMStudioEngine(
        host=args.host, model=args.model,
        max_tokens=args.max_tokens, concurrency=concurrency,
    )
    args._verify_concurrency = verify_concurrency

    kept, n_calls, v_elapsed = asyncio.run(pipeline(args, engine, chunks))

    attested, rejected = kept, []
    if not args.no_verify:
        print(f"verification elapsed {v_elapsed:.1f}s for {n_calls} call(s)"
              f"  ({v_elapsed / max(1, n_calls):.2f}s each)")
        print("\n  P(attested) distribution:")
        print(histogram([e["score"] for e in kept]))
        attested = [e for e in kept
                    if e["score"] is not None and e["score"] >= args.verify_threshold]
        rejected = [e for e in kept if e not in attested]

    out_path = args.output or args.input.with_suffix(".propositions.txt")
    with out_path.open("w", encoding="utf-8") as fh:
        for e in attested:
            fh.write(f"{e['count']}\t{e['text']}\n" if args.keep_counts else f"{e['text']}\n")

    # Nothing is discarded silently: every proposition and its score is kept here
    # so a threshold can be re-chosen without re-running the model.
    scored_path = out_path.with_suffix(".scored.tsv")
    with scored_path.open("w", encoding="utf-8") as fh:
        fh.write("verdict\tscore\twindows\tn_windows\tproposition\n")
        for e in kept:
            score = "" if e["score"] is None else f"{e['score']:.4f}"
            verdict = "keep" if e in attested else "drop"
            fh.write(f"{verdict}\t{score}\t{','.join(str(w) for w in e['windows'])}"
                     f"\t{e['count']}\t{e['text']}\n")

    if not args.no_verify:
        print(f"\nkept {len(attested)} at P(attested) >= {args.verify_threshold}, "
              f"dropped {len(rejected)}")
        if rejected:
            print("\nlowest-scoring drops:")
            ranked = sorted(rejected, key=lambda e: (e["score"] is not None, e["score"] or 0))
            for e in ranked[:8]:
                sc = "n/a" if e["score"] is None else f"{e['score']:.3f}"
                print(f"  {sc:>5}  {e['text'][:84]}")

    # Sorted by score, not document order: what matters when reading this is
    # what sits closest to the gate, which a document-ordered list hides.
    shown = sorted(attested, key=lambda e: (e.get("score") is not None, e.get("score") or 0))
    print(f"\n10 lowest-scoring of {len(attested)} kept "
          f"(nearest the {args.verify_threshold} gate):")
    for e in shown[:10]:
        sc = "  n/a" if e.get("score") is None else f"{e['score']:.3f}"
        print(f"  {sc}  [{e['count']}x] {e['text'][:90]}")
    print(f"\nwrote {out_path}")
    print(f"wrote {scored_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
