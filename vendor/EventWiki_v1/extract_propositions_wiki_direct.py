#!/usr/bin/env python3
"""
Run the proposition pipeline over live Wikipedia articles, one per row of
data/maven_fact/subset_1200.tsv, appending results to a TSV as it goes.

Article text comes from the MediaWiki Action API's plaintext extract
(`action=query&prop=extracts&explaintext`), which returns the whole article as
prose with `== Section ==` headings. Reference lists, bibliographies and other
non-prose tails are stripped before extraction -- they are not narrative and
produce garbage propositions.

Everything downstream is imported from extract_propositions.py rather than
copied, so the proposition definition, the think-prefill trick, the numeric
guard, semantic dedup and the attestation gate all stay single-sourced. Edit the
prompts there and this script follows.

Rows are flushed after every article, and a resumed run skips titles already
present in the output, so an interrupted job loses at most one article. Fetched
article text is cached on disk, so a re-run costs no Wikipedia traffic.

Scale warning: a full Wikipedia article is far larger than the test document.
Expect ~30-60 model calls per article, so 1,200 articles is a long job. Use
--limit to size it first; the script prints a projection from the articles it
has already finished. --max-chars truncates each article if you would rather
cover more titles shallowly.

Usage:
    python data/EventWiki/extract_propositions_wiki_direct.py --limit 3
    python data/EventWiki/extract_propositions_wiki_direct.py
    python data/EventWiki/extract_propositions_wiki_direct.py --max-chars 15000
    python data/EventWiki/extract_propositions_wiki_direct.py --fetch-only
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import pathlib
import re
import sys
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import requests
from tqdm import tqdm

import extract_propositions as ep
from engines.lm_studio import LMStudioEngine

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent

DEFAULT_INPUT = REPO / "data" / "maven_fact" / "subset_1200.tsv"
DEFAULT_OUTPUT = HERE / "wiki_propositions.tsv"
CACHE_DIR = HERE / ".wiki_text_cache"

MW_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "picara-proposition-extractor/1.0 (research script; contact via repo) "
    "python-requests/" + requests.__version__
)

# Sections dropped on their own, without truncating the rest of the article.
# These are faithful to the page but not about the event: the Pan Am 103 article
# has an "In popular culture" section describing a JoJo's Bizarre Adventure arc,
# which the pipeline duly turned into a proposition.
SKIP_SECTIONS = {
    "in popular culture", "popular culture", "in fiction", "in media",
    "cultural references", "depictions", "depictions in media", "in film",
    "in literature", "in literature and film", "dramatizations",
    "dramatisations", "documentaries", "films", "television", "in music",
    "media portrayals", "portrayals in media",
}

# Non-prose tails. Everything from the first of these headings onward is dropped.
STOP_SECTIONS = {
    "references", "external links", "see also", "notes", "bibliography",
    "further reading", "citations", "sources", "footnotes", "works cited",
    "notes and references", "general references", "primary sources",
}

OUTPUT_COLUMNS = [
    "title",            # the dataset's title, as given in the subset TSV
    "resolved_title",   # the Wikipedia article actually fetched
    "rank",             # pageview rank, carried through from the subset
    "category",         # Jev event category, carried through
    "status",           # ok | no_propositions | no_text | fetch_error
    "proposition",
    "score",            # P(attested) from the verification pass
    "agreement",        # how many windows independently produced it
    "windows",          # which window(s), by first sentence index
]


# --------------------------------------------------------------------------- #
# fetching
# --------------------------------------------------------------------------- #
def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def cache_path(title: str) -> pathlib.Path:
    safe = urllib.parse.quote(title.replace(" ", "_"), safe="")[:180]
    return CACHE_DIR / f"{safe}.txt"


def fetch_article(session, title: str, tries: int = 4) -> tuple[str, str]:
    """-> (plaintext, status). Cached on disk; status is 'ok' or a failure reason."""
    path = cache_path(title)
    if path.exists():
        return path.read_text(encoding="utf-8"), "ok"

    delay = 1.5
    for attempt in range(tries):
        try:
            resp = session.get(MW_API, timeout=60, params={
                "action": "query", "prop": "extracts", "explaintext": "1",
                "redirects": "1", "format": "json", "formatversion": "2",
                "titles": title,
            })
        except requests.RequestException:
            if attempt == tries - 1:
                return "", "fetch_error"
            time.sleep(delay); delay *= 2
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            if attempt == tries - 1:
                return "", f"http_{resp.status_code}"
            time.sleep(delay); delay *= 2
            continue
        try:
            pages = resp.json()["query"]["pages"]
        except (ValueError, KeyError):
            return "", "bad_response"
        if not pages or pages[0].get("missing"):
            return "", "no_text"
        text = pages[0].get("extract") or ""
        if not text.strip():
            return "", "no_text"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text, "ok"
    return "", "fetch_error"


_HEADING = re.compile(r"^(==+)\s*(.+?)\s*\1$", re.M)


def clean_article(text: str, max_chars: int = 0) -> str:
    """Strip non-prose sections and heading lines, leaving narrative prose.

    Reference lists and external links are not narrative and yield propositions
    about citations rather than events, so everything from the first such heading
    onward is cut.
    """
    cut = len(text)
    for match in _HEADING.finditer(text):
        if match.group(2).strip().lower() in STOP_SECTIONS:
            cut = match.start()
            break
    body = text[:cut]

    # Excise SKIP_SECTIONS in place: drop from the heading until the next
    # heading at the same or a higher level, keeping everything after it.
    spans = []
    headings = list(_HEADING.finditer(body))
    for i, match in enumerate(headings):
        if match.group(2).strip().lower() not in SKIP_SECTIONS:
            continue
        level = len(match.group(1))
        end = len(body)
        for later in headings[i + 1:]:
            if len(later.group(1)) <= level:
                end = later.start()
                break
        spans.append((match.start(), end))
    for start, end in reversed(spans):
        body = body[:start] + body[end:]

    kept = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or _HEADING.match(stripped):
            continue
        # Stray list fragments and one-word lines are not prose.
        if len(stripped) < 40 and not stripped.endswith((".", "!", "?")):
            continue
        kept.append(stripped)

    out = "\n".join(kept)
    if max_chars and len(out) > max_chars:
        # Cut at a sentence boundary so the last window is not a fragment.
        clipped = out[:max_chars]
        last = max(clipped.rfind(". "), clipped.rfind(".\n"))
        out = clipped[: last + 1] if last > max_chars // 2 else clipped
    return out


# --------------------------------------------------------------------------- #
# per-article pipeline
# --------------------------------------------------------------------------- #
async def process_article(engine, args, row, text, verify_sem=None):
    """-> (list of output rows, n_calls). Reuses extract_propositions wholesale."""
    sentences = ep.split_sentences(text, use_spacy=not args.no_spacy)
    chunks = ep.windows(sentences, args.window, args.overlap)
    if not chunks:
        return [], 0

    topic = row.get("resolved_title") or row["title"]
    items, failed = await ep.run(engine, chunks, args.max_tokens, topic=topic)
    if not items:
        return [], len(chunks)

    vectors = {}
    if not args.no_semantic_dedupe:
        vectors = await ep.embed(engine, [line for _, line in items], args.embed_model)

    kept, _dropped = ep.dedupe(items, args.dedupe_threshold, vectors, args.cosine_threshold)

    n_calls = len(chunks)
    if not args.no_verify:
        n_calls += await ep.verify(engine, kept, dict(chunks), verify_sem)
        kept = [e for e in kept
                if e["score"] is not None and e["score"] >= args.verify_threshold]
    else:
        for entry in kept:
            entry.setdefault("score", None)

    out = []
    for entry in kept:
        out.append({
            "title": row["title"],
            "resolved_title": row.get("resolved_title") or row["title"],
            "rank": row.get("rank", ""),
            "category": row.get("category", ""),
            "status": "ok",
            "proposition": entry["text"].replace("\t", " ").replace("\n", " "),
            "score": "" if entry.get("score") is None else f"{entry['score']:.4f}",
            "agreement": entry["count"],
            "windows": ",".join(str(w) for w in entry["windows"]),
        })
    return out, n_calls


def sentinel(row, status):
    """A row recording that a title was attempted but produced nothing, so a
    resumed run does not retry it forever."""
    return {
        "title": row["title"],
        "resolved_title": row.get("resolved_title") or row["title"],
        "rank": row.get("rank", ""), "category": row.get("category", ""),
        "status": status, "proposition": "", "score": "", "agreement": "", "windows": "",
    }


# --------------------------------------------------------------------------- #
async def main_async(args, rows, out_path, done):
    # Size both passes against the server's real context budget, using the
    # widest window this corpus will produce rather than one sample article.
    probe = [(0, "x" * (args.window * 260))]
    extract_conc, verify_conc = ep.preflight(args.host, args.model, probe,
                                             args.max_tokens, args.concurrency)
    engine = LMStudioEngine(host=args.host, model=args.model,
                            max_tokens=args.max_tokens, concurrency=extract_conc)
    verify_sem = asyncio.Semaphore(verify_conc)
    session = make_session()

    todo = [r for r in rows if r["title"] not in done]
    print(f"{len(rows)} title(s) in input, {len(done)} already done, {len(todo)} to go\n")
    if not todo:
        return 0, 0

    new_file = not out_path.exists()
    fh = out_path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, delimiter="\t",
                            extrasaction="ignore")
    if new_file:
        writer.writeheader()
        fh.flush()

    total_props, total_calls, t_start = 0, 0, time.time()
    bar = tqdm(todo, desc="articles", unit="art")
    try:
        for row in bar:
            title = row.get("resolved_title") or row["title"]
            raw, status = fetch_article(session, title)
            if status != "ok":
                writer.writerow(sentinel(row, status)); fh.flush()
                print(f"  ! {row['title']}: {status}", file=sys.stderr)
                continue

            text = clean_article(raw, args.max_chars)
            if len(text) < 200:
                writer.writerow(sentinel(row, "no_text")); fh.flush()
                continue

            try:
                out_rows, n_calls = await process_article(
                    engine, args, row, text, verify_sem)
            except Exception as exc:                 # one bad article must not end the run
                writer.writerow(sentinel(row, "error")); fh.flush()
                print(f"  ! {row['title']}: {type(exc).__name__} {str(exc)[:90]}",
                      file=sys.stderr)
                continue

            # Flushed per article, so the file is always readable mid-run.
            for out_row in (out_rows or [sentinel(row, "no_propositions")]):
                writer.writerow(out_row)
            fh.flush()

            total_props += len(out_rows)
            total_calls += n_calls
            elapsed = time.time() - t_start
            n_done = bar.n + 1
            bar.set_postfix(props=total_props, calls=total_calls,
                            spa=f"{elapsed / n_done:.1f}s",
                            eta=f"{(elapsed / n_done) * (len(todo) - n_done) / 60:.0f}m")
    finally:
        fh.close()
    return total_props, total_calls


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT,
                   help=f"subset TSV with title/resolved_title (default: {DEFAULT_INPUT.name})")
    p.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT,
                   help=f"output TSV, appended to (default: {DEFAULT_OUTPUT.name})")
    p.add_argument("--limit", type=int, default=0, help="only the first N titles")
    p.add_argument("--max-chars", type=int, default=0,
                   help="truncate each article to this many characters at a sentence "
                        "boundary; 0 means the whole article (default: 0)")
    p.add_argument("--fetch-only", action="store_true",
                   help="download and cache article text, run no model calls")
    p.add_argument("--restart", action="store_true",
                   help="ignore an existing output file and start over")
    # Pipeline knobs, defaults inherited from extract_propositions.py.
    p.add_argument("--host", default=ep.HOST)
    p.add_argument("--model", default=ep.MODEL)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=7)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--dedupe-threshold", type=float, default=0.75)
    p.add_argument("--cosine-threshold", type=float, default=0.90)
    p.add_argument("--embed-model", default=ep.EMBED_MODEL)
    p.add_argument("--verify-threshold", type=float, default=0.4)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-semantic-dedupe", action="store_true")
    p.add_argument("--no-spacy", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.input.exists():
        sys.exit(f"no such input file: {args.input}")

    with args.input.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if "title" not in (rows[0] if rows else {}):
        sys.exit(f"{args.input} has no 'title' column")
    if args.limit:
        rows = rows[: args.limit]

    out_path = args.output
    if args.restart and out_path.exists():
        out_path.unlink()
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8", newline="") as fh:
            done = {r["title"] for r in csv.DictReader(fh, delimiter="\t") if r.get("title")}

    print(f"input   {args.input}  ({len(rows)} row(s))")
    print(f"output  {out_path}")
    print(f"cache   {CACHE_DIR}")

    if args.fetch_only:
        session = make_session()
        sizes = []
        for row in tqdm([r for r in rows if r["title"] not in done], desc="fetching"):
            raw, status = fetch_article(session, row.get("resolved_title") or row["title"])
            if status == "ok":
                sizes.append(len(clean_article(raw, args.max_chars)))
        if sizes:
            sizes.sort()
            print(f"\ncleaned article chars: median {sizes[len(sizes) // 2]:,}  "
                  f"min {sizes[0]:,}  max {sizes[-1]:,}")
        return 0

    print(f"model   {args.model} at {args.host}  (concurrency {args.concurrency})")
    props, calls = asyncio.run(main_async(args, rows, out_path, done))
    print(f"\nwrote {props:,} proposition(s) from {calls:,} model call(s) to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
