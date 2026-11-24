#!/usr/bin/env python3
"""
Run the proposition pipeline over the Wikipedia article for each name's
most_prominent_namesake in version_1/top_names_2020s_namesakes.tsv, and look
up the article's average monthly pageviews as a second commonality metric.

This is the namesake counterpart of vendor/EventWiki_v1/extract_propositions_wiki_direct.py
and imports its fetching/cleaning and the whole extract -> dedupe -> verify chain
from there and from extract_propositions.py. The one thing it replaces is the
extraction prompt: the EventWiki prompt only admits events and drops states, but
for a person or character the states ("Emma Watson is an English actress") are
the point. The verification pass is unchanged.

Title resolution: a namesake string is not always a Wikipedia title ("Charlotte"
is a disambiguation page, "Hudson" from Aliens has no article of its own), so
TITLE_OVERRIDES maps those names onto the article that actually covers the
namesake. Redirects into a section of a list page ("Lily Potter" ->
"List of Harry Potter characters#Lily Potter") are followed and only that
section is mined. Anything still landing on a disambiguation or missing page is
written as an `unresolved` sentinel rather than mined.

Two outputs, both in version_1:
  top_names_2020s_namesake_wiki.tsv           one row per name: resolved article,
                                              avg monthly views, proposition count
  top_names_2020s_namesake_propositions.tsv   one row per proposition, keyed by
                                              `subject` (article or article#section)
Names sharing a namesake (Michael / Jackson -> Michael Jackson) share a subject,
so each article is mined once and joined back through the summary file.

Usage:
    python version_1/extract_propositions_namesakes.py --fetch-only
    python version_1/extract_propositions_namesakes.py --limit 3
    python version_1/extract_propositions_namesakes.py
    python version_1/extract_propositions_namesakes.py --max-chars 20000
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import datetime as dt
import json
import pathlib
import sys
import time
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "vendor" / "EventWiki_v1"))
sys.path.insert(0, str(REPO))

from tqdm import tqdm

import extract_propositions as ep
import extract_propositions_wiki_direct as wd
from engines.lm_studio import LMStudioEngine

DEFAULT_INPUT = HERE / "top_names_2020s_namesakes.tsv"
DEFAULT_OUTPUT = HERE / "top_names_2020s_namesake_propositions.tsv"
DEFAULT_SUMMARY = HERE / "top_names_2020s_namesake_wiki.tsv"

# Separate from EventWiki's cache; wd.fetch_article reads this global at call time.
wd.CACHE_DIR = HERE / ".wiki_text_cache"
PAGEVIEWS_CACHE = wd.CACHE_DIR / "_pageviews.json"

PAGEVIEWS_API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                 "en.wikipedia.org/all-access/user/{title}/monthly/{start}/{end}")

# Keyed by SSA name, not by namesake string: "Matthew" is the namesake of both
# Mateo and Matthew, and the override is about which article covers it.
# A "Title#Section" value mines only that section.
TITLE_OVERRIDES = {
    "Charlotte": "Charlotte's Web",
    "Aurora":    "Aurora (Sleeping Beauty)",
    "Ellie":     "Ellie (The Last of Us)",
    "Layla":     "Layla and Majnun",
    # The namesakes TSV says "Eliana Ramirez", who does not exist; its description
    # (Dance Moms dancer) is Elliana Walmsley.
    "Eliana":    "Elliana Walmsley",
    "Madison":   "Splash (film)",
    "Nova":      "Nova (Richard Rider)",
    # "Riley Andersen" redirects to the franchise's cast list; the film is better.
    "Riley":     "Inside Out",
    "Ivy":       "Poison Ivy (character)",
    "Naomi":     "Naomi (biblical figure)",
    "Mateo":     "Matthew the Apostle",
    "Matthew":   "Matthew the Apostle",
    "Sebastian": "List of The Little Mermaid characters#Sebastian",
    "Daniel":    "Daniel (biblical figure)",
    "Hudson":    "Aliens (film)",
    "Joseph":    "Joseph (Genesis)",
    "Logan":     "Wolverine (character)",
    "Luca":      "Luca (2021 film)",
    "Aiden":     "Aiden Pearce",
    "Santiago":  "The Old Man and the Sea",
    "Jayden":    "Jaden Smith",
}

PROP_COLUMNS = [
    "subject",      # Wikipedia article, or "article#section"; joins to the summary
    "status",       # ok | no_propositions | no_text | unresolved | fetch_error | error
    "proposition",
    "score",        # P(attested) from the verification pass
    "agreement",    # how many windows independently produced it
    "windows",      # which window(s), by first sentence index
]

SUMMARY_COLUMNS = [
    "rank", "name", "most_prominent_namesake",
    "subject",            # what was mined (article or article#section)
    "wiki_description",   # Wikidata short description, to eyeball the resolution
    "avg_monthly_views",  # mean of the last N complete months, user agents only
    "view_months",
    "n_propositions",
    "status",
]


# --------------------------------------------------------------------------- #
# namesake extraction prompt -- replaces ep.SYSTEM_PROMPT for this script only
# --------------------------------------------------------------------------- #
PROPOSITION_DEFINITION = """\
A proposition is a single, self-contained, declarative statement of one fact \
about the subject of the text: who or what they are, what they did, what \
happened to them, what they are known for, or how they relate to other people, \
places and works.

It must satisfy all of these:
  - ONE FACT. Exactly one claim per proposition. If the source sentence states \
three facts, that is three propositions.
  - STANDALONE. Understandable with no access to the source text. Replace every \
pronoun and back-reference with the explicit name ("she" -> "Amelia Earhart", \
"the film" -> "Splash"). A reader who sees only this one line must know who or \
what it is about.
  - GROUNDED. Asserts only what the source states. Add no dates, causes, \
motives, outcomes or participants that are not in the text.
  - SPECIFIC. Name the people, works, places and dates when the source gives \
them.
  - ABOUT THE SUBJECT. The subject must be named in the proposition, or the \
proposition must be about the work, story or role the subject is central to."""

STRENGTH_RULES = """\
Return ONLY strong, clear propositions. Be conservative -- it is better to \
return two solid propositions than eight shaky ones.

KEEP a proposition only if the source asserts it plainly and factually.

DROP it if any of the following apply:
  - HEDGED OR UNCERTAIN: the source says it may, might, could, or is \
believed/reported/alleged to be so.
  - OPINION OR EVALUATION: the source is praising, judging or characterising \
rather than reporting ("she was one of the greatest singers of her era", \
"critics called the role iconic").
  - VAGUE: what is claimed cannot be pinned down ("he faced many challenges", \
"her career flourished").
  - TRIVIA ABOUT SOMEONE ELSE: a fact about another person, place or work that \
does not involve the subject.
  - METADATA: statistics about rankings, box-office minutiae, citation counts, \
or anything about the article itself, its sources or its images."""

EXAMPLES = """\
Examples, for an article whose subject is Amelia Earhart:

  KEEP  Amelia Earhart was an American aviator.
  KEEP  Amelia Earhart was the first woman to fly solo across the Atlantic Ocean.
  KEEP  Amelia Earhart disappeared over the central Pacific Ocean in 1937.
  KEEP  Amelia Earhart married George P. Putnam in 1931.
  DROP  Earhart remains an enduring icon of aviation.
        (an evaluation)
  DROP  George P. Putnam had previously published Charles Lindbergh's memoir.
        (about someone else, not the subject)
  DROP  She received the Distinguished Flying Cross.
        (not standalone: "she" must be "Amelia Earhart")

Splitting compound statements, one fact each:

  Source: "Watson is an English actress who played Hermione Granger in the Harry
  Potter films and was appointed a UN Women Goodwill Ambassador in 2014."
  KEEP  Emma Watson is an English actress.
  KEEP  Emma Watson played Hermione Granger in the Harry Potter films.
  KEEP  Emma Watson was appointed a UN Women Goodwill Ambassador in 2014."""

OUTPUT_RULES = """\
Write one proposition per line.
Use a short, plain declarative sentence.
No numbering, no bullets, no quotation marks, no commentary, no preamble, no \
blank lines.
If the text contains no proposition that meets the bar, reply with exactly: NONE"""

SYSTEM_PROMPT = f"""\
You extract factual propositions about a named subject from text.

{PROPOSITION_DEFINITION}

{STRENGTH_RULES}

{EXAMPLES}

{OUTPUT_RULES}"""

USER_TEMPLATE = """\
{article}Text:
\"\"\"
{chunk}
\"\"\"

List the strong, clear propositions about the subject in this text."""


def article_header(topic: str | None) -> str:
    return f"The subject of this text is: {topic}\n\n" if topic else ""


# ep.run and ep.preflight look these up as module globals at call time.
ep.SYSTEM_PROMPT = SYSTEM_PROMPT
ep.USER_TEMPLATE = USER_TEMPLATE
ep.article_header = article_header


# --------------------------------------------------------------------------- #
# resolution and pageviews
# --------------------------------------------------------------------------- #
def resolve_titles(session, wanted: list[str]) -> dict[str, dict]:
    """title -> {title, fragment, description, status}, following redirects."""
    out = {}
    for i in range(0, len(wanted), 50):
        batch = wanted[i:i + 50]
        for attempt in range(6):
            resp = session.get(wd.MW_API, timeout=60, params={
                "action": "query", "titles": "|".join(batch), "redirects": "1",
                "prop": "pageprops|description", "ppprop": "disambiguation",
                "format": "json", "formatversion": "2",
            })
            if resp.status_code == 200:
                break
            if attempt == 5:
                resp.raise_for_status()
            # Rate-limited: a 429 with an HTML body and Retry-After (~60s).
            time.sleep(float(resp.headers.get("retry-after") or 30))
        q = resp.json()["query"]
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir = {n["from"]: n for n in q.get("redirects", [])}
        pages = {p["title"]: p for p in q["pages"]}
        for t in batch:
            t1 = norm.get(t, t)
            r = redir.get(t1)
            final = r["to"] if r else t1
            page = pages.get(final, {})
            if page.get("missing") or not page:
                status = "unresolved"
            elif "disambiguation" in page.get("pageprops", {}):
                status = "unresolved"
            else:
                status = "ok"
            out[t] = {"title": final, "fragment": (r or {}).get("tofragment", ""),
                      "description": page.get("description", ""), "status": status}
    return out


def view_window(months: int) -> tuple[str, str]:
    """The last `months` complete calendar months, as pageview API timestamps."""
    first_of_this = dt.date.today().replace(day=1)
    end = first_of_this - dt.timedelta(days=1)
    y, m = first_of_this.year, first_of_this.month - months
    while m <= 0:
        y, m = y - 1, m + 12
    return f"{y:04d}{m:02d}01", end.strftime("%Y%m%d")


def avg_monthly_views(session, title: str, months: int) -> tuple[str, int]:
    """-> (mean views per month as a string, months of data). ('', 0) on failure.

    Successes and 404s are cached in PAGEVIEWS_CACHE, keyed by title and window,
    so a re-run only re-asks for the ones that were rate-limited.
    """
    start, end = view_window(months)
    key = f"{title}|{start}|{end}"
    cache = json.loads(PAGEVIEWS_CACHE.read_text()) if PAGEVIEWS_CACHE.exists() else {}
    if key in cache:
        return tuple(cache[key])

    url = PAGEVIEWS_API.format(
        title=urllib.parse.quote(title.replace(" ", "_"), safe=""), start=start, end=end)
    result, delay = None, 2.0
    for _ in range(6):
        try:
            resp = session.get(url, timeout=60)
        except Exception:
            time.sleep(delay); delay *= 2
            continue
        if resp.status_code == 404:
            result = ("", 0)
            break
        if resp.status_code != 200:
            # 429s carry Retry-After (~60s); the short backoff alone gives up too early.
            time.sleep(float(resp.headers.get("retry-after") or delay)); delay *= 2
            continue
        items = resp.json().get("items", [])
        result = ((f"{sum(i['views'] for i in items) / len(items):.0f}", len(items))
                  if items else ("", 0))
        break
    if result is None:
        print(f"  ! pageviews for {title!r} failed; re-run to retry", file=sys.stderr)
        return "", 0
    cache[key] = result
    PAGEVIEWS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    PAGEVIEWS_CACHE.write_text(json.dumps(cache, indent=0))
    return result


def extract_section(text: str, heading: str) -> str:
    """The body under `heading` in a plaintext extract, up to the next heading at
    the same or a higher level. Empty if the heading is not found."""
    headings = list(wd._HEADING.finditer(text))
    for i, match in enumerate(headings):
        if match.group(2).strip().lower() != heading.strip().lower():
            continue
        level = len(match.group(1))
        end = len(text)
        for later in headings[i + 1:]:
            if len(later.group(1)) <= level:
                end = later.start()
                break
        return text[match.end():end]
    return ""


def build_subjects(rows, session, months):
    """Annotate each input row with its subject; -> {subject: info} for mining."""
    wanted = []
    for row in rows:
        target = TITLE_OVERRIDES.get(row["name"], row["most_prominent_namesake"])
        title, _, section = target.partition("#")
        row["_lookup"], row["_section"] = title, section
        wanted.append(title)
    resolved = resolve_titles(session, list(dict.fromkeys(wanted)))

    subjects = {}
    for row in tqdm(rows, desc="resolving + pageviews"):
        res = resolved[row["_lookup"]]
        section = row["_section"] or res["fragment"]
        subject = res["title"] + (f"#{section}" if section else "")
        row["subject"] = subject
        row["wiki_description"] = res["description"]
        row["status"] = res["status"]
        if subject not in subjects:
            views, n = ("", 0)
            if res["status"] == "ok":
                views, n = avg_monthly_views(session, res["title"], months)
            subjects[subject] = {"title": res["title"], "section": section,
                                 "topic": row["most_prominent_namesake"],
                                 "status": res["status"],
                                 "views": views, "view_months": n}
        row["avg_monthly_views"] = subjects[subject]["views"]
        row["view_months"] = subjects[subject]["view_months"]
        if res["status"] != "ok":
            print(f"  ! {row['name']}: {row['_lookup']!r} is a disambiguation or "
                  f"missing page -- add a TITLE_OVERRIDES entry", file=sys.stderr)
    return subjects


TRANSIENT = ("http_", "fetch_error", "bad_response")


def subject_text(session, info, max_chars, rate_limit_waits=4):
    """-> (cleaned text, status).

    wd.fetch_article backs off ~10s in total, but Wikipedia's 429s ask for ~60s
    (Retry-After), so a cold cache needs these longer waits on top.
    """
    for attempt in range(rate_limit_waits + 1):
        raw, status = wd.fetch_article(session, info["title"])
        if not status.startswith(TRANSIENT) or attempt == rate_limit_waits:
            break
        time.sleep(60)
    if status != "ok":
        return "", status
    if info["section"]:
        raw = extract_section(raw, info["section"])
    text = wd.clean_article(raw, max_chars)
    return (text, "ok") if len(text) >= 200 else ("", "no_text")


def write_summary(path, rows, out_path):
    counts, statuses = collections.Counter(), {}
    if out_path.exists():
        with out_path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                statuses[r["subject"]] = r["status"]
                if r["status"] == "ok":
                    counts[r["subject"]] += 1
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            mined = statuses.get(row["subject"])
            writer.writerow({**row,
                             "n_propositions": counts[row["subject"]] if mined else "",
                             "status": mined or row["status"]})


def sentinel(subject, status):
    return {"subject": subject, "status": status, "proposition": "", "score": "",
            "agreement": "", "windows": ""}


# --------------------------------------------------------------------------- #
async def main_async(args, subjects, out_path, done, session):
    probe = [(0, "x" * (args.window * 260))]
    extract_conc, verify_conc = ep.preflight(args.host, args.model, probe,
                                             args.max_tokens, args.concurrency)
    engine = LMStudioEngine(host=args.host, model=args.model,
                            max_tokens=args.max_tokens, concurrency=extract_conc)
    verify_sem = asyncio.Semaphore(verify_conc)

    todo = [s for s in subjects if s not in done]
    print(f"{len(subjects)} subject(s), {len(done)} already done, {len(todo)} to go\n")
    if not todo:
        return 0, 0

    new_file = not out_path.exists()
    fh = out_path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fh, fieldnames=PROP_COLUMNS, delimiter="\t",
                            extrasaction="ignore")
    if new_file:
        writer.writeheader()
        fh.flush()

    total_props, total_calls, t_start = 0, 0, time.time()
    bar = tqdm(todo, desc="namesakes", unit="art")
    try:
        for subject in bar:
            info = subjects[subject]
            if info["status"] != "ok":
                writer.writerow(sentinel(subject, info["status"])); fh.flush()
                continue
            text, status = subject_text(session, info, args.max_chars)
            if status != "ok":
                # A transient failure gets no sentinel, so a resumed run retries it.
                if not status.startswith(TRANSIENT):
                    writer.writerow(sentinel(subject, status)); fh.flush()
                print(f"  ! {subject}: {status}", file=sys.stderr)
                continue

            # process_article only needs a title and the name for the prompt header.
            row = {"title": subject, "resolved_title": info["topic"]}
            try:
                out_rows, n_calls = await wd.process_article(
                    engine, args, row, text, verify_sem)
            except Exception as exc:                 # one bad article must not end the run
                writer.writerow(sentinel(subject, "error")); fh.flush()
                print(f"  ! {subject}: {type(exc).__name__} {str(exc)[:90]}",
                      file=sys.stderr)
                continue

            for out_row in out_rows:
                out_row["subject"] = subject
                writer.writerow(out_row)
            if not out_rows:
                writer.writerow(sentinel(subject, "no_propositions"))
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
    p.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT,
                   help=f"propositions TSV, appended to (default: {DEFAULT_OUTPUT.name})")
    p.add_argument("--summary", type=pathlib.Path, default=DEFAULT_SUMMARY,
                   help=f"per-name TSV, rewritten each run (default: {DEFAULT_SUMMARY.name})")
    p.add_argument("--limit", type=int, default=0, help="only the first N names")
    p.add_argument("--view-months", type=int, default=12,
                   help="average pageviews over this many complete months (default: 12)")
    p.add_argument("--max-chars", type=int, default=0,
                   help="truncate each article to this many characters at a sentence "
                        "boundary; 0 means the whole article (default: 0)")
    p.add_argument("--fetch-only", action="store_true",
                   help="resolve titles, fetch pageviews and article text, write the "
                        "summary, run no model calls")
    p.add_argument("--restart", action="store_true",
                   help="ignore an existing propositions file and start over")
    # Pipeline knobs, defaults matching extract_propositions_wiki_direct.py.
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
    with args.input.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if args.limit:
        rows = rows[: args.limit]

    out_path = args.output
    if args.restart and out_path.exists():
        out_path.unlink()
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8", newline="") as fh:
            done = {r["subject"] for r in csv.DictReader(fh, delimiter="\t")}

    print(f"input   {args.input}  ({len(rows)} name(s))")
    print(f"output  {out_path}")
    print(f"summary {args.summary}")
    print(f"cache   {wd.CACHE_DIR}")

    session = wd.make_session()
    subjects = build_subjects(rows, session, args.view_months)

    if args.fetch_only:
        sizes = []
        for subject, info in tqdm(subjects.items(), desc="fetching"):
            if info["status"] != "ok":
                continue
            text, status = subject_text(session, info, args.max_chars)
            if status == "ok":
                sizes.append((len(text), subject))
            else:
                print(f"  ! {subject}: {status}", file=sys.stderr)
        write_summary(args.summary, rows, out_path)
        if sizes:
            sizes.sort()
            print(f"\ncleaned article chars: median {sizes[len(sizes) // 2][0]:,}  "
                  f"min {sizes[0][0]:,} ({sizes[0][1]})  "
                  f"max {sizes[-1][0]:,} ({sizes[-1][1]})  "
                  f"total {sum(s for s, _ in sizes):,}")
        return 0

    print(f"model   {args.model} at {args.host}  (concurrency {args.concurrency})")
    try:
        props, calls = asyncio.run(main_async(args, subjects, out_path, done, session))
    finally:
        write_summary(args.summary, rows, out_path)
    print(f"\nwrote {props:,} proposition(s) from {calls:,} model call(s) to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
