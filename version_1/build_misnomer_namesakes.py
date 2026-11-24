#!/usr/bin/env python3
"""
Scrapes the top-N boy and girl names of the 2020s from the SSA baby-names
page, then asks a Claude model (via engines.anthropic_engine.AnthropicEngine)
for each name's most prominent namesake plus a short description, and writes
everything to one TSV.

ssa.gov sits behind Akamai, which 403s non-browser clients, so if the direct
fetch fails we fall back to the Wayback Machine's latest snapshot of the page.

Usage:
    python scripts/build_misnomer_namesakes.py
    python scripts/build_misnomer_namesakes.py --top 50 --batch 16
"""

import argparse
import asyncio
import csv
import html
import json
import re
import sys
import time
from pathlib import Path

import requests
from tqdm.asyncio import tqdm_asyncio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines.anthropic_engine import AnthropicEngine

SSA_URL     = "https://www.ssa.gov/oact/babynames/decades/names2020s.html"
WAYBACK_URL = "https://web.archive.org/web/2026id_/" + SSA_URL  # id_ = raw page, no Wayback toolbar

DEFAULT_MODEL  = "claude-haiku-5-5"
DEFAULT_OUTPUT = "version_1/top_names_2020s_namesakes.tsv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml",
}

PROMPT_TEMPLATE = """You are given a first name: "{name}"

Identify the single most prominent namesake of this name: the one person (real, \
historical, religious, mythological, or fictional) that the average English-speaking \
adult would most likely think of on hearing the name.

Rules:
- Give the name the way that person is commonly known. Include a surname only if \
the person is usually referred to with one (e.g. "Liam Neeson"); omit it if they \
are known by the single name alone (e.g. "Noah" from the Bible).
- The description must be at most 3 sentences, factual, and say who the person is \
and why they are famous.
- Respond with ONLY a JSON object, no markdown fences, no other text:
{{"most_prominent_namesake": "<name>", "description": "<at most 3 sentences>"}}"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default=DEFAULT_MODEL)
    p.add_argument("--output_file", default=DEFAULT_OUTPUT)
    p.add_argument("--top",         type=int, default=50, help="ranks per gender to keep")
    p.add_argument("--batch",       type=int, default=16, help="concurrent in-flight requests")
    p.add_argument("--max-tokens",  type=int, default=2048,
                   help="the model thinks adaptively before answering, so the budget has to cover that too")
    return p.parse_args()


def fetch_page():
    for url in (SSA_URL, WAYBACK_URL):
        for attempt in range(4):
            try:
                r = requests.get(url, headers=HEADERS, timeout=30)
            except requests.RequestException as e:
                print(f"  {url} -> {e}")
                continue
            if r.status_code == 200 and "<td>1</td>" in r.text:
                print(f"Source   : {r.url}")
                return r.text
            print(f"  {url} -> HTTP {r.status_code}")
            if r.status_code != 429:  # only rate limits are worth retrying
                break
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Could not fetch the SSA names page from any source")


def parse_names(page, top):
    """Each body row is: rank, boy name, boy count, girl name, girl count."""
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, flags=re.S | re.I):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)]
        if len(cells) != 5 or not cells[0].isdigit():
            continue
        rank = int(cells[0])
        if rank > top:
            continue
        rows.append({"rank": rank, "name": cells[1], "count": int(cells[2].replace(",", "")), "gender": "M"})
        rows.append({"rank": rank, "name": cells[3], "count": int(cells[4].replace(",", "")), "gender": "F"})
    if len(rows) != 2 * top:
        raise RuntimeError(f"Expected {2 * top} names, parsed {len(rows)} — page layout may have changed")
    rows.sort(key=lambda r: (r["gender"], r["rank"]))
    return rows


def parse_reply(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    obj = json.loads(text[text.index("{"): text.rindex("}") + 1])
    return obj["most_prominent_namesake"].strip(), " ".join(obj["description"].split())


async def lookup(engine, model, max_tokens, row, retries=2):
    prompt = PROMPT_TEMPLATE.format(name=row["name"])
    last_err = None
    for _ in range(retries + 1):
        try:
            resp = await engine.ask(model, prompt, max_tokens=max_tokens, temperature=None)
            row["most_prominent_namesake"], row["namesake_description"] = parse_reply(resp["content"])
            return row
        except Exception as e:
            last_err = e
    row["most_prominent_namesake"] = ""
    row["namesake_description"] = f"ERROR: {last_err}"
    return row


async def main_async(args):
    rows = parse_names(fetch_page(), args.top)
    print(f"Model    : {args.model}")
    print(f"Names    : {len(rows)}")

    engine = AnthropicEngine(concurrency=args.batch)
    rows = await tqdm_asyncio.gather(*(lookup(engine, args.model, args.max_tokens, r) for r in rows))

    out = Path(args.output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "name", "count", "gender", "most_prominent_namesake", "namesake_description"]
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    errors = sum(r["namesake_description"].startswith("ERROR:") for r in rows)
    print(f"Wrote {len(rows)} rows to {out}" + (f" ({errors} errors)" if errors else ""))


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
