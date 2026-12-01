#!/usr/bin/env python3
"""
Step 1: who the people are.

Pulls every human (P31=Q5) with an article on at least one of our language
Wikipedias (common.WIKIS) from Wikidata, via the QLever endpoint, and writes one
parquet per query into wikidata/:

  sitelinks_<wiki>.parquet   qid, title             article title on that Wikipedia
  labels_<lang>.parquet      qid, label             person's name in that language/script
  given.parquet              qid, name, ordinal     given names (P735), ordinal = series ordinal (1 = first)
  family.parquet             qid, name, ordinal     family names (P734)
  occupation.parquet         qid, occupation        P106
  citizenship.parquet        qid, country           P27
  gender.parquet             qid, gender            P21
  birth.parquet              qid, birth_year        earliest P569 year
  name_labels_<lang>.parquet name, label            how each given/family-name item is written per language
  entity_labels.parquet      entity, label          English labels for occupations, countries, genders

QLever's public endpoint stops every query at 30 s *including the download*, so
each query is fetched in ORDER BY pages (the server caches the full result after
the first page, later pages come back in a few seconds). A page that hits the
limit carries an error marker at the end and is retried with half the page size.
Each query's total is checked against a COUNT query.

Free, no GPU. Resumable: finished queries are skipped unless --force.

Usage:
    python pipeline/01_wikidata_people.py
    python pipeline/01_wikidata_people.py --only sitelinks_af given
    python pipeline/01_wikidata_people.py --limit 1000      # smoke test, writes to wikidata_test/
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
import time

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # common.py, paths.py
from common import LABEL_LANGS, USER_AGENT, WIKIS, parse_cell
from paths import WIKIDATA_DIR, WIKIDATA_TEST_DIR

ENDPOINT = "https://qlever.dev/api/wikidata"

PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX schema: <http://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

WIKI_IRIS = " ".join(f"<https://{w}.wikipedia.org/>" for w in WIKIS)
# Humans with an article on at least one of our Wikipedias.
BASE = ("{ SELECT DISTINCT ?item WHERE { ?item wdt:P31 wd:Q5 . "
        f"?a schema:about ?item ; schema:isPartOf ?w . VALUES ?w {{ {WIKI_IRIS} }} }} }}")


def build_queries():
    """name -> (select query without ORDER/LIMIT, output column names, order-by vars)."""
    q = {}
    for w in WIKIS:
        q[f"sitelinks_{w}"] = (
            "SELECT ?item ?title WHERE { ?item wdt:P31 wd:Q5 . "
            f"?a schema:about ?item ; schema:isPartOf <https://{w}.wikipedia.org/> ; schema:name ?title . }}",
            ["qid", "title"], "?item ?title")
    for lang in LABEL_LANGS:
        q[f"labels_{lang}"] = (
            f'SELECT ?item ?label WHERE {{ {BASE} ?item rdfs:label ?label FILTER(LANG(?label)="{lang}") }}',
            ["qid", "label"], "?item ?label")
    for name, prop in (("given", "P735"), ("family", "P734")):
        q[name] = (
            f"SELECT ?item ?name ?ord WHERE {{ {BASE} ?item p:{prop} ?st . ?st ps:{prop} ?name . "
            "OPTIONAL { ?st pq:P1545 ?ord } }",
            ["qid", "name", "ordinal"], "?item ?name ?ord")
    for name, prop, col in (("occupation", "P106", "occupation"),
                            ("citizenship", "P27", "country"),
                            ("gender", "P21", "gender")):
        q[name] = (f"SELECT ?item ?v WHERE {{ {BASE} ?item wdt:{prop} ?v }}", ["qid", col], "?item ?v")
    q["birth"] = (
        f"SELECT ?item (MIN(YEAR(?b)) AS ?y) WHERE {{ {BASE} ?item wdt:P569 ?b }} GROUP BY ?item",
        ["qid", "birth_year"], "?item")
    for lang in LABEL_LANGS:
        q[f"name_labels_{lang}"] = (
            "SELECT ?name ?label WHERE { { SELECT DISTINCT ?name WHERE { ?x wdt:P735|wdt:P734 ?name } } "
            f'?name rdfs:label ?label FILTER(LANG(?label)="{lang}") }}',
            ["name", "label"], "?name ?label")
    q["entity_labels"] = (
        "SELECT ?e ?label WHERE { { SELECT DISTINCT ?e WHERE { ?x wdt:P31 wd:Q5 ; wdt:P106|wdt:P27|wdt:P21 ?e } } "
        '?e rdfs:label ?label FILTER(LANG(?label)="en") }',
        ["entity", "label"], "?e ?label")
    return q


class Truncated(Exception):
    pass


def post(session, query, retries=6):
    """Run one SPARQL query, return the TSV text. Raises Truncated if the server cut the result off."""
    last = None
    for attempt in range(retries):
        try:
            r = session.post(ENDPOINT, data={"query": PREFIXES + query},
                             headers={"Accept": "text/tab-separated-values"}, timeout=120)
            text = r.content.decode("utf-8", errors="replace")
            if r.status_code == 200:
                if "Operation timed out" in text[-2000:] or "incomplete result" in text[-2000:]:
                    raise Truncated()
                return text
            if r.status_code == 400 and "timed out" in text:
                raise Truncated()
            last = f"HTTP {r.status_code}: {text[:200]!r}"
        except requests.RequestException as e:
            last = repr(e)
        time.sleep(min(60, 5 * 2 ** attempt))  # 502s from the public endpoint come and go
    raise RuntimeError(f"query failed after {retries} attempts: {last}")


def parse_tsv(text, columns):
    lines = text.rstrip("\n").split("\n")[1:]  # drop header
    rows = [[parse_cell(c) for c in ln.split("\t")] for ln in lines if ln]
    return pd.DataFrame(rows, columns=columns)


def count_rows(session, select):
    try:
        text = post(session, f"SELECT (COUNT(*) AS ?n) WHERE {{ {{ {select} }} }}", retries=3)
        return int(parse_cell(text.split("\n")[1].strip()))
    except Exception as e:
        tqdm.write(f"    (count query failed, total not checked: {e})")
        return None


def fetch(session, name, select, columns, order, page_size, limit, pos):
    total = limit or count_rows(session, select)
    frames, offset, got = [], 0, 0
    bar = tqdm(total=total, desc=f"  {name}", unit="row", unit_scale=True, position=pos, leave=False)
    while True:
        n = page_size if limit is None else min(page_size, limit - got)
        try:
            text = post(session, f"{select} ORDER BY {order} LIMIT {n} OFFSET {offset}")
        except Truncated:
            if page_size <= 10_000:
                raise RuntimeError(f"{name}: still timing out at page size {page_size}")
            page_size //= 2
            tqdm.write(f"    {name}: page timed out, retrying with page size {page_size:,}")
            continue
        df = parse_tsv(text, columns)
        frames.append(df)
        got += len(df)
        offset += len(df)
        bar.update(len(df))
        if len(df) < n or (limit is not None and got >= limit):
            break
    bar.close()
    out = pd.concat(frames, ignore_index=True).drop_duplicates()
    if total is not None and limit is None and len(out) != total:
        tqdm.write(f"    WARNING {name}: {len(out):,} unique rows but COUNT said {total:,}")
    return out, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="run only these queries (names as in the docstring)")
    ap.add_argument("--force", action="store_true", help="re-run queries whose parquet already exists")
    ap.add_argument("--page-size", type=int, default=250_000)
    ap.add_argument("--limit", type=int, help="smoke test: fetch only this many rows per query into wikidata_test/")
    args = ap.parse_args()

    queries = build_queries()
    if args.only:
        unknown = set(args.only) - set(queries)
        if unknown:
            sys.exit(f"unknown query names: {sorted(unknown)}\nknown: {sorted(queries)}")
        queries = {k: v for k, v in queries.items() if k in args.only}

    out_dir = WIKIDATA_TEST_DIR if args.limit else WIKIDATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    todo = [k for k in queries if args.force or not (out_dir / f"{k}.parquet").exists()]
    skipped = len(queries) - len(todo)
    print(f"Endpoint : {ENDPOINT}\nOutput   : {out_dir}\nQueries  : {len(todo)} to run"
          + (f", {skipped} already done" if skipped else ""))

    for name in tqdm(todo, desc="queries", unit="query", position=0):
        select, columns, order = queries[name]
        t0 = time.time()
        df, total = fetch(session, name, select, columns, order, args.page_size, args.limit, pos=1)
        if "ordinal" in df:
            df["ordinal"] = pd.to_numeric(df["ordinal"], errors="coerce").astype("Int16")
        if "birth_year" in df:
            df["birth_year"] = pd.to_numeric(df["birth_year"], errors="coerce").astype("Int32")
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        manifest[name] = {"rows": len(df), "count_query": total, "seconds": round(time.time() - t0, 1),
                          "fetched": time.strftime("%Y-%m-%d %H:%M:%S")}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        tqdm.write(f"  {name:<22} {len(df):>10,} rows  ({time.time() - t0:.0f}s)")

    print("Done.")


if __name__ == "__main__":
    main()
