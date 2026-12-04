#!/usr/bin/env python3
"""
Step 2 (phase 2): reference values from Wikidata for every target, so answers about real people can be
checked against facts assembled in advance.

Reads the step-1 run's targets.tsv and source_data/questions/phase2_questions.tsv (its `reference` column
names the Wikidata properties per question). Fetches, from QLever (the only network use), each
target's values for those properties with English labels, plus the country of the birthplace (P17), so
"born in Gary, Indiana" matches a birthplace recorded as a hospital in Gary (P19/P131+, P19/P17).

  P19 birthplace (+ its country)   P106 occupation   P800 notable work   P166 award received
  P108 employer   P463 member of   P54 member of sports team   P102 political party

Writes a new run folder generated_data_phase_2/02_reference_facts/<YYYYMMDD-HHMMSS>_<rows>/:
  reference.tsv   one row per (target, question, value): qid, label, question_id, property, value_qid, value
  coverage.tsv    per question x field: share of targets with at least one value
  report.txt, manifest.json

Usage:
    .venv/bin/python pipeline/02_reference_facts.py                       # latest step-1 run
    .venv/bin/python pipeline/02_reference_facts.py --select-run <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from common import USER_AGENT
from paths import QUESTIONS_P2, REFERENCE_DIR, SELECT_DIR

QLEVER = "https://qlever.dev/api/wikidata"
T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latest(parent):
    runs = sorted(p for p in parent.iterdir() if p.is_dir())
    if not runs:
        sys.exit(f"no runs in {parent}")
    return runs[-1]


def sparql(query):
    for attempt in range(6):
        r = requests.post(QLEVER, data={"query": query}, timeout=180,
                          headers={"Accept": "text/tab-separated-values", "User-Agent": USER_AGENT})
        if r.status_code == 200:
            df = pd.read_csv(io.StringIO(r.content.decode("utf-8")), sep="\t", dtype=str, keep_default_na=False)
            df.columns = [c.lstrip("?") for c in df.columns]
            return df.apply(lambda c: c.str.replace(r"^<http://www.wikidata.org/entity/(Q\d+)>$", r"\1", regex=True)
                            .str.replace(r'^"(.*)"(@en)?$', r"\1", regex=True).str.replace(r"@en$", "", regex=True))
        wait = 10 * 2 ** attempt
        say(f"  QLever {r.status_code}; retry in {wait}s")
        time.sleep(wait)
    sys.exit("QLever kept failing")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select-run", type=Path, default=None, help="step-1 run folder (default: latest)")
    ap.add_argument("--out-dir", type=Path, default=REFERENCE_DIR)
    a = ap.parse_args()
    sel = a.select_run or latest(SELECT_DIR)
    say(f"ARGS {vars(a)}; step-1 run {sel.name}")
    T = pd.read_csv(sel / "targets.tsv", sep="\t")
    Q = pd.read_csv(QUESTIONS_P2, sep="\t", keep_default_na=False).drop_duplicates("question_id")
    props = {p: q for q, ps in zip(Q["question_id"], Q["reference"]) for p in ps.split(",") if p}
    say(f"  {len(T)} targets; properties: " + ", ".join(f"{p} ({q})" for p, q in props.items()))

    vals = " ".join(f"wd:{q}" for q in T["qid"])
    rows = []
    for p, q in props.items():
        query = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> "
                 "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
                 f"SELECT ?item ?v ?vl WHERE {{ VALUES ?item {{ {vals} }} ?item wdt:{p} ?v . "
                 '?v rdfs:label ?vl FILTER(LANG(?vl)="en") }')
        d = sparql(query)
        say(f"  {p:<5} {q:<12} {len(d):>5} values for {d['item'].nunique() if len(d) else 0} targets")
        rows.append(d.assign(property=p, question_id=q))
        if p == "P19":   # the places that contain the birthplace (a hospital is in a town, in a region, in a country)
            for path, tag in (("wdt:P19/wdt:P131+", "P19/P131+"), ("wdt:P19/wdt:P17", "P19/P17")):
                query = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> "
                         "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
                         f"SELECT ?item ?v ?vl WHERE {{ VALUES ?item {{ {vals} }} ?item {path} ?v . "
                         '?v rdfs:label ?vl FILTER(LANG(?vl)="en") }')
                d = sparql(query)
                say(f"  {tag:<10} {'containing places':<12} {len(d):>5} values")
                rows.append(d.assign(property=tag, question_id=q))
    R = pd.concat(rows, ignore_index=True).rename(columns={"item": "qid", "v": "value_qid", "vl": "value"})
    R = R.merge(T[["qid", "label", "field", "split"]], on="qid").drop_duplicates()
    R = R[["qid", "label", "field", "split", "question_id", "property", "value_qid", "value"]]

    cov = (R.groupby(["question_id", "field"])["qid"].nunique().unstack(fill_value=0)
           .reindex(index=list(dict.fromkeys(props.values())), fill_value=0)
           / T.groupby("field").size()).round(2)
    say("COVERAGE: share of targets with at least one value, per question x field")
    for line in cov.to_string().splitlines():
        say("    " + line)
    say("  examples: " + "; ".join(
        f"{lab}: " + ", ".join(R[(R['label'] == lab) & (R['question_id'] == q)]['value'].head(2))
        for lab in T.sample(3, random_state=1)["label"] for q in ("birthplace", "award")))

    out = a.out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(R)}"
    out.mkdir(parents=True, exist_ok=False)
    R.to_csv(out / "reference.tsv", sep="\t", index=False)
    cov.to_csv(out / "coverage.tsv", sep="\t")
    say(f"WROTE {out}: reference.tsv ({len(R):,} rows), coverage.tsv")
    (out / "report.txt").write_text("\n".join(LOG) + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "script": "pipeline/02_reference_facts.py", "args": {k: str(v) for k, v in vars(a).items()},
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {"select_run": sel.name, "targets.tsv": sha256(sel / "targets.tsv"), "questions": sha256(QUESTIONS_P2)},
        "outputs": {f: sha256(out / f) for f in ("reference.tsv", "coverage.tsv")}}, indent=1))


if __name__ == "__main__":
    main()
