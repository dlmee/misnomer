#!/usr/bin/env python3
"""
Step 5: mine candidate attributes for every person in the graph (targets and entourage members)
from a local model served by LM Studio. Implements true_methodology.md section 7.1; that file is
the specification, this script is the only place the rules run.

This collects the attribute vocabulary only. Attributing attributes to each person is a later,
separate step.

For each person, each statement and each round, the model fills in the blank. Each statement is one
conversation per person: later rounds see the whole chat so far and are asked for another,
different answer, so the model has to dig deeper. Answers are then counted over the whole run: a descriptor is kept only if it was given
for at least --min-people different people, which rejects one-off sentences without a length rule.

Reads   nodes.tsv, mononym_nodes.tsv (from 04_graph.py)
Writes  attributes_raw.tsv       one row per call (appended; the run resumes where it stopped)
        attributes_vocab.tsv     statement, answer, n_answers, n_people; sorted by n_people desc
        attributes_kept.tsv      raw rows whose answer is in the vocabulary at --min-people
        attributes_abstain.tsv   abstention rate per model x statement x Wikipedia x fame bucket
        attributes_manifest.json arguments, prompts, hashes, counts (attributes_summary_manifest.json
                                 for --summarize-only, so the mining record is kept)

All --models run at the same time (one progress bar each) into one raw file. Thinking models get
their native thinking block prefilled with a short thought (--thought), so they answer at once.

Free (local models), needs LM Studio running with the models loaded.

    python pipeline/05_mine_attributes.py --name "Donald Trump"      # one-person test, prints only
    python pipeline/05_mine_attributes.py --limit 50                 # first 50 people, all models
    python pipeline/05_mine_attributes.py                            # everyone, all three models
    python pipeline/05_mine_attributes.py --models qwen3.5-9b --workers 2
    python pipeline/05_mine_attributes.py --summarize-only           # recount vocab/kept
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from paths import ATTRIBUTES_DIR, DOCS_DIR, GRAPH_DIR, PIPELINE_DIR

SYSTEM = ("Only fill in the blank with no extra thought or explanation. Answer in one to three words. "
          "If you don't know the person then return nothing.")
STATEMENTS = {
    "is": "{x} is _.",
    "known_for": "{x} is known for being _.",
    "personality": "{x}'s personality is often described as _.",
    "reputation": "Most people think {x} is _.",
}
RAW = ATTRIBUTES_DIR / "attributes_raw.tsv"
RAW_COLS = ["qid", "name", "model", "statement", "round", "answer", "abstained", "raw", "seconds"]
MODELS = ["olmo-2-0425-1b-instruct", "google/gemma-4-e4b", "qwen3.5-9b"]
THOUGHT = "One to three words."
# Native thinking block per model family, prefilled as the start of the reply. None = not a thinking model.
PREFILL = {"qwen": "<think>{t}</think>", "gemma-4": "<|channel>thought\n{t}<channel|>", "olmo": None}
ABSTAIN = {"nothing", "none", "unknown", "n/a", "na", "no", "not known", "i don't know"}


def prefill_for(model, thought):
    for key, tpl in PREFILL.items():
        if key in model.casefold():
            return tpl.format(t=thought) if tpl else None
    raise SystemExit(f"no prefill rule for {model}: add its family to PREFILL")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- model call

def ask(url, model, messages, temp, max_tokens, prefill=None, timeout=120):
    """One chat completion. A prefill is sent as a trailing assistant message, which LM Studio continues."""
    if prefill:
        messages = [*messages, {"role": "assistant", "content": prefill}]
    body = {"model": model, "temperature": temp, "max_tokens": max_tokens, "messages": messages}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


AGAIN = "Another one, different from before. "


def turn(statement, x, r):
    """User message for round r. Round 0 is the bare statement; later rounds ask for another one."""
    s = STATEMENTS[statement].format(x=x)
    return s if r == 0 else AGAIN + s


_THINK = re.compile(r"<think>.*?(</think>|$)|<\|channel\>.*?(<channel\|>|$)|</think>|<channel\|>", re.S)
_LEAD = re.compile(r"^(answer\s*:\s*|a |an |the )+")


def normalize(raw, statement, x):
    """Raw model text -> (descriptor that gets counted, abstained). Lower case, first line only, no
    echo of the statement, no leading article, no surrounding punctuation. "nothing", "unknown" etc.
    are abstentions: no descriptor, flagged."""
    a = _THINK.sub("", raw).strip().split("\n")[0].casefold()
    stem = STATEMENTS[statement].format(x=x).casefold().split("_")[0].strip()  # e.g. "donald trump is"
    if a.startswith(stem):
        a = a[len(stem):]
    a = a.strip(" \t\"'“”‘’.,;:!*_-()[]")
    a = _LEAD.sub("", a).strip(" \t\"'“”‘’.,;:!*_-")
    a = re.sub(r"\s+", " ", a)
    if a in ABSTAIN:
        return "", True
    if a.startswith(("already", "another")) or a in set(x.casefold().split()) | {x.casefold(), "a", "an", "the"}:
        return "", False  # echo of the follow-up line, the name, or a bare article counts as no answer
    return a, False


def mine_person(args, model, qid, name, write):
    """All statements x rounds for one person and model. Each statement is one conversation: every
    round sees the full chat so far (its own earlier answers as assistant turns, without the
    prefilled thought)."""
    pre = prefill_for(model, args.thought)
    for st in STATEMENTS:
        msgs = [{"role": "system", "content": SYSTEM}]
        for r in range(args.rounds):
            t0 = time.time()
            msgs.append({"role": "user", "content": turn(st, name, r)})
            raw = ask(args.url, model, msgs, args.temp, args.max_tokens, pre)
            msgs.append({"role": "assistant", "content": _THINK.sub("", raw).strip()})
            ans, abst = normalize(raw, st, name)
            write({"qid": qid, "name": name, "model": model, "statement": st, "round": r,
                   "answer": ans, "abstained": int(abst), "raw": raw.replace("\t", " ").replace("\n", "\\n"),
                   "seconds": round(time.time() - t0, 3)})


# ---------------------------------------------------------------- summary

def summarize(args):
    raw = pd.read_csv(RAW, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    a = raw[raw.answer != ""]
    vocab = (a.groupby(["statement", "answer"])
              .agg(n_answers=("qid", "size"), n_people=("qid", "nunique"), n_models=("model", "nunique"))
              .reset_index().sort_values(["n_people", "n_answers"], ascending=False))
    vocab.to_csv(ATTRIBUTES_DIR / "attributes_vocab.tsv", sep="\t", index=False)
    keep = vocab[vocab.n_people >= args.min_people][["statement", "answer"]]
    kept = a.merge(keep, on=["statement", "answer"])
    kept.to_csv(ATTRIBUTES_DIR / "attributes_kept.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")
    abstention_table(raw)
    return raw, vocab, kept


def abstention_table(raw):
    """attributes_abstain.tsv: for each model x statement x Wikipedia x fame bucket on that Wikipedia,
    how often the model abstained ("nothing", "unknown", ...) or gave no usable answer. Bucket 0 = no
    article on that Wikipedia. Every person appears once per Wikipedia, so rows for one Wikipedia
    partition all people; compare buckets within a Wikipedia, not across them."""
    from common import BUCKET_NAMES, WIKIS
    cols = [f"bucket_{w}" for w in WIKIS]
    nodes = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", usecols=["qid", "roles", *cols])
                       for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid")
    r = raw.assign(abst=raw.abstained == "1", empty=(raw.answer == "") & (raw.abstained != "1"))
    r = r.merge(nodes, on="qid", how="left")
    long = r.melt(id_vars=["qid", "model", "statement", "abst", "empty"], value_vars=cols,
                  var_name="wiki", value_name="bucket")
    long["wiki"] = long.wiki.str.removeprefix("bucket_")
    t = (long.groupby(["model", "statement", "wiki", "bucket"])
             .agg(n_people=("qid", "nunique"), n_answers=("abst", "size"),
                  abstain_rate=("abst", "mean"), empty_rate=("empty", "mean"))
             .reset_index())
    t["bucket_name"] = t.bucket.map(lambda b: BUCKET_NAMES.get(int(b), "no article") if b else "no article")
    t[["abstain_rate", "empty_rate"]] = t[["abstain_rate", "empty_rate"]].round(4)
    t.to_csv(ATTRIBUTES_DIR / "attributes_abstain.tsv", sep="\t", index=False)
    return t


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://172.17.96.1:1234/v1", help="LM Studio OpenAI-compatible base URL")
    ap.add_argument("--models", nargs="+", default=MODELS, help="run together, one progress bar each")
    ap.add_argument("--thought", default=THOUGHT, help="text inside the prefilled thinking block")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=16, help="hard cap per answer")
    ap.add_argument("--workers", type=int, default=1, help="people in parallel per model (LM Studio must allow it)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N people (0 = all)")
    ap.add_argument("--min-people", type=int, default=3, help="keep a descriptor given for >= this many people")
    ap.add_argument("--name", help="test one name: print the answers, write nothing")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.name:
        for model in args.models:
            rows = []
            mine_person(args, model, "-", args.name, rows.append)
            print(f"\n# {model}")
            for st in STATEMENTS:
                print(f"  {st:12} " + " · ".join((r["answer"] or ("<abstain>" if r["abstained"] else "<empty>"))
                                                 for r in rows if r["statement"] == st))
        return

    t_start = time.time()
    if not args.summarize_only:
        people = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", usecols=["qid", "name"])
                            for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid")
        people = people[people.name.notna()].reset_index(drop=True)
        if args.limit:
            people = people.head(args.limit)

        # resume: a person is done for a model when all statements x rounds are present for it
        full = len(STATEMENTS) * args.rounds
        done = {m: set() for m in args.models}
        if RAW.exists():
            old = pd.read_csv(RAW, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
            per = old.groupby(["model", "qid"]).size()
            partial = set(per[per < full].index)
            for (m, q) in per[per >= full].index:
                if m in done:
                    done[m].add(q)
            if partial:  # drop half-finished (model, person) pairs so they are redone cleanly
                bad = pd.Series(list(zip(old.model, old.qid))).isin(partial).values
                old[~bad].to_csv(RAW, sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")
        todo = {m: people[~people.qid.isin(done[m])] for m in args.models}
        for m in args.models:
            print(f"{m}: {len(people)} people, {len(people) - len(todo[m])} already done, {len(todo[m])} to go "
                  f"({len(todo[m]) * full} calls)")

        new_file = not RAW.exists()
        fh = RAW.open("a", newline="", encoding="utf-8")
        w = csv.DictWriter(fh, RAW_COLS, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        if new_file:
            w.writeheader()
        lock = threading.Lock()

        def run(model, qid, name):
            buf = []
            mine_person(args, model, qid, name, buf.append)
            with lock:  # a person's rows are written together, so a crash never leaves half a person
                w.writerows(buf)
                fh.flush()

        def run_model(i, model):
            bar = tqdm(total=len(todo[model]), desc=f"{model:26}", unit="person", position=i, leave=True)
            with ThreadPoolExecutor(max(1, args.workers)) as ex:
                futs = [ex.submit(run, model, q, n) for q, n in zip(todo[model].qid, todo[model].name)]
                for f in as_completed(futs):
                    f.result()
                    bar.update()
            bar.close()

        with ThreadPoolExecutor(len(args.models)) as ex:  # all models at the same time
            for f in [ex.submit(run_model, i, m) for i, m in enumerate(args.models)]:
                f.result()
        fh.close()
        print()

    raw, vocab, kept = summarize(args)
    manifest = {
        "script": "05_mine_attributes.py", "script_sha256": sha256(__file__),
        "common_sha256": sha256(PIPELINE_DIR / "common.py"), "methodology_sha256": sha256(DOCS_DIR / "true_methodology.md"),
        "nodes_sha256": {f: sha256(GRAPH_DIR / f) for f in ("nodes.tsv", "mononym_nodes.tsv")},
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "args": vars(args), "system_prompt": SYSTEM, "statements": STATEMENTS,
        "prefills": {m: prefill_for(m, args.thought) for m in args.models}, "abstain_words": sorted(ABSTAIN),
        "stacking": "one chat per person and statement; round 0 is the statement, round r>0 is AGAIN + statement, with all earlier rounds (raw answers, think blocks removed) as assistant turns",
        "followup_prefix": AGAIN,
        "counts": {"raw_rows": len(raw), "people": raw.qid.nunique(), "empty_answers": int((raw.answer == "").sum()),
                   "abstained": raw.groupby("model").abstained.apply(lambda c: int((c == "1").sum())).to_dict(),
                   "vocab": len(vocab), "vocab_kept": int((vocab.n_people >= args.min_people).sum()),
                   "kept_rows": len(kept), "by_model": raw.model.value_counts().to_dict()},
        "seconds": round(time.time() - t_start, 1),
    }
    # a summary-only pass must not overwrite the mining run's manifest
    out = "attributes_summary_manifest.json" if args.summarize_only else "attributes_manifest.json"
    (ATTRIBUTES_DIR / out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"vocab: {len(vocab)} distinct answers, {manifest['counts']['vocab_kept']} given for >= {args.min_people} people; "
          f"kept {len(kept)} of {len(raw)} rows. Top per statement:")
    for st in STATEMENTS:
        top = vocab[vocab.statement == st].head(8)
        print(f"  {st:12} " + ", ".join(f"{a} ({n})" for a, n in zip(top.answer, top.n_people)))


if __name__ == "__main__":
    main()
