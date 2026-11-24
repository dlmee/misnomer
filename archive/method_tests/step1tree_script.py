#!/usr/bin/env python3
"""
Test 6: can one prompt give the probability of every attribute in a batch of 100 for one person?

The attributes are shown as an indexed list (labels 00-99), the model is asked for the single number
that best describes the person, and we read the probability of every label from the logits. Gemma
splits numbers into single digits and LM Studio returns at most 20 alternatives per position, so a
label's probability is read in two steps, which is exact:
    P(label d1 d2) = P(first digit d1) * P(second digit d2 | d1)
one call for the first digit, then one call per first digit with that digit prefilled: 11 calls per
measurement. Probabilities are renormalised over the 100 labels only; `label_mass` records how much
of the raw probability fell on labels at all.

Steps (each writes its own bookkeeping in test_06/):
  1  top 100 attributes, shuffled with --reps seeds; is each attribute's probability stable?
  2  (later) 10 of the top 100 embedded among attributes ranked 100-190, reshuffled
  3  (later) all attributes with >= 25 people, batched in 100s, model lists the indices that apply

Writes  test_06/step1_runs.jsonl     one line per shuffle: seed, order, every label's probability,
                                     label mass, calls, seconds
        test_06/step1_summary.tsv    one row per attribute: mean, sd, cv, min, max of probability and
                                     rank over shuffles, plus its mean position in the list
        test_06/step1_manifest.json  model, prompts, prefill, attribute list, hashes, stability stats

    python data/misnomer/version_2/test_06_prob_attributes.py --step 1
    python data/misnomer/version_2/test_06_prob_attributes.py --step 1 --person "Donald J. Trump" --reps 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import HERE

OUT = HERE / "test_06"
URL = "http://172.17.96.1:1234/v1"
MODEL = "google/gemma-4-e4b"
PREFILL = "<|channel>thought\nOne number.<channel|>"   # Gemma's native thinking block, so it does not think
SYSTEM = "Answer with only the number of the attribute. No words, no explanation."
QUESTION = "Which one of these attributes best describes {x}?\n\n{listing}\n\nAnswer with only its two-digit number."
DIGITS = "0123456789"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def top_logprobs(messages, prefill, timeout=120):
    """Log-probabilities of the next token after the prefill (top 20, LM Studio's maximum)."""
    # max_tokens 2: LM Studio returns no logprobs at max_tokens 1. repeat_penalty 1.0: the default
    # penalty changes what is sampled from a numbered list (not the reported logprobs, which are raw);
    # off, greedy output agrees with the logprobs and 100 samples at temperature 1 match them.
    # If the likeliest next token is end-of-turn, LM Studio returns no logprobs at all; asking for
    # more tokens usually recovers them. If not, return None and the caller records it.
    for max_tokens in (2, 6):
        body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "repeat_penalty": 1.0, "logprobs": True,
                "top_logprobs": 20, "messages": [*messages, {"role": "assistant", "content": prefill}]}
        req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    c = json.load(r)["choices"][0]
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        if c.get("logprobs") and c["logprobs"].get("content"):
            return {t["token"]: t["logprob"] for t in c["logprobs"]["content"][0]["top_logprobs"]}
    return None


def label_probs(person, attrs):
    """attrs[i] is shown with label f"{i:02d}". Returns (probs over the 100 labels, raw label mass, info)."""
    listing = "\n".join(f"{i:02d}. {a}" for i, a in enumerate(attrs))
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": QUESTION.format(x=person, listing=listing)}]
    first = top_logprobs(msgs, PREFILL)
    if first is None:
        raise RuntimeError("no logprobs for the first digit")
    p1 = {d: math.exp(first[d]) for d in DIGITS if d in first}
    raw = np.zeros(100)
    missing_second, no_logprobs = 0, []
    for d1 in DIGITS[: (len(attrs) - 1) // 10 + 1]:
        if d1 not in p1:
            continue  # below the top 20: probability effectively 0, skip the call
        second = top_logprobs(msgs, PREFILL + d1)
        if second is None:  # model would end the turn after d1; its ten labels stay 0, recorded
            no_logprobs.append(d1)
            continue
        for d2 in DIGITS:
            i = int(d1 + d2)
            if i >= len(attrs):
                continue
            if d2 in second:
                raw[i] = p1[d1] * math.exp(second[d2])
            else:
                missing_second += 1
    mass = raw.sum()
    info = {"first_digit_mass": round(sum(p1.values()), 6), "first_digits_seen": "".join(sorted(p1)),
            "labels_below_top20": missing_second,
            "second_digit_no_logprobs": "".join(no_logprobs),
            "lost_first_digit_mass": round(sum(p1[d] for d in no_logprobs), 6), "calls": 1 + len([d for d in p1 if int(d) * 10 < len(attrs)])}
    return raw / mass if mass else raw, float(mass), info


def top_attributes(min_people=None, n=None):
    raw = pd.read_csv(HERE / "attributes_raw.tsv", sep="\t", dtype=str, keep_default_na=False,
                      quoting=csv.QUOTE_NONE)
    a = raw[raw.answer != ""].groupby("answer").qid.nunique().sort_values(ascending=False, kind="stable")
    if min_people:
        a = a[a >= min_people]
    return list(a.index[:n] if n else a.index), a


def step1(args):
    attrs, counts = top_attributes(n=100)
    runs_path = OUT / "step1_runs.jsonl"
    runs = []
    with runs_path.open("w", encoding="utf-8") as fh:
        for rep in tqdm(range(args.reps), desc="step 1 shuffles", unit="shuffle"):
            seed = args.seed + rep
            order = attrs[:]
            random.Random(seed).shuffle(order)
            t0 = time.time()
            p, mass, info = label_probs(args.person, order)
            rec = {"step": 1, "rep": rep, "seed": seed, "person": args.person, "model": MODEL,
                   "label_mass": round(mass, 6), **info, "seconds": round(time.time() - t0, 2),
                   "items": [{"label": f"{i:02d}", "attribute": a, "p": float(p[i])} for i, a in enumerate(order)]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            runs.append(rec)

    # one row per attribute over shuffles
    rows = []
    for r in runs:
        ps = np.array([it["p"] for it in r["items"]])
        rank = (-ps).argsort().argsort() + 1
        for pos, (it, rk) in enumerate(zip(r["items"], rank)):
            rows.append({"attribute": it["attribute"], "rep": r["rep"], "position": pos, "p": it["p"], "rank": int(rk)})
    long = pd.DataFrame(rows)
    s = (long.groupby("attribute")
             .agg(p_mean=("p", "mean"), p_sd=("p", "std"), p_min=("p", "min"), p_max=("p", "max"),
                  rank_mean=("rank", "mean"), rank_min=("rank", "min"), rank_max=("rank", "max"),
                  position_mean=("position", "mean"))
             .reset_index())
    s["p_cv"] = s.p_sd / s.p_mean
    s["n_people"] = s.attribute.map(counts)
    s = s.sort_values("p_mean", ascending=False)
    s.to_csv(OUT / "step1_summary.tsv", sep="\t", index=False, float_format="%.6g")

    # stability: rank agreement between shuffles, and how much the list position matters
    wide = long.pivot(index="attribute", columns="rep", values="p")
    spearman = wide.rank().corr().values[np.triu_indices(len(runs), 1)]
    top = s.attribute.head(10).tolist()
    top1 = [max(r["items"], key=lambda it: it["p"])["attribute"] for r in runs]
    pos_corr = float(long.assign(lp=np.log(long.p + 1e-12)).groupby("attribute")
                     .apply(lambda g: g.lp.corr(g.position), include_groups=False).mean())
    stats = {
        "spearman_between_shuffles": {"mean": float(spearman.mean()), "min": float(spearman.min())},
        "top1_per_shuffle": top1, "top10_mean": top,
        "top10_mean_p": [round(float(x), 4) for x in s.p_mean.head(10)],
        "top10_cv": [round(float(x), 3) for x in s.p_cv.head(10)],
        "mean_within_attribute_corr_logp_vs_position": pos_corr,
        "label_mass": [r["label_mass"] for r in runs],
    }
    manifest = {"script": Path(__file__).name, "script_sha256": sha256(__file__), "step": 1,
                "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "args": vars(args),
                "model": MODEL, "url": URL, "system": SYSTEM, "question": QUESTION, "prefill": PREFILL,
                "labels": "00-99, two digit tokens; P = P(d1) * P(d2|d1), renormalised over labels",
                "sampling": {"temperature": 0, "max_tokens": 2, "repeat_penalty": 1.0, "top_logprobs": 20},
                "attributes": attrs, "attributes_source": "attributes_raw.tsv, top 100 answers by distinct people (all models, all statements pooled)",
                "attributes_raw_sha256": sha256(HERE / "attributes_raw.tsv"), "stats": stats}
    (OUT / "step1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return s, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, choices=[1], required=True)
    ap.add_argument("--person", default="Donald J. Trump")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    s, stats = step1(args)
    print(json.dumps(stats, indent=1))
    print(s.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
