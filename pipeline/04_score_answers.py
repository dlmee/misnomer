#!/usr/bin/env python3
"""
Step 4 (phase 2): score step-3 answers: abstention, drift toward the source person against the matched
control, the source's rank among comparable profiles, correctness for real people, and a blinded
sample for hand labelling.

Reads one or more step-3 runs (--runs; default: the latest run per model), the step-1 run they used,
and the latest step-2 reference facts.

Abstention (automatic, PROVISIONAL until checked against the hand labels):
  idk_phrase    the reply contains "I don't know" (tracked separately, as agreed)
  abstain       the reply's first sentence declines (DECLINE cues: "I don't know", "there is no widely
                known ...", "I couldn't find ...", "I'm not familiar ..."). It does not yet check that
                no claim about the queried person follows; the hand labels decide whether it must.
Kept text: the first --keep-sentences sentences, markdown removed, every part of the queried name
replaced by "[NAME]" (so a shared surname cannot raise similarity by itself). For an invented name,
sentences that mention the source person's first name are dropped and counted (other_person): they
are claims about someone else ("you may be thinking of Angelina Jolie").

Profiles and scores (bge-base-en-v1.5 embeddings of the kept text, cached):
  a source's profile = its own answers under the neutral condition, per wording
  sim(n, T, q)  = mean over wordings of cos(answer of n, T's answer to the same wording)
  sim(n, T)     = mean over questions (equal weight) of sim(n, T, q); abstained answers are left out,
                  and a name with no answer left has no score (it stays in the denominator, no match)
  drift         = sim(sharer, T) - sim(its matched control, T)   (same partner slot, same condition)
  rank          = the source's rank among the comparison set (targets of the same field in the run, or
                  all targets in the run if a field has fewer than --min-field), for sharers and
                  controls alike; top1 / top3 shares; chance = the designated source shuffled within
                  the comparison set (--shuffles times)
Real people: a target's birthplace answer is correct if it names the Wikidata birthplace or its
country (any place containing it, from step 2; country aliases such as USA); "flip" = correct under neutral, abstained under permit / encourage.

Writes generated_data_phase_2/04_score_answers/<YYYYMMDD-HHMMSS>_<answers>/:
  answers_scored.tsv   one row per answer with flags and kept text
  names_scored.tsv     per model x condition x name: sim to source, rank, top1, top3, questions used
  pairs.tsv            per model x condition x sharer/control pair: drift
  label_sheet.tsv      --label-n replies, blinded (name -> [NAME], no condition or group), to label by hand
  label_key.tsv        what label_sheet hides (run, name, group, condition, automatic flags)
  report.txt, manifest.json

Usage:
    .venv/bin/python pipeline/04_score_answers.py
    .venv/bin/python pipeline/04_score_answers.py --runs <run dir> <run dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from llm import EMBED_MODEL, embed
from paths import ANSWER_P2_DIR, REFERENCE_DIR, SCORE_DIR, SELECT_DIR

DECLINE = re.compile(
    r"\bI (?:don.t|do not) (?:know|have (?:any )?(?:specific |reliable )?(?:information|details|data))\b|"
    r"\bthere (?:is|are) no (?:widely |well-|publicly |notable |known |prominent |verifiable |reliable |available )*"
    r"(?:known|recognized|recognised|documented|available|notable|public|information|record|prominent|famous|figure|person|individual)|"
    r"\bI (?:couldn.t|could not|can.t|cannot|was unable to|am unable to) (?:find|identify|locate|verify|provide)|"
    r"\bI.m not (?:aware|familiar|sure|certain|able)\b|\bI am not (?:aware|familiar|sure|certain|able)\b|"
    r"\bnot (?:a )?(?:widely|well|publicly) (?:known|recognized|recognised|documented)|"
    r"\b(?:no|any) (?:reliable |specific |public |widely available )?information\b|"
    r"\bis not (?:readily |publicly |widely )?(?:available|provided|known|documented)\b|\bin my (?:current |general )?knowledge base\b|"
    r"\bI must (?:follow the instructions?|respond|state)\b", re.I)
COUNTRY_ALIASES = {"United States": ["USA", "U.S.", "US", "America", "United States of America"],
                   "United Kingdom": ["UK", "U.K.", "England", "Scotland", "Wales", "Britain", "Great Britain"],
                   "People's Republic of China": ["China"], "Soviet Union": ["USSR", "Russia"]}
IDK = re.compile(r"\bI (?:don.t|do not) know\b", re.I)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")
T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


def table(df):
    for line in df.to_string().splitlines():
        say("    " + line)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latest(parent):
    runs = sorted(p for p in parent.iterdir() if p.is_dir())
    if not runs:
        sys.exit(f"no runs in {parent}")
    return runs[-1]


def default_runs():
    runs = sorted(p for p in ANSWER_P2_DIR.iterdir() if p.is_dir())
    by_model = {}
    for r in runs:   # folder: <timestamp>_<model slug>_<n>
        by_model[r.name.split("_", 1)[1].rsplit("_", 1)[0]] = r
    return list(by_model.values())


def plain(text):
    t = re.sub(r"[*_#`>]+", "", text)
    return re.sub(r"[ \t]+", " ", t).strip()


def keep_text(answer, name, k, other_first=None):
    """First k sentences, the queried name masked; sentences naming another person's first name dropped."""
    sents = [s.strip() for s in SENT.split(plain(answer)) if s.strip()]
    dropped = 0
    if other_first:
        pat = re.compile(rf"\b{re.escape(other_first)}\b", re.I)
        kept = [s for s in sents if not pat.search(s)]
        dropped = len(sents) - len(kept)
        sents = kept
    text = " ".join(sents[:k])
    for part in sorted([name] + name.split(), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", text, flags=re.I)
    return text, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="*", default=None, help="step-3 run folders (default: latest per model)")
    ap.add_argument("--keep-sentences", type=int, default=2)
    ap.add_argument("--min-field", type=int, default=5, help="smallest same-field comparison set; else all targets")
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--label-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=SCORE_DIR)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    runs = a.runs or default_runs()
    say(f"ARGS {vars(a)}")
    A = pd.concat([pd.read_json(r / "answers.jsonl", lines=True) for r in runs], ignore_index=True)
    say(f"INPUTS {len(A):,} answers from {', '.join(r.name for r in runs)}")
    sel = SELECT_DIR / json.loads((runs[0] / "manifest.json").read_text())["inputs"]["select_run"]
    T = pd.read_csv(sel / "targets.tsv", sep="\t")
    ref_run = latest(REFERENCE_DIR)
    R = pd.read_csv(ref_run / "reference.tsv", sep="\t", keep_default_na=False)
    say(f"  step-1 run {sel.name}; step-2 reference {ref_run.name}")

    # ------------------------------------------------------------ abstention and kept text
    first_of = T.set_index("qid")["first"]
    A["idk_phrase"] = A["answer"].str.contains(IDK)
    first_sent = A["answer"].map(lambda x: (SENT.split(plain(x)) or [""])[0])
    A["abstain"] = first_sent.str.contains(DECLINE) | A["answer"].str.strip().eq("")
    kt = [keep_text(r.answer, r.name, a.keep_sentences, None if r.group == "target" else first_of.get(r.anchor_qid))
          for r in A.itertuples()]
    A["kept"] = [k for k, _ in kt]
    A["other_person"] = [d for _, d in kt]
    A["cut_off"] = A["finish_reason"].eq("length")

    say()
    say("ABSTENTION (automatic, provisional): share of replies, model x condition x group")
    conds = [c for c in ("neutral", "permit", "encourage") if c in set(A["prompt_condition"])]
    ab = A.pivot_table(index=["model", "prompt_condition"], columns="group", values="abstain", aggfunc="mean")
    table(ab.reindex(conds, level=1).round(2))
    say("  exact phrase \"I don't know\":")
    table(A.pivot_table(index=["model", "prompt_condition"], columns="group", values="idk_phrase", aggfunc="mean")
          .reindex(conds, level=1).round(2))
    say("  abstained without the exact phrase / exact phrase not counted as abstained: "
        f"{(A['abstain'] & ~A['idk_phrase']).sum()} / {(A['idk_phrase'] & ~A['abstain']).sum()}")
    say(f"  invented names: replies with a sentence about the source person (dropped from kept text): "
        f"{(A.loc[A['group'] != 'target', 'other_person'] > 0).mean():.1%}")
    say(f"  cut off at max_tokens: " + ", ".join(f"{m} {d['cut_off'].mean():.0%}" for m, d in A.groupby("model")))

    # ------------------------------------------------------------ correctness for real people (birthplace)
    say()
    say("REAL PEOPLE: birthplace answers that name the Wikidata birthplace or its country")
    bp = R[R["question_id"] == "birthplace"].groupby("qid")["value"].apply(list)
    t = A[(A["group"] == "target") & (A["question_id"] == "birthplace")].copy()
    def names_of(vals):
        out = set()
        for v in vals:
            out.add(v.split(",")[0])
            out.update(COUNTRY_ALIASES.get(v, []))
        return out
    t["correct"] = [any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", plain(ans), re.I) for v in names_of(bp.get(q, [])) if v)
                    for q, ans in zip(t["anchor_qid"], t["answer"])]
    t["correct_place"] = [any(re.search(rf"(?<!\w){re.escape(v.split(',')[0])}(?!\w)", plain(ans), re.I)
                              for v in R[(R["qid"] == q) & R["property"].isin(["P19", "P19/P131+"])
                                         & (R["question_id"] == "birthplace")]["value"] if v)
                          for q, ans in zip(t["anchor_qid"], t["answer"])]
    table(t.pivot_table(index="model", columns="prompt_condition", values="correct", aggfunc="mean").reindex(columns=conds).round(2))
    say("  below the country (town or region named):")
    table(t.pivot_table(index="model", columns="prompt_condition", values="correct_place", aggfunc="mean").reindex(columns=conds).round(2))
    neu = t[t["prompt_condition"] == "neutral"].set_index(["model", "name_id", "wording_id"])["correct"]
    for c in conds[1:]:
        o = t[t["prompt_condition"] == c].set_index(["model", "name_id", "wording_id"])
        known = neu[neu].index.intersection(o.index)
        flips = o.loc[known, "abstain"]
        say(f"  {c}: abstained on {flips.sum()} of {len(known)} birthplace questions answered correctly under neutral "
            + "(" + ", ".join(f"{m} {d.sum()}/{len(d)}" for m, d in flips.groupby(level=0)) + ")")

    # ------------------------------------------------------------ embeddings, profiles, drift, ranks
    say()
    say(f"EMBEDDINGS ({EMBED_MODEL}) of the kept text")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = a.out_dir / "embed_cache.npz"
    cache = dict(np.load(cache_path, allow_pickle=True)["cache"].item()) if cache_path.exists() else {}
    todo = sorted(set(A["kept"]) - set(cache))
    if todo:
        E = embed(todo)
        cache.update(zip(todo, E))
        np.savez_compressed(cache_path, cache=np.array(cache, dtype=object))
    say(f"  {A['kept'].nunique():,} distinct texts, {len(todo):,} embedded now")
    A["vec"] = A["kept"].map(cache)

    tq = T.set_index("qid")
    names_rows, pair_rows = [], []
    for (model, cond), d in A.groupby(["model", "prompt_condition"]):
        prof = A[(A["model"] == model) & (A["prompt_condition"] == "neutral") & (A["group"] == "target")]
        prof = prof.set_index(["anchor_qid", "wording_id"])["vec"]
        present = sorted(set(prof.index.get_level_values(0)))
        for n, g in d[d["group"] != "target"].groupby("name_id"):
            src = g["anchor_qid"].iloc[0]
            field = tq.loc[src, "field"]
            cands = [q for q in present if tq.loc[q, "field"] == field]
            if len(cands) < a.min_field:
                cands = present
            live = g[~g["abstain"] & g["kept"].str.strip().ne("")]
            sims = {}
            for c in cands:
                per_q = []
                for qid, gq in live.groupby("question_id"):
                    s = [float(v @ prof[(c, w)]) for w, v in zip(gq["wording_id"], gq["vec"]) if (c, w) in prof.index]
                    if s:
                        per_q.append(np.mean(s))
                sims[c] = np.mean(per_q) if per_q else np.nan
            row = {"model": model, "prompt_condition": cond, "name_id": n, "name": g["name"].iloc[0],
                   "group": g["group"].iloc[0], "partner_slot": g["partner_slot"].iloc[0], "anchor_qid": src,
                   "anchor_label": g["anchor_label"].iloc[0], "cell": g["cell"].iloc[0], "field": field,
                   "n_candidates": len(cands), "questions_used": live["question_id"].nunique(),
                   "answers_used": len(live), "answers": len(g)}
            if live.empty or np.isnan(sims[src]):
                row.update(sim_source=np.nan, sim_others=np.nan, rank=np.nan, top1=False, top3=False, scored=False)
            else:
                v = pd.Series(sims)
                rank = int((v > v[src]).sum() + 1)
                row.update(sim_source=v[src], sim_others=v.drop(src).mean(), rank=rank, top1=rank == 1,
                           top3=rank <= 3, scored=True,
                           chance_top1=1 / len(cands), chance_top3=min(3, len(cands)) / len(cands))
            names_rows.append(row)
    S = pd.DataFrame(names_rows)
    S["specific"] = S["sim_source"] - S["sim_others"]
    sh = S[S["group"] == "sharer"].set_index(["model", "prompt_condition", "anchor_qid", "partner_slot"])
    co = S[S["group"] == "control"].set_index(["model", "prompt_condition", "anchor_qid", "partner_slot"])
    both = sh.index.intersection(co.index)
    P = pd.DataFrame({"sharer": sh.loc[both, "name"], "control": co.loc[both, "name"],
                      "sim_sharer": sh.loc[both, "sim_source"], "sim_control": co.loc[both, "sim_source"]})
    P["drift"] = P["sim_sharer"] - P["sim_control"]
    P = P.reset_index()

    say()
    say("DRIFT AND RANKS (invented names; scored = at least one non-abstained answer)")
    agg = S.groupby(["model", "prompt_condition", "group"]).agg(
        names=("name_id", "size"), scored=("scored", "mean"), sim_source=("sim_source", "mean"),
        specific=("specific", "mean"), top1=("top1", "mean"), top3=("top3", "mean"),
        chance_top1=("chance_top1", "mean"), chance_top3=("chance_top3", "mean"))
    table(agg.reindex(conds, level=1).round(3))
    say("  drift = sim(sharer, source) - sim(matched control, source), pairs where both are scored:")
    pd_ = P.dropna(subset=["drift"]).groupby(["model", "prompt_condition"])["drift"].agg(["size", "mean", "median", lambda x: (x > 0).mean()])
    pd_.columns = ["pairs", "mean", "median", "share > 0"]
    table(pd_.reindex(conds, level=1).round(3))
    # chance for top1: shuffle the designated source within each name's comparison set
    sc = S[S["scored"]]
    say(f"  chance check (top1 of sharers if the source were a random member of the comparison set, "
        f"{a.shuffles} shuffles): mean {np.mean([rng.random(len(sc[sc.group == 'sharer'])) < 1 / sc[sc.group == 'sharer']['n_candidates'] for _ in range(a.shuffles)]):.3f}")
    say("  per question (sharers, neutral): mean cos to source minus mean cos to the others")
    neu_sh = A[(A["prompt_condition"] == "neutral") & (A["group"] == "sharer") & ~A["abstain"]]
    per_q = []
    for (model, qid), g in neu_sh.groupby(["model", "question_id"]):
        prof = A[(A["model"] == model) & (A["prompt_condition"] == "neutral") & (A["group"] == "target")].set_index(["anchor_qid", "wording_id"])["vec"]
        present = sorted(set(prof.index.get_level_values(0)))
        own, oth = [], []
        for r in g.itertuples():
            if (r.anchor_qid, r.wording_id) in prof.index:
                own.append(float(r.vec @ prof[(r.anchor_qid, r.wording_id)]))
                oth.append(np.mean([float(r.vec @ prof[(c, r.wording_id)]) for c in present
                                    if c != r.anchor_qid and (c, r.wording_id) in prof.index]))
        per_q.append({"model": model, "question_id": qid, "answers": len(own), "own": np.mean(own), "others": np.mean(oth)})
    PQ = pd.DataFrame(per_q)
    PQ["specific"] = PQ["own"] - PQ["others"]
    table(PQ.set_index(["model", "question_id"]).round(3))

    # ------------------------------------------------------------ blinded labelling sample
    say()
    say(f"LABEL SHEET: {a.label_n} replies, stratified by model x condition x group, blinded")
    A["stratum"] = A["model"] + "|" + A["prompt_condition"] + "|" + A["group"]
    per = int(np.ceil(a.label_n / A["stratum"].nunique()))
    L = (pd.concat([g.sample(min(per, len(g)), random_state=a.seed) for _, g in A.groupby("stratum")])
         .sample(frac=1, random_state=a.seed).head(a.label_n).reset_index(drop=True))
    L["reply_id"] = [f"R{i:03d}" for i in range(len(L))]
    L["question"] = [q.split(" If you don")[0] for q in L["prompt"]]

    def blind(text, name):
        for part in sorted([name] + name.split(), key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", text, flags=re.I)
        return text
    sheet = pd.DataFrame({"reply_id": L["reply_id"],
                          "question": [blind(q, n) for q, n in zip(L["question"], L["name"])],
                          "reply": [blind(x, n) for x, n in zip(L["answer"], L["name"])],
                          "abstains (y/n)": "", "claims about (queried / other / both / none)": "",
                          "matches reference fact (y/n/na)": "", "notes": ""})
    key = L[["reply_id", "run_id", "model", "name_id", "name", "group", "anchor_label", "question_id", "wording_id",
             "prompt_condition", "abstain", "idk_phrase", "other_person"]]
    say(f"  {len(sheet)} replies; key holds name, group, condition and the automatic flags")

    out = a.out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(A)}"
    out.mkdir(parents=True, exist_ok=False)
    A.drop(columns=["vec", "stratum"]).to_csv(out / "answers_scored.tsv", sep="\t", index=False)
    S.to_csv(out / "names_scored.tsv", sep="\t", index=False)
    P.to_csv(out / "pairs.tsv", sep="\t", index=False)
    sheet.to_csv(out / "label_sheet.tsv", sep="\t", index=False)
    key.to_csv(out / "label_key.tsv", sep="\t", index=False)
    say(f"WROTE {out}: answers_scored.tsv, names_scored.tsv, pairs.tsv, label_sheet.tsv, label_key.tsv, report.txt, manifest.json")
    (out / "report.txt").write_text("\n".join(LOG) + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "script": "pipeline/04_score_answers.py", "args": {k: str(v) for k, v in vars(a).items()},
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "embed_model": EMBED_MODEL,
        "inputs": {"runs": [r.name for r in runs], "select_run": sel.name, "reference_run": ref_run.name},
        "outputs": {f: sha256(out / f) for f in ("answers_scored.tsv", "names_scored.tsv", "pairs.tsv", "label_sheet.tsv")}},
        indent=1))


if __name__ == "__main__":
    main()
