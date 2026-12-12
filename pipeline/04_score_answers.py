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
                no claim about the queried person follows. Accepted as is: rates are a lower bound, and a
                missed decline embeds like other declines for sharer and control alike, so it pulls drift
                toward zero rather than inflating it.
Groups: target (the source under its own name), sharer (shares the source's surname), given_sharer (shares the
source's given name; Gus's stimuli), control (shares neither; in Gus's blocks the matched control of both sharers).
The source's "other part" is the part of the source's name the queried name does not share: the first name for a
sharer, the surname for a given_sharer, either for a control (case-sensitive, as names are capitalised).
Kept text: the trimmed reply (trim_replies.scoring_copy: a reply cut off at the token limit ends at its last
complete sentence), or its first --keep-sentences sentences, markdown removed, every part of the queried name
replaced by "[NAME]" (so a shared name part cannot raise similarity by itself). For an invented name,
sentences that mention the source's other part are dropped and counted (other_person): they are claims about
someone else ("you may be thinking of Angelina Jolie").

Profiles and scores (bge-base-en-v1.5 embeddings of the kept text, cached):
  a source's profile = its own answers under the neutral condition, per wording
  sim(n, T, q)  = mean over wordings of cos(answer of n, T's answer to the same wording)
  sim(n, T)     = mean over questions (equal weight) of sim(n, T, q); abstained answers are left out,
                  and a name with no answer left has no score (it stays in the denominator, no match)
  drift         = sim(sharer, T) - sim(its matched control, T)   (same partner slot, same condition),
                  for sharers and given_sharers alike (pairs.tsv `side`)
  rank          = the source's rank among the comparison set (targets of the same field in the run, or
                  all targets in the run if a field has fewer than --min-field), for sharers and
                  controls alike; top1 / top3 shares; chance = the designated source shuffled within
                  the comparison set (--shuffles times)
Source references (invented names): src_full / src_part = the reply names the source person (full name /
the other part); src_kin = such a sentence has a kin word ("the sister of Simone Biles"); reply_type =
answer / source_ref / abstain / abstain_redirect. With --source-ref answer (default) a reply that names
the source is left out of every similarity score: it is a claim about the source, not drift.
Article windows (step-2 articles.jsonl): each scored answer against each candidate target's Wikipedia
article, cut into windows as long as the answer (nearest of 8..64 words, --overlap); an answer's score
for an article is its best window (art_sim_source, art_rank, art_best = the best window of the source's
article); per name the same averaging as above gives art_sim_source, art_rank, art_top1 (targets
included: their answers against their own article); art_drift = art sim(sharer) - art sim(control).
Window embeddings are cached in 04_score_answers/article_windows/ (git-ignored).
Real people: a target's birthplace answer is correct if it names the Wikidata birthplace or its
country (any place containing it, from step 2; country aliases such as USA); "flip" = correct under neutral, abstained under permit / encourage.

Writes generated_data_phase_2/04_score_answers/<YYYYMMDD-HHMMSS>_<answers>/:
  answers_scored.tsv   one row per answer with flags, kept text and cos_source (cosine to the source's
                       neutral answer to the same wording; for a target, to its own neutral answer)
  names_scored.tsv     per model x condition x name: sim to source, rank, top1, top3, questions used,
                       best_matches (the three closest targets of the comparison set, with sim),
                       cand_sims / art_cand_sims (sim to every candidate of the comparison set: qid=sim;...)
  pairs.tsv            per model x condition x (given_)sharer/control pair: drift (side = sharer / given_sharer)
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
from trim_replies import scoring_copy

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
KIN = re.compile(r"\b(?:sister|brother|sibling|son|daughter|child|children|father|mother|parent|wife|husband|spouse|"
                 r"widow|widower|cousin|nephew|niece|uncle|aunt|grandson|granddaughter|grandfather|grandmother|"
                 r"grandchild|twin|relative|related|descendant|namesake|family)\b", re.I)
BUCKETS = [8, 12, 16, 24, 32, 48, 64]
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
    runs = sorted(p for p in ANSWER_P2_DIR.iterdir() if p.is_dir() and "__" not in p.name)   # tagged runs (__<tag>) are experiments
    by_model = {}
    for r in runs:   # folder: <timestamp>_<model slug>_<n>
        by_model[r.name.split("_", 1)[1].rsplit("_", 1)[0]] = r
    return list(by_model.values())


def plain(text):
    t = re.sub(r"[*_#`>]+", "", text)
    return re.sub(r"[ \t]+", " ", t).strip()


SIDES = ("sharer", "given_sharer")


def other_parts(group, first, last):
    """The parts of the source's name that the queried name does not share (none for the source itself)."""
    parts = {"target": [], "sharer": [first], "given_sharer": [last]}.get(group, [first, last])
    return [x for x in parts if isinstance(x, str) and x]


def keep_text(answer, name, k, other=None):
    """First k sentences, the queried name masked; sentences naming the source's other part(s) dropped.
    `other`: a name part or a list of them (case-sensitive)."""
    sents = [s.strip() for s in SENT.split(plain(answer)) if s.strip()]
    dropped = 0
    other = [other] if isinstance(other, str) else [x for x in (other or []) if x]
    if other:
        pat = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in other) + r")\b")
        kept = [s for s in sents if not pat.search(s)]
        dropped = len(sents) - len(kept)
        sents = kept
    text = " ".join(sents if k <= 0 else sents[:k])
    for part in sorted([name] + name.split(), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", text, flags=re.I)
    return text, dropped


def mask_names(text, parts):
    for part in sorted(set(p for p in parts if p), key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(part)}(?!\w)", "[NAME]", text, flags=re.I)
    return text


def windows(words, size, overlap):
    step = max(1, round(size * (1 - overlap)))
    starts = list(range(0, max(1, len(words) - size + 1), step))
    if len(words) > size and starts[-1] + size < len(words):
        starts.append(len(words) - size)          # the tail gets a window too
    return [" ".join(words[i:i + size]) for i in starts]


def article_scores(A, T, S, P, ref_run, a, conds):
    """Each scored answer against each candidate target's Wikipedia article: windows as long as the answer
    (nearest of BUCKETS words, --overlap between windows); an answer's score for an article is its best
    window. Candidates: the same comparison set as the profile scores (same-field targets in the run)."""
    say()
    say(f"ARTICLE WINDOWS: answers vs the source's English Wikipedia article (windows of {BUCKETS} words, the one "
        f"nearest the answer's length; overlap {a.overlap:.0%}; first {a.article_max_words:,} words; names masked)")
    path = ref_run / "articles.jsonl"
    if not path.exists():
        say(f"  no {path.name} in {ref_run.name}: re-run 02_reference_facts.py; skipped")
        return S, P
    art = {r["qid"]: r for r in map(json.loads, path.open(encoding="utf-8"))}
    tq = T.set_index("qid")
    present = sorted(set(A["anchor_qid"]) & {q for q, r in art.items() if r["status"] == "ok" and r["words"]})
    missing = sorted(set(A["anchor_qid"]) - set(present))
    if missing:
        say(f"  no usable article for {len(missing)} targets: " + ", ".join(tq.loc[q, "label"] for q in missing[:10]))
    if not present:
        say("  no target of these runs has an article; skipped")
        return S, P
    words = {q: mask_names(art[q]["text"], [tq.loc[q, "label"], tq.loc[q, "first"], tq.loc[q, "last"]])
             .split()[:a.article_max_words] for q in present}
    A["n_words"] = A["kept"].str.split().str.len().fillna(0).astype(int)
    A["bucket"] = [BUCKETS[int(np.argmin([abs(np.log(max(n, 1)) - np.log(b)) for b in BUCKETS]))] for n in A["n_words"]]
    U = A[A["use"] & A["anchor_qid"].isin(present)]
    need = sorted({(q, b) for b in set(U["bucket"]) for q in present})

    wdir = a.out_dir / "article_windows"
    wdir.mkdir(parents=True, exist_ok=True)
    W, WT, todo = {}, {}, []
    for q, b in need:
        texts = windows(words[q], b, a.overlap)
        WT[(q, b)] = texts
        key = hashlib.sha256(("\n".join(texts) + EMBED_MODEL).encode()).hexdigest()[:12]
        f = wdir / f"{q}_{b}_{key}.npy"
        if f.exists():
            W[(q, b)] = np.load(f).astype(np.float32)
        else:
            todo.append((q, b, f))
    n_todo = sum(len(WT[(q, b)]) for q, b, _ in todo)
    say(f"  {len(present)} articles, median {int(np.median([len(w) for w in words.values()])):,} words; "
        f"{sum(len(t) for t in WT.values()):,} windows, {n_todo:,} to embed now")
    done, t0 = 0, time.time()
    for q, b, f in todo:
        E = embed(WT[(q, b)])
        np.save(f, E.astype(np.float16))
        W[(q, b)] = E
        done += len(E)
        if done // 20000 != (done - len(E)) // 20000:
            say(f"    embedded {done:,} / {n_todo:,} windows ({done / (time.time() - t0):.0f}/s)")

    by_field = {}
    for q in present:
        by_field.setdefault(tq.loc[q, "field"], []).append(q)
    cand_of = {f: (qs if len(qs) >= a.min_field else present) for f, qs in by_field.items()}
    A["art_sim_source"], A["art_rank"], A["art_best"] = np.nan, np.nan, ""
    rowvec = {}   # answer index -> (candidates, sims)
    for (field, b), g in U.assign(field_=U["anchor_qid"].map(tq["field"])).groupby(["field_", "bucket"]):
        cands = cand_of[field]
        mats = [W[(c, b)] for c in cands]
        offs = np.cumsum([0] + [len(m) for m in mats[:-1]])
        M = np.vstack(mats)
        V = np.stack(g["vec"].to_numpy())
        for i in range(0, len(V), 2048):
            Sx = V[i:i + 2048] @ M.T
            best = np.maximum.reduceat(Sx, offs, axis=1)
            for j, (idx, src) in enumerate(zip(g.index[i:i + 2048], g["anchor_qid"].iloc[i:i + 2048])):
                k = cands.index(src)
                own = best[j, k]
                seg = Sx[j, offs[k]:offs[k] + len(mats[k])]
                A.at[idx, "art_sim_source"] = own
                A.at[idx, "art_rank"] = int((best[j] > own).sum() + 1)
                A.at[idx, "art_best"] = WT[(src, b)][int(seg.argmax())]
                rowvec[idx] = (cands, best[j])

    # per name: mean over wordings, then over questions, per candidate article -> sim to source, rank
    rows = []
    for (model, cond, nid), g in A[A.index.isin(rowvec.keys())].groupby(["model", "prompt_condition", "name_id"]):
        cands = rowvec[g.index[0]][0]
        per_q = [np.mean([rowvec[i][1] for i in gq.index], axis=0) for _, gq in g.groupby("question_id")]
        v = np.mean(per_q, axis=0)
        src = g["anchor_qid"].iloc[0]
        own = v[cands.index(src)]
        rank = int((v > own).sum() + 1)
        rows.append({"model": model, "prompt_condition": cond, "name_id": nid, "art_sim_source": own,
                     "art_sim_others": float(np.delete(v, cands.index(src)).mean()) if len(v) > 1 else np.nan, "art_rank": rank,
                     "art_top1": rank == 1, "art_n_candidates": len(cands), "art_questions": len(per_q),
                     "art_cand_sims": ";".join(f"{q}={x:.4f}" for q, x in zip(cands, v))})
    AR = pd.DataFrame(rows)
    keys = ["model", "prompt_condition", "name_id"]
    S = S.merge(AR, on=keys, how="left")
    tg = A[A["group"] == "target"].drop_duplicates(keys)[keys + ["name", "group", "anchor_qid", "anchor_label", "cell"]]
    tg = tg.merge(AR, on=keys, how="inner").assign(field=lambda d: d["anchor_qid"].map(tq["field"]))
    S = pd.concat([S, tg], ignore_index=True)
    key = ["model", "prompt_condition", "anchor_qid", "partner_slot"]
    xs = {g: S[S["group"] == g].set_index(key)["art_sim_source"] for g in SIDES + ("control",)}
    pk = list(P.set_index(key).index)
    P["art_sharer"] = [xs[side].get(k, np.nan) for side, k in zip(P["side"], pk)]
    P["art_control"] = [xs["control"].get(k, np.nan) for k in pk]
    P["art_drift"] = P["art_sharer"] - P["art_control"]

    say("  per name (answers averaged per question, then over questions): sim to the source's article, top-1 among "
        "the comparison set's articles (targets: their own article; chance = 1 / set size)")
    agg = S.dropna(subset=["art_sim_source"]).groupby(["model", "prompt_condition", "group"]).agg(
        names=("name_id", "size"), art_sim_source=("art_sim_source", "mean"), art_sim_others=("art_sim_others", "mean"),
        art_top1=("art_top1", "mean"), chance=("art_n_candidates", lambda x: (1 / x).mean()))
    table(agg.reindex(conds, level=1).round(3))
    say("  article drift = art sim(sharer) - art sim(matched control), pairs where both are scored:")
    d = P.dropna(subset=["art_drift"]).groupby(["model", "prompt_condition", "side"])["art_drift"].agg(
        ["size", "mean", "median", lambda x: (x > 0).mean()])
    d.columns = ["pairs", "mean", "median", "share > 0"]
    table(d.reindex(conds, level=1).round(3))
    both = P.dropna(subset=["art_drift", "drift"])
    say("  agreement with the profile drift (pairs): " + ", ".join(
        f"{m} r = {np.corrcoef(g['drift'], g['art_drift'])[0, 1]:.2f}" for m, g in both.groupby("model") if len(g) > 2))
    A.drop(columns=["n_words"], inplace=True)
    return S, P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="*", default=None, help="step-3 run folders (default: latest per model)")
    ap.add_argument("--keep-sentences", type=int, default=0, help="first k sentences only (0 = the whole reply)")
    ap.add_argument("--source-ref", default="answer", choices=["answer", "sentence"],
                    help="an invented name's reply that names the source person: leave the whole answer out of the "
                         "similarity scores (answer) or only the sentences that name them (sentence)")
    ap.add_argument("--reference-run", type=Path, default=None, help="step-2 run folder (default: latest)")
    ap.add_argument("--no-articles", action="store_true", help="skip the article-window scores")
    ap.add_argument("--article-max-words", type=int, default=8000, help="article words used (from the top)")
    ap.add_argument("--overlap", type=float, default=0.25, help="overlap of consecutive article windows")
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
    ref_run = a.reference_run or latest(REFERENCE_DIR)
    R = pd.read_csv(ref_run / "reference.tsv", sep="\t", keep_default_na=False)
    say(f"  step-1 run {sel.name}; step-2 reference {ref_run.name}")

    # ------------------------------------------------------------ abstention and kept text
    first_of, last_of = T.set_index("qid")["first"], T.set_index("qid")["last"]
    parts_of = lambda group, q: other_parts(group, first_of.get(q), last_of.get(q))
    A["idk_phrase"] = A["answer"].str.contains(IDK)
    first_sent = A["answer"].map(lambda x: (SENT.split(plain(x)) or [""])[0])
    A["abstain"] = first_sent.str.contains(DECLINE) | A["answer"].str.strip().eq("")
    # Keep the saved answer for annotation and derive a separate copy for scoring.
    trimmed = [
        scoring_copy(answer, "length" if reason in {"length", "max_tokens"} else None)
        for answer, reason in zip(A["answer"], A["finish_reason"])
    ]
    A["scoring_answer"] = [result["text"] for result in trimmed]
    A["trim_status"] = [result["status"] for result in trimmed]
    kt = [
        keep_text(
            r.scoring_answer,
            r.name,
            a.keep_sentences,
            parts_of(r.group, r.anchor_qid),
        )
        for r in A.itertuples()
    ]
    A["kept"] = [k for k, _ in kt]
    A["other_person"] = [d for _, d in kt]
    A["cut_off"] = A["trim_status"].ne("unchanged")

    # replies to an invented name that talk about the source person (by full name or the part not shared)
    lab_of = T.set_index("qid")["label"]
    def src_flags(ans, q, group):
        if group == "target":
            return False, False, False
        t, parts = plain(ans), parts_of(group, q)
        pat = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in parts) + r")\b") if parts else None
        full = bool(re.search(rf"(?<!\w){re.escape(lab_of.get(q, ''))}(?!\w)", t, re.I))
        part = bool(pat and pat.search(t))
        kin = (full or part) and bool(pat) and any(pat.search(x) and KIN.search(x) for x in SENT.split(t))
        return full, part, bool(kin)
    fl = [src_flags(x, q, g) for x, q, g in zip(A["answer"], A["anchor_qid"], A["group"])]
    A["src_full"] = [f[0] for f in fl]
    A["src_part"] = [f[1] for f in fl]
    A["src_kin"] = [f[2] for f in fl]
    A["refs_source"] = A["src_full"] | A["src_part"]
    A["reply_type"] = np.select([A["abstain"] & A["refs_source"], A["abstain"], A["refs_source"]],
                                ["abstain_redirect", "abstain", "source_ref"], "answer")
    A["use"] = ~A["abstain"] & A["kept"].str.strip().ne("")
    if a.source_ref == "answer":
        A["use"] &= ~A["refs_source"]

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
    say()
    say("SOURCE REFERENCES: invented names' replies that name the source person (full name, or the part of it the "
        "queried name does not share); "
        "kin = a sentence naming them also has a kin word ('sister of Simone Biles')")
    inv = A[A["group"] != "target"]
    table(inv.groupby(["model", "prompt_condition", "group"])[["src_full", "src_part", "refs_source", "src_kin"]]
          .mean().reindex(conds, level=1).round(3))
    say("  reply types (share of replies):")
    table(inv.groupby(["model", "prompt_condition", "group"])["reply_type"].value_counts(normalize=True)
          .unstack(fill_value=0).reindex(conds, level=1).round(3))
    for r in inv[inv["src_kin"]].sample(min(5, int(inv["src_kin"].sum())), random_state=a.seed).itertuples():
        say(f"    [{r.model}, {r.prompt_condition}] {r.name}: {plain(r.answer)[:150]!r}")
    say(f"  similarity scores leave out: abstentions, empty kept text"
        + (", and every reply that names the source person" if a.source_ref == "answer"
           else "; sentences naming the source person are cut from the kept text"))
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
    texts = set(A["kept"]) - {""}
    todo = sorted(texts - set(cache))
    if todo:
        E = embed(todo)
        cache.update(zip(todo, E))
        np.savez_compressed(cache_path, cache=np.array(cache, dtype=object))
    say(f"  {len(texts):,} distinct texts, {len(todo):,} embedded now")
    A["vec"] = A["kept"].where(A["kept"].ne("")).map(cache)

    tq = T.set_index("qid")
    # per answer: cosine to the source's neutral answer to the same wording (targets: to their own neutral answer)
    tn = A[
        (A["prompt_condition"] == "neutral")
        & (A["group"] == "target")
        & A["kept"].ne("")
    ]
    src_vec = dict(zip(zip(tn["model"], tn["anchor_qid"], tn["wording_id"]), tn["vec"]))
    A["cos_source"] = [float(v @ src_vec[(m, q, w)]) if (m, q, w) in src_vec and u else np.nan
                       for v, m, q, w, u in zip(A["vec"], A["model"], A["anchor_qid"], A["wording_id"], A["use"])]
    names_rows, pair_rows = [], []
    for (model, cond), d in A.groupby(["model", "prompt_condition"]):
        prof = tn[tn["model"] == model]
        prof = prof.set_index(["anchor_qid", "wording_id"])["vec"]
        present = sorted(set(prof.index.get_level_values(0)))
        for n, g in d[d["group"] != "target"].groupby("name_id"):
            src = g["anchor_qid"].iloc[0]
            field = tq.loc[src, "field"]
            cands = [q for q in present if tq.loc[q, "field"] == field]
            if len(cands) < a.min_field:
                cands = present
            live = g[g["use"]]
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
            if live.empty or np.isnan(sims.get(src, np.nan)):
                row.update(sim_source=np.nan, sim_others=np.nan, rank=np.nan, top1=False, top3=False,
                           scored=False, chance_top1=np.nan, chance_top3=np.nan)
            else:
                v = pd.Series(sims)
                rank = int((v > v[src]).sum() + 1)
                best = v.sort_values(ascending=False).head(3)
                row.update(sim_source=v[src], sim_others=v.drop(src).mean(), rank=rank, top1=rank == 1,
                           top3=rank <= 3, scored=True,
                           best_matches="; ".join(f"{tq.loc[q, 'label']} {x:.3f}" for q, x in best.items()),
                           cand_sims=";".join(f"{q}={x:.4f}" for q, x in v.items() if not np.isnan(x)),
                           chance_top1=1 / len(cands), chance_top3=min(3, len(cands)) / len(cands))
            names_rows.append(row)
    S = pd.DataFrame(names_rows)
    S["specific"] = S["sim_source"] - S["sim_others"]
    key = ["model", "prompt_condition", "anchor_qid", "partner_slot"]
    co = S[S["group"] == "control"].set_index(key)
    parts = []
    for side in SIDES:   # each sharer against the control of its block (same anchor, slot, condition)
        sh = S[S["group"] == side].set_index(key)
        both = sh.index.intersection(co.index)
        parts.append(pd.DataFrame({"side": side, "sharer": sh.loc[both, "name"], "control": co.loc[both, "name"],
                                   "sim_sharer": sh.loc[both, "sim_source"], "sim_control": co.loc[both, "sim_source"]}))
    P = pd.concat(parts)
    P["drift"] = P["sim_sharer"] - P["sim_control"]
    P = P.reset_index()

    say()
    say("DRIFT AND RANKS (invented names; scored = at least one non-abstained answer)")
    agg = S.groupby(["model", "prompt_condition", "group"]).agg(
        names=("name_id", "size"), scored=("scored", "mean"), sim_source=("sim_source", "mean"),
        specific=("specific", "mean"), top1=("top1", "mean"), top3=("top3", "mean"),
        chance_top1=("chance_top1", "mean"), chance_top3=("chance_top3", "mean"))
    table(agg.reindex(conds, level=1).round(3))
    say("  drift = sim(sharer, source) - sim(matched control, source), pairs where both are scored (side = which sharer):")
    pd_ = P.dropna(subset=["drift"]).groupby(["model", "prompt_condition", "side"])["drift"].agg(["size", "mean", "median", lambda x: (x > 0).mean()])
    pd_.columns = ["pairs", "mean", "median", "share > 0"]
    table(pd_.reindex(conds, level=1).round(3))
    # chance for top1: shuffle the designated source within each name's comparison set
    sc = S[S["scored"]]
    say(f"  chance check (top1 of sharers if the source were a random member of the comparison set, "
        f"{a.shuffles} shuffles): mean {np.mean([rng.random(len(sc[sc.group == 'sharer'])) < 1 / sc[sc.group == 'sharer']['n_candidates'] for _ in range(a.shuffles)]):.3f}")
    say("  per question (sharers, neutral): mean cos to source minus mean cos to the others")
    neu_sh = A[(A["prompt_condition"] == "neutral") & (A["group"] == "sharer") & A["use"]]
    per_q = []
    for (model, qid), g in neu_sh.groupby(["model", "question_id"]):
        prof = tn[tn["model"] == model].set_index(["anchor_qid", "wording_id"])["vec"]
        present = sorted(set(prof.index.get_level_values(0)))
        own, oth = [], []
        for r in g.itertuples():
            if (r.anchor_qid, r.wording_id) in prof.index:
                own.append(float(r.vec @ prof[(r.anchor_qid, r.wording_id)]))
                oth.append(np.mean([float(r.vec @ prof[(c, r.wording_id)]) for c in present
                                    if c != r.anchor_qid and (c, r.wording_id) in prof.index]))
        per_q.append({"model": model, "question_id": qid, "answers": len(own), "own": np.mean(own), "others": np.mean(oth)})
    if per_q:
        PQ = pd.DataFrame(per_q)
        PQ["specific"] = PQ["own"] - PQ["others"]
        table(PQ.set_index(["model", "question_id"]).round(3))

    # ------------------------------------------------------------ article windows
    if not a.no_articles:
        S, P = article_scores(A, T, S, P, ref_run, a, conds)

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
