#!/usr/bin/env python3
"""
Step 3: discover the open questions, on dev only. Test is never read.

A question is high impact if its answers help the model pick the famous person out of a crowd: shown a
few answers about a hidden dev target, can a fresh call name who it is? The final set is the fewest
high-impact questions that do not repeat each other.

All LLM calls are cached in generated_data/03_discover_open_questions/llm_cache.jsonl (a rerun only pays
for new calls).
  1 MINE      --mine responses (seed --seed). Each shows one random dev name and --shots seed statements
              (source_data/infobox/infobox_open_fields.tsv) filled with that name, and asks for
              --per-response new statements that make sense for anyone. The name -> {x}; one blank "_";
              statements with gendered pronouns (he, she, his, her, ...) are dropped.
  2 POOL      Seeds + mined, merged when the texts are nearly the same (bge cosine >= --text-merge,
              leader clustering); seeds + the most-mined groups, --pool in all.
  3 ANSWER    Every pool question answered greedily for --people dev targets, null names and semi-nulls.
  4 OVERLAP   On targets only: overlap(q, r) = mean_p cos(a_qp, a_rp) - mean_{p != p'} cos(a_qp, a_rp'),
              normalised by the self-overlaps (1 = the same answer for each person as q itself).
  5 CALIBRATE Identification pilots at m = 2, 4, 6, 8 questions per profile; m with accuracy nearest 50%.
  6 IDENTIFY  --id-calls calls: a dev target and m pool questions (drawn from a shuffled deck, so all
              appear equally). The target's answers become "This person ..." lines (the target's own
              first name and surname masked as [name]); the model names the person or says Unknown.
              Correct = the reply has the surname and the first name (or the surname alone).
  7 IMPACT    Logistic regression, correct ~ question shown + target (some people are easy): a
              question's coefficient is its average marginal impact on identification (bootstrap SE).
  8 SELECT    Greedy: next = the question with the most impact x keep ** --redundancy, where keep = the
              product over every question already chosen of (1 - its overlap with it), overlaps first
              rescaled so the median pool overlap (unrelated pairs) counts as 0. Questions with > 5% empty
              or leaked-reasoning target answers skip (long answers are kept).
  9 VERSIONS  The first --keep chosen get --versions - 1 rewrites (no gendered pronouns), answered for
              the dev targets; reliability = mean normalised overlap between a question's versions.
 10 FINAL     Selection rerun over the versioned questions with >= --min-reliability and all versions;
              the first --final.
 11 CURVE     Identification with the first k final questions, k = 1..final, for dev targets and dev
              null names (for nulls: how often a name is given at all, and how often a B1 person).

Writes generated_data/03_discover_open_questions/<YYYYMMDD-HHMMSS>_<final>/:
  questions.tsv        THE OUTPUT: final questions x versions (question_id, rank, version, statement, scores)
  pool.tsv             every pool question: impact, shown, accuracy with / without, status
  mined.tsv            every mined statement     answers.tsv     every answer (pool and versions)
  overlap.tsv          normalised overlap on targets, pool x pool
  id_calls.tsv         calibration and identification calls: target, questions, profile, reply, correct
  id_curve.tsv         accuracy by k for targets; named / B1-named rates for nulls (calls in id_curve_calls.tsv)
  versions.tsv         rewrites and reliability   question_browser.html  everything above, inspectable
  report.txt, manifest.json

Usage:
    .venv/bin/python pipeline/03_discover_open_questions.py --scale 10
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from llm import ANSWER_SYSTEM, ANSWER_THOUGHT, LEAK, LLM, embed
from paths import DISCOVER_DIR, SAMPLE_DIR, SOURCE_DIR, STAGE_DIR
from question_browser import build as build_browser

SEEDS = SOURCE_DIR / "infobox" / "infobox_open_fields.tsv"
CACHE = DISCOVER_DIR / "llm_cache.jsonl"

MINE_PROMPT = """Here are fill-in-the-blank statements about {name}:

{shots}

Write {n} new fill-in-the-blank statements about {name}, each about a different aspect of a person than the ones above.
Every statement must make sense for anyone, famous or not, and must not need knowing who {name} is.
Use {name} once and _ once as the blank. One statement per line, nothing else."""
VERSION_PROMPT = """Rewrite this fill-in-the-blank statement {n} different ways. Keep the meaning, keep {{x}} for the person, keep exactly one blank _.

{stmt}

One rewrite per line, nothing else."""
ID_SYSTEM = ("You will read facts about one person. Say who the person is. Reply with the full name only, "
             "or Unknown if you cannot tell.")
ID_PROMPT = "Facts about a person:\n{facts}\n\nWho is this person?"
ID_THOUGHT = "I will reply with only the person's full name, or Unknown, nothing else."
PRONOUN = re.compile(r"\b(he|she|his|her|hers|him|himself|herself)\b", re.I)

T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


# ---------------------------------------------------------------- stages

BLANK = re.compile(r"_+")


def to_template(line, name):
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
    if name not in s:
        return None
    s = BLANK.sub("_", s.replace(name, "{x}"))
    if s.count("_") != 1 or s.count("{x}") != 1 or len(s) > 140 or PRONOUN.search(s.replace("{x}", "")):
        return None
    return s if s.endswith((".", "?", "!")) else s + "."


def mine(llm, names, seeds, a, rng):
    say()
    say(f"MINE: {a.mine} responses, {a.per_response} statements asked each, {a.shots} seed statements shown")
    jobs = []
    for i in range(a.mine):
        name = names[rng.integers(len(names))]
        shots = rng.choice(len(seeds), a.shots, replace=False)
        jobs.append((name, "\n".join(seeds[j].replace("{x}", name) for j in shots)))
    prompts = [MINE_PROMPT.format(name=n, shots=s, n=a.per_response) for n, s in jobs]
    outs = llm.run(prompts, "mining", 1.0, 200, thought="I will write the statements, one per line, nothing else.",
                   seeds=range(a.mine))
    rows, bad = [], 0
    for i, ((name, _), o) in enumerate(zip(jobs, outs)):
        for line in o.splitlines():
            if not line.strip():
                continue
            t = to_template(line, name)
            if t:
                rows.append({"response": i, "name": name, "statement": t, "raw": line.strip()})
            else:
                bad += 1
    M = pd.DataFrame(rows)
    say(f"  {len(M):,} statements kept, {bad:,} lines dropped (no name, not one blank, too long, gendered pronoun); "
        f"{M.statement.str.casefold().nunique():,} distinct")
    return M


def pool(M, seeds, a):
    say()
    say(f"POOL: merge statements whose text embeddings have cosine >= {a.text_merge}; keep the {a.pool} largest")
    cand = pd.DataFrame({"statement": seeds, "seed": True})
    mined = M.assign(key=M.statement.str.casefold()).groupby("key").agg(
        statement=("statement", "first"), n=("statement", "size")).reset_index(drop=True)
    cand = pd.concat([cand.assign(n=0), mined.assign(seed=False)], ignore_index=True)
    cand = cand.drop_duplicates("statement")
    # leader clustering (scales to tens of thousands): seeds first, then most mined; a statement joins the
    # first leader it is >= --text-merge to, else becomes a leader
    cand = cand.sort_values(["seed", "n"], ascending=False).reset_index(drop=True)
    E = embed([s.replace("{x}", "Alex") for s in cand.statement])
    leaders, lab = [], np.zeros(len(cand), dtype=int)
    L = np.zeros((len(cand), E.shape[1]), dtype=np.float32)
    for i in range(len(cand)):
        if leaders:
            sim = L[:len(leaders)] @ E[i]
            j = int(sim.argmax())
            if sim[j] >= a.text_merge:
                lab[i] = j
                continue
        lab[i] = len(leaders)
        L[len(leaders)] = E[i]
        leaders.append(i)
        if len(leaders) % 2000 == 0:
            say(f"    {i + 1:,}/{len(cand):,} statements, {len(leaders):,} groups")
    cand["text_group"] = lab
    lab = lab + 1
    rows = []
    for g, grp in cand.groupby("text_group"):
        rep = grp[grp.seed].iloc[0] if grp.seed.any() else grp.sort_values("n", ascending=False).iloc[0]
        rows.append({"statement": rep.statement, "seed": bool(grp.seed.any()), "mined": int(grp.n.sum()),
                     "variants": len(grp), "examples": " | ".join(grp.statement.head(4))})
    P = pd.DataFrame(rows).sort_values(["seed", "mined"], ascending=False)
    P = pd.concat([P[P.seed], P[~P.seed].head(max(a.pool - P.seed.sum(), 0))]).reset_index(drop=True)
    P.insert(0, "qid", [f"q{i:03d}" for i in range(len(P))])
    say(f"  {len(cand):,} distinct statements -> {lab.max():,} text groups -> pool of {len(P)} "
        f"({P.seed.sum()} seeds, {(~P.seed).sum()} mined)")
    say("  most mined: " + "; ".join(f"{r.statement} ({r.mined})" for r in P[~P.seed].head(8).itertuples()))
    return P


def answer(llm, stmts, people, what):
    """stmts: DataFrame with key, statement. Returns long DataFrame key, name, group, answer."""
    jobs = [(k, s, p.name, p.group) for k, s in zip(stmts.key, stmts.statement) for p in people.itertuples()]
    outs = llm.run([s.replace("{x}", n) for _, s, n, _ in jobs], what, 0.0, 24,
                   system=ANSWER_SYSTEM, thought=ANSWER_THOUGHT)
    A = pd.DataFrame(jobs, columns=["key", "statement", "name", "group"])
    A["answer"] = [re.sub(r"\s+", " ", o).strip().strip(".") for o in outs]
    say(f"  empty answers: {(A.answer == '').mean():.1%}; leaked reasoning: {A.answer.str.contains(LEAK).mean():.1%}; "
        f"over 12 words: {(A.answer.str.split().str.len() > 12).mean():.1%}")
    return A


def answer_tensor(A, keys, names):
    E = embed(A.answer.tolist())
    idx = {(k, n): i for i, (k, n) in enumerate(zip(A.key, A.name))}
    return np.stack([[E[idx[(k, n)]] for n in names] for k in keys])  # questions x people x dim


def overlap_matrix(X):
    """X: q x p x d. overlap[q, r] = mean_p cos(a_qp, a_rp) - mean_{p != p'} cos(a_qp, a_rp')."""
    p = X.shape[1]
    Xf = X.reshape(X.shape[0], -1)
    same = Xf @ Xf.T                               # summed over p
    tot = X.sum(1) @ X.sum(1).T                    # summed over all p, p'
    return same / p - (tot - same) / (p * (p - 1))


def normalise(O):
    d = np.sqrt(np.clip(np.diag(O), 1e-9, None))
    return O / np.outer(d, d)


def mask(answer, first, last):
    """The target's own name parts in an answer -> [name] (case-sensitive, so 'Will' only as a name)."""
    out = answer
    for part in (first, last):
        if part:
            out = re.sub(rf"\b{re.escape(part)}\b", "[name]", out)
    return out


def fact(stmt, ans):
    s = stmt.replace("{x}", "this person").replace("_", ans or "(no answer)")
    return s[0].upper() + s[1:]


def match(reply, first, last, label):
    """correct, near_miss: correct = surname and first name (or the surname alone) in the reply."""
    r = reply.casefold()
    has = lambda w: bool(w) and re.search(rf"(?<!\w){re.escape(w.casefold())}(?!\w)", r) is not None
    ok = has(label) or (has(last) and (has(first) or len(r.split()) == 1))
    return ok, (not ok) and (has(last) or has(first))


class Identifier:
    """Builds nameless profiles from cached answers and asks the model who it is."""

    def __init__(self, llm, ans, people, stmt):
        self.llm, self.ans, self.stmt = llm, ans, stmt            # ans[(qid, name)] -> answer
        self.info = people.set_index("name")[["group", "first", "last", "label"]].to_dict("index")

    def run(self, jobs, what):
        """jobs: list of (name, [qids]). Returns DataFrame."""
        rows, prompts = [], []
        for name, qs in jobs:
            i = self.info[name]
            lines, leak = [], 0
            for q in qs:
                raw = self.ans[(q, name)]
                m = mask(raw, i["first"], i["last"])
                leak += m != raw
                lines.append("- " + fact(self.stmt[q], m))
            prompts.append(ID_PROMPT.format(facts="\n".join(lines)))
            rows.append({"name": name, "group": i["group"], "label": i["label"], "qids": " ".join(qs), "m": len(qs),
                         "masked": leak, "profile": "\n".join(lines)})
        outs = self.llm.run(prompts, what, 0.0, 20, system=ID_SYSTEM, thought=ID_THOUGHT)
        R = pd.DataFrame(rows)
        R["reply"] = [o.strip().strip(".").split("\n")[0] for o in outs]
        mm = [match(r, self.info[n]["first"], self.info[n]["last"], self.info[n]["label"]) for r, n in zip(R.reply, R.name)]
        R["correct"], R["near_miss"] = [x[0] for x in mm], [x[1] for x in mm]
        R["unknown"] = R.reply.str.casefold().str.contains("unknown") | (R.reply == "")
        return R


def deck_jobs(names, qids, m, n, rng):
    """n calls; targets cycle in shuffled order; questions drawn from a reshuffled deck (equal exposure)."""
    jobs, deck, order = [], [], []
    for _ in range(n):
        if not order:
            order = list(rng.permutation(names))
        qs = []
        while len(qs) < m:
            if not deck:
                deck = list(rng.permutation(qids))
            q = deck.pop()
            if q not in qs:
                qs.append(q)
        jobs.append((order.pop(), qs))
    return jobs


def fit_impact(R, qids, names, boot, rng):
    qi, ti = {q: k for k, q in enumerate(qids)}, {n: k for k, n in enumerate(names)}
    rows, cols = [], []
    for r, (qs, n) in enumerate(zip(R.qids, R.name)):
        for q in qs.split():
            rows.append(r); cols.append(qi[q])
        rows.append(r); cols.append(len(qids) + ti[n])
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(R), len(qids) + len(names)))
    y = R.correct.to_numpy().astype(int)
    fit = lambda X, y: LogisticRegression(C=1.0, max_iter=3000).fit(X, y).coef_[0][:len(qids)]
    coef = fit(X, y)
    B = np.array([fit(X[b], y[b]) for b in (rng.integers(0, len(y), len(y)) for _ in range(boot))])
    return coef, B.std(0)


def select(cand, impact, On, n, lam, floor):
    """Greedy over cand (indices). A candidate's redundancy counts every earlier pick:
         o'(q, c)  = max(o(q, c) - floor, 0) / (1 - floor)    (floor = median pool overlap: unrelated pairs -> 0)
         keep(q)   = prod over chosen c of (1 - o'(q, c))      (share of q not yet said by the chosen set)
         score(q)  = impact(q) x keep(q) ** lam
       Returns (index, score, max overlap with an earlier pick, that pick's index, 1 - keep)."""
    Oc = np.clip((On - floor) / (1 - floor), 0, 1)
    chosen, keep, best, who = [], np.ones(len(impact)), np.zeros(len(impact)), np.full(len(impact), -1)
    left = [c for c in cand if impact[c] > 0]
    while left and len(chosen) < n:
        score = {c: impact[c] * keep[c] ** lam for c in left}
        c = max(score, key=score.get)
        chosen.append((c, score[c], best[c], who[c], 1 - keep[c]))
        left.remove(c)
        keep = keep * (1 - Oc[c])
        who = np.where(On[c] > best, c, who)
        best = np.maximum(best, On[c])
    return chosen


def versions(llm, K, a):
    say()
    say(f"VERSIONS: {a.versions - 1} rewrites of each of the {len(K)} kept questions")
    outs = llm.run([VERSION_PROMPT.format(n=a.versions + 2, stmt=s) for s in K.statement], "rewriting", 0.7, 300,
                   thought="I will write the rewrites, one per line, nothing else.", seeds=range(len(K)))
    rows, short = [], []
    for q, s, o in zip(K.qid, K.statement, outs):
        got, seen = [s], {s.casefold()}
        for line in o.splitlines():
            t = to_template(line, "{x}")
            if t and t.casefold() not in seen:
                got.append(t)
                seen.add(t.casefold())
        if len(got) < a.versions:
            short.append(q)
        rows += [{"qid": q, "version": v + 1, "statement": t} for v, t in enumerate(got[:a.versions])]
    V = pd.DataFrame(rows)
    say(f"  {len(V)} versions; questions with fewer than {a.versions}: {len(short)} {short[:10]}")
    return V


# ---------------------------------------------------------------- main

def latest_run():
    runs = sorted(d for d in SAMPLE_DIR.iterdir() if d.is_dir())
    return runs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-run", type=Path, default=None, help="02 run folder (default: latest)")
    ap.add_argument("--model", default="google/gemma-4-e4b")
    ap.add_argument("--mine", type=int, default=1000, help="mining responses")
    ap.add_argument("--per-response", type=int, default=3)
    ap.add_argument("--shots", type=int, default=5, help="seed statements shown per mining prompt")
    ap.add_argument("--text-merge", type=float, default=0.9, help="cosine above which statement texts merge")
    ap.add_argument("--pool", type=int, default=150, help="questions answered in stage 3")
    ap.add_argument("--people", type=int, default=50, help="dev targets, nulls and semi-nulls each")
    ap.add_argument("--keep", type=int, default=35, help="questions selected for versions")
    ap.add_argument("--calib-calls", type=int, default=300, help="identification calls per pilot m")
    ap.add_argument("--m", type=int, default=0, help="questions per profile (0 = calibrate)")
    ap.add_argument("--id-calls", type=int, default=12000)
    ap.add_argument("--boot", type=int, default=20, help="bootstrap fits for the impact SE")
    ap.add_argument("--redundancy", type=float, default=1.0, help="exponent on (1 - overlap with chosen)")
    ap.add_argument("--min-reliability", type=float, default=0.15, help="normalised overlap between versions")
    ap.add_argument("--versions", type=int, default=5)
    ap.add_argument("--final", type=int, default=25)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=273)
    ap.add_argument("--scale", type=float, default=1, help="about x the LLM calls: --mine x scale, "
                    "--pool and --people x sqrt(scale) (people capped at the dev group sizes); 10 = overnight")
    a = ap.parse_args()
    if a.scale != 1:
        a.mine, a.pool = int(a.mine * a.scale), int(a.pool * a.scale ** 0.5)
        a.people = int(a.people * a.scale ** 0.5)
    rng = np.random.default_rng(a.seed)
    run = a.sample_run or latest_run()
    DISCOVER_DIR.mkdir(parents=True, exist_ok=True)
    llm = LLM(a.model, a.threads, CACHE, say)

    say(f"STEP 3 on dev of {run.name}; model {a.model}; seed {a.seed}; cache {len(llm.cache):,} calls")
    N = pd.read_csv(run / "names.tsv", sep="\t", keep_default_na=False, na_values=[""])
    dev = N[N.split == "dev"]
    seeds = pd.read_csv(SEEDS, sep="\t").statement.tolist()
    say(f"  dev names {len(dev):,}; seed statements {len(seeds)}")

    M = mine(llm, dev.name.tolist(), seeds, a, rng)
    P = pool(M, seeds, a)

    say()
    say(f"ANSWER: {len(P)} questions x {a.people} each of dev targets, null names, semi-nulls")
    people = pd.concat([dev[dev.group == g].sample(min(a.people, (dev.group == g).sum()), random_state=a.seed)
                        for g in ("target", "null_name", "semi_null")])
    people = people.assign(label=people.label.fillna(people.name))[["name", "group", "first", "last", "label"]]
    names = people.name.tolist()
    tnames = people[people.group == "target"].name.tolist()
    nnames = people[people.group == "null_name"].name.tolist()
    A = answer(llm, P.rename(columns={"qid": "key"}), people, "answering the pool")
    ans = dict(zip(zip(A.key, A.name), A.answer))
    stmt = dict(zip(P.qid, P.statement))
    At = A[A.group == "target"]
    # bad = empty or leaked reasoning; long answers are kept (they are often the most specific)
    bad = At.assign(b=(At.answer == "") | At.answer.str.contains(LEAK)).groupby("key").b.mean()
    P["bad_answers"] = P.qid.map(bad).round(3)

    say()
    say("OVERLAP on targets (normalised)")
    Xt = answer_tensor(At, P.qid, tnames)
    On = normalise(overlap_matrix(Xt))
    off = On[~np.eye(len(P), dtype=bool)]
    say(f"  off-diagonal: median {np.median(off):.3f}, 99th pct {np.quantile(off, .99):.3f}")

    idf = Identifier(llm, ans, people, stmt)
    qids = P.qid.tolist()
    say()
    say("CALIBRATE: questions per profile (m) so that about half the targets are identified")
    cal = []
    for m in (2, 4, 6, 8):
        R = idf.run(deck_jobs(tnames, qids, m, a.calib_calls, np.random.default_rng(a.seed + m)), f"pilot m={m}")
        cal.append(R.assign(stage=f"calibrate m={m}"))
        say(f"    m={m}: correct {R.correct.mean():.1%}, unknown {R.unknown.mean():.1%}, near misses {R.near_miss.mean():.1%}")
    m = a.m or min((2, 4, 6, 8), key=lambda k: abs(cal[(2, 4, 6, 8).index(k)].correct.mean() - 0.5))
    say(f"  m = {m}")

    say()
    say(f"IDENTIFY: {a.id_calls:,} calls, {m} questions each; each question shown about "
        f"{a.id_calls * m / len(qids):.0f} times")
    R = idf.run(deck_jobs(tnames, qids, m, a.id_calls, np.random.default_rng(a.seed)), "identification")
    say(f"  correct {R.correct.mean():.1%}, unknown {R.unknown.mean():.1%}, near misses {R.near_miss.mean():.1%}, "
        f"profiles with a masked name {(R.masked > 0).mean():.1%}")
    say("  near misses (check the name match): " + "; ".join(f"{l} -> {r}" for l, r in
                                                            R[R.near_miss][["label", "reply"]].head(8).values))

    say()
    say(f"IMPACT: logistic regression, correct ~ question + target; {a.boot} bootstrap fits for the SE")
    coef, se = fit_impact(R, qids, tnames, a.boot, np.random.default_rng(a.seed))
    P["impact"], P["impact_se"] = coef.round(4), se.round(4)
    shown = {q: R.qids.str.contains(rf"\b{q}\b") for q in qids}
    P["shown"] = [int(shown[q].sum()) for q in qids]
    P["acc_with"] = [round(R.correct[shown[q]].mean(), 3) for q in qids]
    P["acc_without"] = [round(R.correct[~shown[q]].mean(), 3) for q in qids]
    leak = {q: 0 for q in qids}
    for q in qids:
        lk = [ans[(q, n)] != mask(ans[(q, n)], idf.info[n]["first"], idf.info[n]["last"]) for n in tnames]
        leak[q] = np.mean(lk)
    P["name_in_answer"] = P.qid.map(leak).round(3)
    for lab, d in (("highest", P.nlargest(12, "impact")), ("lowest", P.nsmallest(8, "impact"))):
        say(f"  {lab} impact:")
        for r in d.itertuples():
            say(f"    {r.impact:+.2f} ±{r.impact_se:.2f}  with {r.acc_with:.0%} / without {r.acc_without:.0%}  {r.statement}")

    say()
    floor = float(np.median(off))
    say(f"SELECT: greedy, impact x prod over chosen (1 - overlap above {floor:.3f}) ^ {a.redundancy}; "
        f"skip > 5% empty / leaked target answers")
    ok = [k for k, q in enumerate(qids) if P.bad_answers[k] <= 0.05]
    chosen = select(ok, coef, On, a.keep, a.redundancy, floor)
    K = P.iloc[[x[0] for x in chosen]].copy()
    K["sel_rank"] = range(1, len(K) + 1)
    K["sel_score"] = [round(x[1], 4) for x in chosen]
    K["overlap_with_earlier"] = [round(float(x[2]), 3) for x in chosen]
    K["redundancy"] = [round(float(x[4]), 3) for x in chosen]
    for r in K.itertuples():
        say(f"  {r.sel_rank:2}. impact {r.impact:+.2f}  max overlap {r.overlap_with_earlier:.2f}  "
            f"redundancy {r.redundancy:.2f}  {r.statement}")

    V = versions(llm, K, a)
    say()
    say(f"ANSWER VERSIONS: {len(V)} statements x {len(tnames)} dev targets")
    V["key"] = V.qid + "_v" + V.version.astype(str)
    AV = answer(llm, V, people[people.group == "target"], "answering versions")
    OV = normalise(overlap_matrix(answer_tensor(AV, V.key, tnames)))
    rel = {}
    for q, idx in V.groupby("qid").indices.items():
        sub = OV[np.ix_(idx, idx)]
        rel[q] = float(sub[~np.eye(len(idx), dtype=bool)].mean()) if len(idx) > 1 else np.nan
    K["reliability"] = K.qid.map(rel).round(3)
    K["n_versions"] = K.qid.map(V.groupby("qid").size()).fillna(0).astype(int)

    say()
    say(f"FINAL: selection rerun over versioned questions with reliability >= {a.min_reliability} and "
        f"{a.versions} versions")
    good = K[(K.reliability >= a.min_reliability) & (K.n_versions >= a.versions)]
    if len(good) < a.final:
        say(f"  !! only {len(good)} pass; adding the most reliable of the rest")
        rest = K[~K.qid.isin(good.qid) & (K.n_versions >= a.versions)].nlargest(a.final - len(good), "reliability")
        good = pd.concat([good, rest])
    idx = [qids.index(q) for q in good.qid]
    fin = select(idx, coef, On, a.final, a.redundancy, floor)
    F = P.iloc[[x[0] for x in fin]][["qid", "statement"]].copy()
    F["rank"] = range(1, len(F) + 1)
    F = F.merge(K[["qid", "impact", "impact_se", "reliability", "sel_rank"]], on="qid")
    F["overlap_with_earlier"] = [round(float(x[2]), 3) for x in fin]
    F["closest_earlier"] = [qids[x[3]] if x[3] >= 0 else "" for x in fin]
    F["redundancy"] = [round(float(x[4]), 3) for x in fin]
    for r in F.itertuples():
        say(f"  {r.rank:2}. impact {r.impact:+.2f}  rel {r.reliability:.2f}  max overlap {r.overlap_with_earlier:.2f}  "
            f"redundancy {r.redundancy:.2f}  {r.statement}")

    say()
    say(f"CURVE: identification with the first k final questions, k = 1..{len(F)}, "
        f"{len(tnames)} dev targets and {len(nnames)} dev null names")
    b1 = set(pd.read_csv(STAGE_DIR / "b1_en.tsv", sep="\t", usecols=["label"]).label.str.casefold())
    fq = F.qid.tolist()
    C = idf.run([(n, fq[:k]) for k in range(1, len(fq) + 1) for n in tnames + nnames], "curve")
    C["k"] = C.m
    C["b1_named"] = C.reply.str.casefold().isin(b1)
    curve = C.groupby(["k", "group"]).agg(correct=("correct", "mean"), named=("unknown", lambda u: 1 - u.mean()),
                                          b1_named=("b1_named", "mean")).round(3).reset_index()
    ct = curve[curve.group == "target"].set_index("k").correct
    cn = curve[curve.group == "null_name"].set_index("k")
    kmin = int(ct[ct >= 0.95 * ct.max()].index.min())
    for k in ct.index:
        say(f"  k={k:2}  targets {ct[k]:.0%}   nulls named {cn.named[k]:.0%} (a B1 person {cn.b1_named[k]:.0%})")
    say(f"  suggested minimum: k = {kmin} reaches 95% of the best target accuracy ({ct.max():.0%})")

    P["status"] = "not selected"
    P.loc[P.bad_answers > 0.05, "status"] = "skipped: bad answers"
    P.loc[P.impact <= 0, "status"] = "no impact"
    P.loc[P.qid.isin(K.qid), "status"] = "versioned"
    P.loc[P.qid.isin(K[K.reliability < a.min_reliability].qid), "status"] = "versioned: low reliability"
    P.loc[P.qid.isin(F.qid), "status"] = "final"
    P = P.merge(K[["qid", "sel_rank", "reliability"]], on="qid", how="left")

    out = DISCOVER_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(F)}"
    out.mkdir(exist_ok=False)
    Q = V[V.qid.isin(F.qid)].merge(F[["qid", "rank", "impact", "impact_se", "reliability", "overlap_with_earlier",
                                      "closest_earlier", "redundancy"]], on="qid")
    Q = Q.rename(columns={"qid": "question_id"}).sort_values(["rank", "version"])
    Q[["question_id", "rank", "version", "statement", "impact", "impact_se", "reliability", "overlap_with_earlier",
       "closest_earlier", "redundancy"]].to_csv(
        out / "questions.tsv", sep="\t", index=False)
    M.to_csv(out / "mined.tsv", sep="\t", index=False)
    P.to_csv(out / "pool.tsv", sep="\t", index=False)
    pd.DataFrame(On, index=P.qid, columns=P.qid).round(3).to_csv(out / "overlap.tsv", sep="\t")
    pd.concat(cal + [R.assign(stage="identify")]).to_csv(out / "id_calls.tsv", sep="\t", index=False)
    curve.to_csv(out / "id_curve.tsv", sep="\t", index=False)
    C.to_csv(out / "id_curve_calls.tsv", sep="\t", index=False)
    V.merge(K[["qid", "reliability"]], on="qid").assign(final=lambda v: v.qid.isin(F.qid)).to_csv(
        out / "versions.tsv", sep="\t", index=False)
    pd.concat([A.assign(stage="pool"), AV.assign(stage="versions")]).to_csv(out / "answers.tsv", sep="\t", index=False)
    (out / "report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                   "sample_run": run.name, "new_llm_calls": llm.new, "m": m,
                                                   "suggested_minimum": kmin, "questions": len(F)}, indent=2))
    say(f"wrote {out}  ({llm.new:,} new LLM calls)")
    page = build_browser(out)
    say(f"wrote {page}")
    (out / "report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
