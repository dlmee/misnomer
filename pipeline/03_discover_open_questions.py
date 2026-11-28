#!/usr/bin/env python3
"""
Step 3: discover the open questions, on dev only. Test is never read.

Stages (all LLM calls are cached in generated_data/03_discover_open_questions/llm_cache.jsonl, so a
rerun only pays for new calls):
  1 MINE      --mine responses (seed --seed). Each shows the model one random dev name and --shots random
              seed statements (source_data/infobox/infobox_open_fields.tsv) filled with that name, and
              asks for --per-response new statements that make sense for anyone, famous or not.
              The name is turned back into {x}; a statement needs exactly one blank "_".
  2 POOL      Seeds + mined statements, embedded (bge) and merged when nearly the same text
              (cosine >= --text-merge). The --pool largest merged groups (seeds always kept) go on.
  3 ANSWER    Every pool question, answered greedily (temperature 0) for a dev sample of --people
              targets, --people null names and --people semi-nulls.
    SCORE     answers embedded (bge). For question q and person p, a_qp is the answer embedding.
              signal(q)     = 1 - mean cos(a_qp, a_qp') over pairs of targets: answers differ by person.
              overlap(q, r) = mean_p cos(a_qp, a_rp) - mean_{p != p'} cos(a_qp, a_rp'): q and r give
                              the same answer for the same person beyond chance. Questions that
                              belong together are grouped by overlap (average linkage, --keep groups);
                              each group keeps its highest-signal question.
  4 VERSIONS  The model rewrites each kept question --versions - 1 times (same meaning, one blank);
              the original is version 1. All versions answered for the same sample.
              reliability(q) = mean overlap between its versions (they agree for the same person).
  5 FREEZE    The --final questions with the best z(signal) + z(reliability) -> questions.tsv.

Writes generated_data/03_discover_open_questions/<YYYYMMDD-HHMMSS>_<final>/:
  mined.tsv        every mined statement, with the response it came from
  pool.tsv         merged pool, with how often each was mined
  scores.tsv       pool questions: signal, group, kept; overlap.tsv: pairwise overlap
  versions.tsv     kept questions x versions, with reliability
  questions.tsv    the frozen set: question_id, version, statement (+ scores)
  answers.tsv      every answer used
  report.txt, manifest.json

Usage:
    .venv/bin/python pipeline/03_discover_open_questions.py
    .venv/bin/python pipeline/03_discover_open_questions.py --mine 1000 --people 50 --pool 150 --keep 35 --final 25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from paths import DISCOVER_DIR, SAMPLE_DIR, SOURCE_DIR

CHAT_URL = "http://172.17.96.1:1234/v1/chat/completions"
EMBED_URL = "http://172.17.96.1:1234/v1/embeddings"
EMBED_MODEL = "text-embedding-bge-base-en-v1.5"
SEEDS = SOURCE_DIR / "infobox" / "infobox_open_fields.tsv"
CACHE = DISCOVER_DIR / "llm_cache.jsonl"

# Closed thinking block, prefilled: gemma otherwise thinks and runs out of tokens (see the smoke test).
THINK = "<|channel>thought\n{t}<channel|>"
ANSWER_SYSTEM = "Complete the sentence by filling in the blank. Reply with only the words that fill the blank."
ANSWER_THOUGHT = "I will reply with only the words that fill the blank, nothing else."
MINE_PROMPT = """Here are fill-in-the-blank statements about {name}:

{shots}

Write {n} new fill-in-the-blank statements about {name}, each about a different aspect of a person than the ones above.
Every statement must make sense for anyone, famous or not, and must not need knowing who {name} is.
Use {name} once and _ once as the blank. One statement per line, nothing else."""
VERSION_PROMPT = """Rewrite this fill-in-the-blank statement {n} different ways. Keep the meaning, keep {{x}} for the person, keep exactly one blank _.

{stmt}

One rewrite per line, nothing else."""

T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


# ---------------------------------------------------------------- LLM + embeddings

class LLM:
    def __init__(self, model, threads):
        self.model, self.threads, self.lock = model, threads, threading.Lock()
        self.cache = {}
        if CACHE.exists():
            for line in CACHE.open(encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["out"]
        self.new = 0

    def _one(self, body):
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        req = urllib.request.Request(CHAT_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        for i in range(3):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = (json.load(r)["choices"][0]["message"]["content"] or "").strip()
                break
            except Exception as e:  # noqa: BLE001
                if i == 2:
                    return f"<error: {e}>"
                time.sleep(2)
        with self.lock:
            self.cache[key] = out
            self.new += 1
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "out": out}, ensure_ascii=False) + "\n")
        return out

    def run(self, prompts, what, temperature, max_tokens, system=None, thought=None, seeds=None):
        """prompts: list of user strings. seeds: per-prompt sampling seeds (for temperature > 0)."""
        bodies = []
        for i, p in enumerate(prompts):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
            if thought:
                msgs.append({"role": "assistant", "content": THINK.format(t=thought)})
            b = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens, "messages": msgs}
            if seeds is not None:
                b["seed"] = int(seeds[i])
            bodies.append(b)
        n, done, out = len(bodies), 0, [None] * len(bodies)
        say(f"  {what}: {n:,} calls ({sum(1 for b in bodies if self._key(b) in self.cache):,} cached)")
        t = time.time()
        with ThreadPoolExecutor(self.threads) as ex:
            futs = {ex.submit(self._one, b): i for i, b in enumerate(bodies)}
            for f in futs:
                out[futs[f]] = f.result()
                done += 1
                if done % max(1, n // 10) == 0 or done == n:
                    say(f"    {done:,}/{n:,}  ({done / max(time.time() - t, 1e-9):.1f}/s)")
        err = sum(o.startswith("<error") for o in out)
        if err:
            say(f"  !! {err} calls failed")
        return out

    @staticmethod
    def _key(b):
        return hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()


def embed(texts, batch=128):
    uniq = sorted(set(texts))
    vec = {}
    for i in range(0, len(uniq), batch):
        chunk = [u or "(empty)" for u in uniq[i:i + batch]]
        body = json.dumps({"model": EMBED_MODEL, "input": chunk}).encode()
        req = urllib.request.Request(EMBED_URL, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            for u, e in zip(uniq[i:i + batch], sorted(json.load(r)["data"], key=lambda e: e["index"])):
                vec[u] = e["embedding"]
    E = np.array([vec[t] for t in texts], dtype=np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


# ---------------------------------------------------------------- stages

BLANK = re.compile(r"_+")


def to_template(line, name):
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
    if name not in s:
        return None
    s = BLANK.sub("_", s.replace(name, "{x}"))
    if s.count("_") != 1 or s.count("{x}") != 1 or len(s) > 140:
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
    say(f"  {len(M):,} statements kept, {bad:,} lines dropped (no name, not one blank, too long); "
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
    say(f"  empty answers: {(A.answer == '').mean():.1%}; leaked over 12 words: "
        f"{(A.answer.str.split().str.len() > 12).mean():.1%}")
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


def signal(X, is_target):
    """1 - mean cosine between the answers of two different targets."""
    T = X[:, is_target]
    n = T.shape[1]
    tot = np.einsum("qd,qd->q", T.sum(1), T.sum(1))
    return 1 - (tot - n) / (n * (n - 1))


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
    ap.add_argument("--keep", type=int, default=35, help="answer groups kept for versions")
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
    llm = LLM(a.model, a.threads)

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
                        for g in ("target", "null_name", "semi_null")])[["name", "group"]]
    names, is_t = people.name.tolist(), (people.group == "target").to_numpy()
    A = answer(llm, P.rename(columns={"qid": "key"}), people, "answering the pool")
    X = answer_tensor(A, P.qid, names)
    P["signal"] = signal(X, is_t)
    O = overlap_matrix(X)
    Dq = np.clip(O.max() - O, 0, None)
    np.fill_diagonal(Dq, 0)
    P["group"] = fcluster(linkage(squareform(Dq, checks=False), "average"), a.keep, "maxclust")
    P["kept"] = P.qid.isin(P.sort_values("signal", ascending=False).groupby("group").head(1).qid)
    K = P[P.kept].sort_values("signal", ascending=False)
    say(f"  signal: median {P.signal.median():.3f}; {P.group.nunique()} answer groups")
    say("  groups that belong together (largest first):")
    for g, grp in sorted(P.groupby("group"), key=lambda x: -len(x[1]))[:12]:
        say(f"    [{len(grp)}] " + " | ".join(grp.sort_values("signal", ascending=False).statement.head(4)))

    V = versions(llm, K, a)
    say()
    say(f"ANSWER VERSIONS: {len(V)} statements x {len(people)} people")
    V["key"] = V.qid + "_v" + V.version.astype(str)
    AV = answer(llm, V, people, "answering versions")
    XV = answer_tensor(AV, V.key, names)
    OV = overlap_matrix(XV)
    rel = {}
    for q, idx in V.groupby("qid").indices.items():
        sub = OV[np.ix_(idx, idx)]
        rel[q] = sub[~np.eye(len(idx), dtype=bool)].mean() if len(idx) > 1 else np.nan
    K = K.assign(reliability=K.qid.map(rel))
    z = lambda s: (s - s.mean()) / s.std()
    K["score"] = z(K.signal) + z(K.reliability.fillna(K.reliability.min()))
    full = V.groupby("qid").size() >= a.versions
    K["final"] = K.qid.isin(K[K.qid.map(full)].nlargest(a.final, "score").qid)
    F = K[K.final].sort_values("score", ascending=False)

    say()
    say(f"FREEZE: {len(F)} questions x {a.versions} versions")
    for r in K.sort_values("score", ascending=False).itertuples():
        say(f"  {'KEEP' if r.final else 'drop'}  sig {r.signal:.3f}  rel {r.reliability:.3f}  {r.statement}")

    out = DISCOVER_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(F)}"
    out.mkdir(exist_ok=False)
    Q = V[V.qid.isin(F.qid)].merge(F[["qid", "signal", "reliability", "score"]], on="qid")
    Q = Q.rename(columns={"qid": "question_id"})[["question_id", "version", "statement", "signal", "reliability", "score"]]
    Q.to_csv(out / "questions.tsv", sep="\t", index=False)
    M.to_csv(out / "mined.tsv", sep="\t", index=False)
    P.to_csv(out / "pool.tsv", sep="\t", index=False)
    pd.DataFrame(O, index=P.qid, columns=P.qid).round(4).to_csv(out / "overlap.tsv", sep="\t")
    V.merge(K[["qid", "reliability", "final"]], on="qid").to_csv(out / "versions.tsv", sep="\t", index=False)
    pd.concat([A.assign(stage="pool"), AV.assign(stage="versions")]).to_csv(out / "answers.tsv", sep="\t", index=False)
    (out / "report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                   "sample_run": run.name, "new_llm_calls": llm.new,
                                                   "questions": len(F)}, indent=2))
    say(f"wrote {out}  ({llm.new:,} new LLM calls)")


if __name__ == "__main__":
    main()
