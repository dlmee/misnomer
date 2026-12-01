#!/usr/bin/env python3
"""
Step 4: ask every test name the frozen questions from step 3.

Reads the latest step 3 run's questions.tsv (or --questions) and the step 2 run that step 3 used (its
manifest's sample_run, or --sample-run). Every name of --split (default test) in --groups gets every
question x version, --samples times. Prompt, prefill, temperature and max tokens are the same as step 3's
answering (pipeline/llm.py), so dev and test answers are comparable.

All calls are cached in generated_data/04_answer_questions/llm_cache.jsonl: stop it any time, and a rerun
picks up where it left off. Calls go in chunks of --chunk so progress and memory stay small.

  --probe      speed test only: 200 uncached calls at 4, 8, 16, 32 parallel requests, then exit. Raise
               LM Studio's parallel setting first, then set --threads from the best rate.
  --limit N    only the first N names per group (smoke test).

--model picks the LM Studio model (default gemma-4-e4b). Thinking is skipped with a prefilled closed thinking
block in the model's own format (llm.THINK_FORMATS); each non-default model gets its own cache file.

Writes generated_data/04_answer_questions/<YYYYMMDD-HHMMSS>_<answers>_<model>/:
  answers.tsv    one row per answer: name_id, group, split, name, question_id, rank, version, sample, answer, flag
                 (flag: empty / leak / "")
  report.txt     counts, speed, empty and leak rates per group
  manifest.json  arguments, inputs (step 2 and 3 runs, file hashes), counts

Usage:
    .venv/bin/python pipeline/04_answer_questions.py --probe
    .venv/bin/python pipeline/04_answer_questions.py --threads 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from llm import (ANSWER_MAX_TOKENS, ANSWER_THOUGHT, LEAK, LLM, REFUSAL, answer_system, clean_answer, is_claude,
                 model_slug, think_format)
from paths import ANSWER_DIR, DISCOVER_DIR, SAMPLE_DIR

DEFAULT_MODEL = "google/gemma-4-e4b"


def cache_for(model):
    """gemma keeps the original cache file; other models get their own."""
    return ANSWER_DIR / ("llm_cache.jsonl" if model == DEFAULT_MODEL else f"llm_cache_{model_slug(model)}.jsonl")
GROUPS = ["target", "entourage", "semi_null", "null_name", "competition"]
T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latest(parent):
    return sorted(d for d in parent.iterdir() if d.is_dir() and d.name[:8].isdigit())[-1]


def probe(model, Q, N, rng):
    say("PROBE: 200 uncached calls per setting (nothing is written)")
    names = N.name.sample(200, random_state=1).tolist()
    stm = Q.statement.sample(200, replace=True, random_state=2).tolist()
    prompts = [s.replace("{x}", n) for s, n in zip(stm, names)]
    best = None
    for t in (4, 8, 16, 32):
        llm = LLM(model, t, cache_for(model), lambda *_: None, use_cache=False)
        t0 = time.time()
        llm.run(prompts, "probe", 0.0, ANSWER_MAX_TOKENS, system=answer_system(model), thought=ANSWER_THOUGHT)
        rate = len(prompts) / (time.time() - t0)
        say(f"  threads {t:2}: {rate:5.1f} answers/s")
        best = max(best or (0, 0), (rate, t))
    say(f"  best: --threads {best[1]} ({best[0]:.1f}/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=None, help="questions.tsv (default: latest step 3 run)")
    ap.add_argument("--sample-run", type=Path, default=None, help="step 2 run (default: the one step 3 used)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--samples", type=int, default=1, help="answers per prompt (> 1 needs --temperature > 0)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="LM Studio model id")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=20000, help="calls per chunk")
    ap.add_argument("--limit", type=int, default=0, help="first N names per group (smoke test)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--seed", type=int, default=4)
    a = ap.parse_args()
    if a.samples > 1 and a.temperature == 0:
        ap.error("--samples > 1 gives identical answers at --temperature 0")

    qfile = a.questions or latest(DISCOVER_DIR) / "questions.tsv"
    qrun = qfile.parent
    srun = a.sample_run or SAMPLE_DIR / json.loads((qrun / "manifest.json").read_text())["sample_run"]
    Q = pd.read_csv(qfile, sep="\t")
    N = pd.read_csv(srun / "names.tsv", sep="\t", keep_default_na=False, na_values=[""])
    groups = a.groups.split(",")
    N = N[(N.split == a.split) & N.group.isin(groups)]
    if a.limit:
        N = N.groupby("group", group_keys=False).head(a.limit)
    say(f"STEP 4: {a.split} names of {srun.name} x questions of {qrun.name}; model {a.model}")
    th = think_format(a.model)
    if is_claude(a.model):
        say("  thinking: disabled through the API; temperature and seeds not accepted (default sampling)")
        say(f"  system prompt: {answer_system(a.model)!r}")
    else:
        say(f"  thinking: {'skipped with prefill ' + repr(th.format(t='...')) if th else 'no prefill known for this model'}")
    say(f"  questions: {Q.question_id.nunique()} x {Q.version.nunique()} versions = {len(Q)} statements")
    say("  names: " + ", ".join(f"{g} {(N.group == g).sum():,}" for g in groups) + f"; total {len(N):,}")
    ANSWER_DIR.mkdir(parents=True, exist_ok=True)
    if a.probe:
        return probe(a.model, Q, N, np.random.default_rng(a.seed))

    total = len(N) * len(Q) * a.samples
    say(f"  {total:,} answers ({len(Q) * a.samples} per name), {a.threads} parallel requests")
    llm = LLM(a.model, a.threads, cache_for(a.model), say)
    say(f"  cache: {len(llm.cache):,} calls")

    # one job per (name, statement, sample); names stay together so a stopped run leaves whole names done
    jobs = [(r.name_id, r.group, r.name, q.question_id, q.rank, q.version, q.statement, s)
            for r in N.itertuples() for q in Q.itertuples() for s in range(a.samples)]
    out, t0 = [], time.time()
    for c in range(0, len(jobs), a.chunk):
        part = jobs[c:c + a.chunk]
        say()
        say(f"CHUNK {c // a.chunk + 1}/{(len(jobs) - 1) // a.chunk + 1}: answers {c + 1:,}-{c + len(part):,}")
        seeds = [a.seed * 1000 + j[7] for j in part] if a.temperature > 0 else None
        out += llm.run([j[6].replace("{x}", j[2]) for j in part], "answering", a.temperature, ANSWER_MAX_TOKENS,
                       system=answer_system(a.model), thought=ANSWER_THOUGHT, seeds=seeds)
        done = c + len(part)
        rate = done / max(time.time() - t0, 1e-9)
        say(f"  overall {done:,}/{len(jobs):,}; about {(len(jobs) - done) / rate / 60:.0f} min left at {rate:.1f}/s")

    A = pd.DataFrame(jobs, columns=["name_id", "group", "name", "question_id", "rank", "version", "statement", "sample"])
    A.insert(2, "split", a.split)
    A["answer"] = [clean_answer(o) for o in out]
    A["flag"] = np.select([A.answer == "", A.answer.str.startswith("<error"), A.answer.str.contains(REFUSAL),
                           A.answer.str.contains(LEAK)], ["empty", "error", "refusal", "leak"], "")
    say()
    say("CHECKS per group: empty, refusals, leaked reasoning, errors, mean words")
    S = A.groupby("group").agg(answers=("answer", "size"), empty=("flag", lambda f: (f == "empty").mean()),
                               refusal=("flag", lambda f: (f == "refusal").mean()),
                               leak=("flag", lambda f: (f == "leak").mean()),
                               error=("flag", lambda f: (f == "error").mean()),
                               words=("answer", lambda x: x.str.split().str.len().mean()))
    for line in S.round(4).to_string().splitlines():
        say("    " + line)

    run = ANSWER_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(A)}_{model_slug(a.model)}"
    run.mkdir(exist_ok=False)
    A.drop(columns="statement").to_csv(run / "answers.tsv", sep="\t", index=False)
    (run / "report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()}, "model": a.model, "thinking_prefill": th,
        "system_prompt": answer_system(a.model), "questions_run": qrun.name, "sample_run": srun.name,
        "inputs": {"questions.tsv": sha256(qfile), "names.tsv": sha256(srun / "names.tsv")},
        "names": len(N), "statements": len(Q), "answers": len(A), "new_llm_calls": llm.new,
        "outputs": {"answers.tsv": sha256(run / "answers.tsv")}}, indent=2))
    say(f"wrote {run}  ({llm.new:,} new LLM calls)")


if __name__ == "__main__":
    main()
