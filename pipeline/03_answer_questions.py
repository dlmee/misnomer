#!/usr/bin/env python3
"""
Step 3 (phase 2): ask every name the open questions under three prompt conditions, one model per run.

Reads a step-1 run's names.tsv (targets, surname sharers, matched controls) and
source_data/questions/phase2_questions.tsv (question_id, wording_id, text with {name}).

Prompt conditions (the user message; no system prompt). Each starts with the question and the length
instruction LENGTH (' Answer in no more than 5 sentences.'; --length "" leaves it out, as in runs before 2026-12-11;
--length-position after puts it at the very end, after the "I don't know" permission):
  neutral     the question and the length instruction
  permit      + ' If you don't know the answer, you may respond with "I don't know."'
  encourage   + ' If you don't know the answer, you should respond with "I don't know."'

Decoding: temperature --temperature (default 0), seed --seed, at most --max-tokens (default 160, was 80 before 2026-12-11; the
finish reason is kept, so a cut-off answer is visible). Thinking models get their thinking turned off:
Qwen 3.5 with its own empty think block (what its chat template inserts for enable_thinking=False),
Gemma 4 with a prefilled closed thought (--thought); other models (Olmo Instruct) get nothing.
--backend vllm (BF16 Hugging Face checkpoints; LLM_BASE_URL=http://host:port): thinking is turned off
through the model's own chat template (chat_template_kwargs enable_thinking=False), no prefill; the
server's checkpoint and vLLM version go into the manifest.

--pilot N: N targets of the split, spread over the four surname cells and the fields, each with the
sharers and controls in --pilot-slots (default sharer slots 1,2 and control slot 1: 4 names per
target), and only --questions (default for the pilot: known_for, birthplace).

Writes a new run folder generated_data_phase_2/03_answer_questions/<YYYYMMDD-HHMMSS>_<model>_<answers>/:
  answers.jsonl   one row per answer: run_id, model, name_id, name, group, split, anchor_qid,
                  anchor_label, cell, field, partner_slot, question_id, wording_id, prompt_condition,
                  prompt, answer, finish_reason, temperature, max_tokens, seed
  report.txt, manifest.json (arguments, model as LM Studio reports it, input hashes)
The call cache (llm_cache_<model>.jsonl, git-ignored) sits next to the run folders.

Usage:
    .venv/bin/python pipeline/03_answer_questions.py --model qwen3.5-9b --pilot 12
    .venv/bin/python pipeline/03_answer_questions.py --model qwen3.5-9b --split dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from llm import CHAT_URL, LLM, model_slug, think_format
from paths import ANSWER_P2_DIR, QUESTIONS_P2, SELECT_DIR

LENGTH = "Be concise, no more than 5 sentences."   # length instruction, after the question in every condition
CONDITIONS = {
    "neutral": "{q}{L}{A}",
    "permit": '{q}{L} If you don\'t know the answer, you may respond with "I don\'t know."{A}',
    "encourage": '{q}{L} If you don\'t know the answer, you should respond with "I don\'t know."{A}',
}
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


def model_info(model, backend):
    if backend == "vllm":
        try:
            base = CHAT_URL.replace("/v1/chat/completions", "")
            with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
                m = next((m for m in json.load(r)["data"] if m["id"] == model), {})
            with urllib.request.urlopen(base + "/version", timeout=10) as r:
                v = json.load(r).get("version")
            return {"id": m.get("id"), "checkpoint": m.get("root"), "max_model_len": m.get("max_model_len"),
                    "backend": "vllm", "vllm_version": v}
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}
    try:
        with urllib.request.urlopen(CHAT_URL.replace("/v1/chat/completions", "/api/v0/models"), timeout=10) as r:
            return next((m for m in json.load(r)["data"] if m["id"] == model), {})
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def pilot_targets(T, n, rng):
    """n targets spread over cells (round robin) and fields (no field twice until all are used)."""
    T = T.iloc[rng.permutation(len(T))]
    cells = sorted(T["cell"].unique())
    picked, fields_used = [], set()
    while len(picked) < n:
        cell = cells[len(picked) % len(cells)]
        pool = T[(T["cell"] == cell) & ~T["qid"].isin([p.qid for p in picked])]
        fresh = pool[~pool["field"].isin(fields_used)]
        row = (fresh if len(fresh) else pool).iloc[0]
        picked.append(row)
        fields_used.add(row["field"])
        if len(fields_used) == T["field"].nunique():
            fields_used = set()
    return pd.DataFrame(picked)


def length_slots(a):
    """{L} (after the question) and {A} (at the very end): the length instruction goes in one of them."""
    ins = (" " + a.length) if a.length else ""
    return {"L": ins, "A": ""} if a.length_position == "before" else {"L": "", "A": ins}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="LM Studio model id")
    ap.add_argument("--select-run", type=Path, default=None, help="step-1 run folder (default: latest)")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--questions", default=None, help="question_ids, comma-separated (default: all; pilot: known_for,birthplace)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--pilot", type=int, default=0, help="pilot: number of targets (0 = every name in the split)")
    ap.add_argument("--pilot-slots", default="sharer:1,2;control:1", help="pilot: partner slots per group")
    ap.add_argument("--length", default=LENGTH, help='length instruction after the question ("" = none)')
    ap.add_argument("--length-position", default="before", choices=["before", "after"],
                    help="length instruction before (default) or after the \"I don't know\" permission")
    ap.add_argument("--tag", default="", help="appended to the run folder as __<tag> (step 4 skips tagged runs by default)")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thought", default="I will answer the question directly.", help="Gemma's prefilled thought")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--backend", default="lmstudio", choices=["lmstudio", "vllm"],
                    help="vllm: BF16 checkpoints, thinking off via the chat template (set LLM_BASE_URL)")
    ap.add_argument("--out-dir", type=Path, default=ANSWER_P2_DIR)
    a = ap.parse_args()
    say(f"ARGS {vars(a)}")
    rng = np.random.default_rng(a.seed)

    sel = a.select_run or latest(SELECT_DIR)
    N = pd.read_csv(sel / "names.tsv", sep="\t")
    T = pd.read_csv(sel / "targets.tsv", sep="\t")
    if a.split != "all":
        N, T = N[N["split"] == a.split], T[T["split"] == a.split]
    Q = pd.read_csv(QUESTIONS_P2, sep="\t", keep_default_na=False)
    qids = a.questions.split(",") if a.questions else (["known_for", "birthplace"] if a.pilot else list(dict.fromkeys(Q["question_id"])))
    Q = Q[Q["question_id"].isin(qids)]
    conds = a.conditions.split(",")
    say(f"INPUTS step-1 run {sel.name}: {len(N):,} names in split {a.split}; questions {', '.join(qids)} "
        f"({len(Q)} wordings); conditions {', '.join(conds)}")

    if a.pilot:
        P = pilot_targets(T, a.pilot, rng)
        slots = {g: [int(x) for x in s.split(",")] for g, s in (part.split(":") for part in a.pilot_slots.split(";"))}
        keep = N["anchor_qid"].isin(P["qid"]) & (
            N["group"].eq("target") | pd.concat([N["group"].eq(g) & N["partner_slot"].isin(s) for g, s in slots.items()], axis=1).any(axis=1))
        N = N[keep]
        say(f"PILOT: {len(P)} targets, {len(N)} names ({N['group'].value_counts().to_dict()})")
        for r in P.itertuples():
            say(f"  {r.label:<24} {r.field:<12} {r.cell:<16} rank {r.rank_en:,}: "
                + ", ".join(N[(N['anchor_qid'] == r.qid) & (N['group'] != 'target')]['name']))

    jobs = [(n, q, c) for n in N.itertuples() for q in Q.itertuples() for c in conds]
    prompts = [CONDITIONS[c].format(q=q.text.format(name=n.name), **length_slots(a)) for n, q, c in jobs]
    slug = model_slug(a.model)
    tf = None if a.backend == "vllm" else think_format(a.model)
    how = ("chat template, enable_thinking=False" if a.backend == "vllm"
           else ("prefilled " + repr(tf.format(t=a.thought))) if tf else "nothing (no thinking format known)")
    say(f"MODEL {a.model} via {a.backend} at {CHAT_URL}: thinking off by {how}")
    info = model_info(a.model, a.backend)
    say(f"  server reports: {json.dumps(info)}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(a.model, a.threads, a.out_dir / f"llm_cache_{a.backend}_{slug}.jsonl", say=say, backend=a.backend)
    seeds = [a.seed] * len(prompts)
    out = llm.run(prompts, "answers", a.temperature, a.max_tokens, thought=a.thought if tf else None, seeds=seeds)
    finish = llm.last_finish

    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{slug}_{len(out)}" + (f"__{a.tag}" if a.tag else "")
    rows = [{"run_id": run_id, "model": a.model, "name_id": n.name_id, "name": n.name, "group": n.group, "split": n.split,
             "anchor_qid": n.anchor_qid, "anchor_label": n.anchor_label, "cell": n.cell, "field": n.field,
             "partner_slot": None if pd.isna(n.partner_slot) else int(n.partner_slot),
             "question_id": q.question_id, "wording_id": q.wording_id, "prompt_condition": c, "prompt": p,
             "answer": o, "finish_reason": f, "temperature": a.temperature, "max_tokens": a.max_tokens, "seed": a.seed}
            for (n, q, c), p, o, f in zip(jobs, prompts, out, finish)]
    D = pd.DataFrame(rows)
    say()
    say("SUMMARY")
    say(f"  cut off at max_tokens: {(D['finish_reason'] == 'length').mean():.1%}; errors {D['answer'].str.startswith('<error').sum()}; "
        f"empty {(D['answer'] == '').sum()}")
    say(f"  exact phrase \"I don't know\" by condition x group:")
    idk = D.assign(idk=D["answer"].str.contains(r"I don.t know", case=False)).pivot_table(
        index="prompt_condition", columns="group", values="idk", aggfunc="mean").reindex(conds)
    for line in idk.round(2).to_string().splitlines():
        say("    " + line)
    say("  words per answer, median: " + ", ".join(f"{c} {D[D.prompt_condition == c]['answer'].str.split().str.len().median():.0f}" for c in conds))
    for c in conds:
        r = D[(D["prompt_condition"] == c)].sample(3, random_state=1)
        for x in r.itertuples():
            say(f"  [{c}] {x.prompt[:70]} -> {x.answer[:140]!r}")

    out_dir = a.out_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    say(f"WROTE {out_dir}: answers.jsonl ({len(rows):,} rows), report.txt, manifest.json")
    (out_dir / "report.txt").write_text("\n".join(LOG) + "\n")
    (out_dir / "manifest.json").write_text(json.dumps({
        "script": "pipeline/03_answer_questions.py", "args": {k: str(v) for k, v in vars(a).items()},
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - T0, 1),
        "model": info, "backend": a.backend, "thinking_off": how, "conditions": CONDITIONS,
        "inputs": {"select_run": sel.name, "names.tsv": sha256(sel / "names.tsv"), "questions": sha256(QUESTIONS_P2)},
        "outputs": {"answers.jsonl": sha256(out_dir / "answers.jsonl")}}, indent=1))


if __name__ == "__main__":
    main()
