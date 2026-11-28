#!/usr/bin/env python3
"""
Test 6: reliable attribute probabilities for one person from Gemma's logits.

Batch design (decided 2026-11-20). Gemma has no multi-digit number tokens (only 0-9), and LM Studio
returns at most 20 alternatives per position, so each prompt shows exactly 10 options labelled with
the single-token digits 0-9: 9 attributes plus "none of the above" (NOTA), all shuffled. One call
reads all ten probabilities exactly.

Score. In each batch, an attribute's log-odds against NOTA, log P(attr)/P(NOTA), uses NOTA as the
shared yardstick, so batches can be compared. Digit (label) bias is removed by fitting, over every
call c, option o and digit d:
    log P(o at d in c) = alpha_c + beta_o + delta_d
which is exact for a softmax whose logit is beta_o + delta_d. The corrected score of an attribute is
beta_attr - beta_NOTA; p_vs_nota = sigmoid(score) is the chance it is picked over NOTA head to head.
As a check, the same passes are run once for a content-free name ("N/A"), whose digit preferences
should match the fitted delta.

The earlier design (labels 00-99 read as a two-digit tree) is archived in archive/method_tests/step1tree_*.

Steps (each writes its own bookkeeping in generated_data/adhoc/):
  1  top 99 attributes, --passes reshuffles into 11 batches of 9 + NOTA; is each score stable?
  2  10 probes spread over step 1's ranking, embedded among 89 fillers ranked 100-188 by people;
     if NOTA is a fixed yardstick, the probes keep their step 1 scores
  3  same 99 attributes and same batches as step 1, but the model writes the digits of all options
     that apply (temperature 1); aggregated selection rates vs step 1's logit scores

Writes  generated_data/adhoc/step1_calls.jsonl       one line per call: person, pass, batch, the ten options with
                                        digit and probability, label mass, tokens, seconds
        generated_data/adhoc/step1_scores.tsv        one row per attribute: corrected score, p_vs_nota, raw mean
                                        log-odds, sd, wins, observations, split-half scores
        generated_data/adhoc/step1_digit_bias.tsv    fitted digit effect, and the one seen for the content-free name
        generated_data/adhoc/step1_report.txt        readable summary: results, stability, metadata
        generated_data/adhoc/step1_manifest.json     everything above as data, plus prompts, settings and hashes
        generated_data/adhoc/step3_*                 calls (raw reply, parsed digits), scores (selection rate per
                                        attribute next to its step 1 score), report, manifest
        generated_data/adhoc/step1_all_*, step3_all_* steps 1 and 3 over every attribute with >= 25 people (--set all25)
        generated_data/adhoc/step1_final_<person>_*, step3_final_<person>_*  steps 1 and 3 over the cleaned list
                                     (--set final), one set of files per --person
        generated_data/adhoc/step2_*                 the same for step 2, plus step2_probes.tsv (probe scores in
                                        step 1 vs step 2); step 2 reads step1_scores.tsv

    python pipeline/profiler.py --step 1
    python pipeline/profiler.py --step 1 --person "Donald J. Trump" --passes 20
    python pipeline/profiler.py --step 2
    python pipeline/profiler.py --step 3
    python pipeline/profiler.py --step 1 --set all25   # then --step 3 --set all25
    python pipeline/profiler.py --step 1 --set final --person "Jesus Christ" --workers 16

--workers > 1 is ~3-5x faster. Sequential runs are bit-for-bit repeatable; concurrent ones are not
(LM Studio batching moves logprobs by ~0.07 on average, scores by ~0.04, against ~0.47 between halves
of a 20-pass run; score correlation with a sequential run 0.9996). Halves cost no extra calls: they
are refits of the same passes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from paths import ADHOC_DIR, ATTRIBUTES_DIR

OUT = ADHOC_DIR
URL = "http://172.17.96.1:1234/v1"
MODEL = "google/gemma-4-e4b"
PREFILL = "<|channel>thought\nOne digit.<channel|>"   # Gemma's native thinking block, so it does not think
SYSTEM = "Answer with only the digit of the option. No words, no explanation."
QUESTION = "Which one of these best describes {x}?\n\n{listing}\n\nAnswer with only its digit."
NOTA = "none of the above"
DIGITS = "0123456789"
FLOOR = math.log(1e-9)   # log-prob for a digit not in the top 20 (recorded as missing)
CONTENT_FREE = "N/A"
# step 3: the model writes the digits of every option that applies (a generation, not a logit read)
SELECT_SYSTEM = "Answer with only the digits of the options, separated by commas. No words, no explanation."
SELECT_QUESTION = ("Which of these describe {x}?\n\n{listing}\n\nAnswer with the digits of all that apply, "
                   "separated by commas. If none apply, answer with the digit of \"none of the above\".")
SELECT_PREFILL = "<|channel>thought\nDigits only.<channel|>"
# --select-mode confirm: no NOTA; a fixed "confirm selection" option at digit 1 ends the answer
CONFIRM = "confirm selection"
CONFIRM_DIGIT = 1
CONFIRM_SYSTEM = ("Answer with only the digits of the options, separated by commas. No words, no explanation. "
                  "Always finish with 1 (confirm selection).")
CONFIRM_QUESTION = ("Which of these describe {x}?\n\n{listing}\n\nSelect any that apply by writing their digits, "
                    "separated by commas, and always finish with 1 (confirm selection). If none apply, answer just 1.")
SELECT_MODE = "nota"   # set from --select-mode
RETRIES = 0            # set from --retries: extra tries for a step 3 call that is broken
ON_RECORD = None       # optional callback(step, record) as each call finishes (live_server.py); may raise to cancel
# leading run of single digits with a separator between each; "1,6,71,6" -> "1,6,7" (the list repeating)
LEAD_ANSWER = re.compile(r"\s*(\d(?:[\s,;]+\d)*)")
# full-distribution sampling: no top-k/top-p/min-p truncation, no repeat penalty
SELECT_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0, "max_tokens": 40}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def next_token(messages, prefill, timeout=120):
    """Top-20 log-probs of the next token after the prefill, plus usage. LM Studio returns no logprobs
    at max_tokens 1, and none when the likeliest token ends the turn; more tokens usually recovers
    them. repeat_penalty 1.0: the default penalty changes what is sampled from a numbered list."""
    tries = 0
    for max_tokens in (2, 6):
        body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "repeat_penalty": 1.0,
                "logprobs": True, "top_logprobs": 20,
                "messages": [*messages, {"role": "assistant", "content": prefill}]}
        req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        for attempt in range(3):
            tries += 1
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    resp = json.load(r)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        c = resp["choices"][0]
        if c.get("logprobs") and c["logprobs"].get("content"):
            lp = {t["token"]: t["logprob"] for t in c["logprobs"]["content"][0]["top_logprobs"]}
            return lp, resp.get("usage", {}), tries, c["message"].get("content", "")
    return None, resp.get("usage", {}), tries, c["message"].get("content", "")


def ask_batch(person, options):
    """options[d] is shown with digit d. Returns a call record (probabilities of all ten digits)."""
    listing = "\n".join(f"{d}. {o}" for d, o in enumerate(options))
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": QUESTION.format(x=person, listing=listing)}]
    t0 = time.time()
    lp, usage, tries, text = next_token(msgs, PREFILL)
    sec = time.time() - t0
    if lp is None:
        return {"ok": False, "seconds": round(sec, 3), "http_requests": tries, "usage": usage, "text": text}
    shown = DIGITS[:len(options)]   # the last batch of a set can be short
    logp = [lp.get(d, FLOOR) for d in shown]
    mass = sum(math.exp(x) for x in logp if x > FLOOR)
    return {"ok": True, "seconds": round(sec, 3), "http_requests": tries, "usage": usage, "text": text,
            "label_mass": round(mass, 6), "missing_digits": "".join(d for d in shown if d not in lp),
            "top_other": {k: round(v, 3) for k, v in sorted(lp.items(), key=lambda kv: -kv[1]) if k not in DIGITS}
                         if mass < 0.99 else {},
            "options": [{"digit": d, "option": o, "logp": logp[d], "p": math.exp(logp[d]) / mass if mass else 0.0}
                        for d, o in enumerate(options)]}


def generate(messages, prefill, seed, timeout=120):
    body = {"model": MODEL, **SELECT_SAMPLING, "seed": seed,
            "messages": [*messages, {"role": "assistant", "content": prefill}]}
    req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.load(r)
            c = resp["choices"][0]
            return c["message"].get("content") or "", c.get("finish_reason"), resp.get("usage", {}), attempt + 1
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def parse_select(text):
    """Leading run of single digits with separators. nota mode: the digits are the picks. confirm mode:
    the digits before the first CONFIRM_DIGIT are the picks; reaching it ends the answer."""
    m = LEAD_ANSWER.match(text)
    answer = m.group(1) if m else ""
    nums = [int(n) for n in re.findall(r"\d", answer)]
    trailing = text[m.end(1):].strip() if m else text.strip()
    confirmed = None
    if SELECT_MODE == "confirm":
        confirmed = CONFIRM_DIGIT in nums
        before = nums[:nums.index(CONFIRM_DIGIT)] if confirmed else nums
        picked = sorted(set(before) - {CONFIRM_DIGIT})
        after = nums[nums.index(CONFIRM_DIGIT) + 1:] if confirmed else []
    else:
        picked, after = sorted(set(nums)), []
    return answer, nums, picked, trailing, confirmed, after


def ask_select(person, options, call_seed):
    """options[d] is shown with digit d. The model lists the digits that apply. Only the leading answer
    is parsed (see parse_select); Gemma often runs on after it (commentary, JSON, the list repeated
    without a comma, e.g. "1,6,71,6,7"), which is kept as trailing text and never counted.
    A call is broken when it hits the token cap, glues a digit onto the list, has no digits, or (confirm
    mode) never confirms; it is asked again with a new seed, up to --retries more times. The last try is
    kept; first_try_ok records whether the first one was already fine."""
    listing = "\n".join(f"{d}. {o}" for d, o in enumerate(options))
    sysm, q = (CONFIRM_SYSTEM, CONFIRM_QUESTION) if SELECT_MODE == "confirm" else (SELECT_SYSTEM, SELECT_QUESTION)
    msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": q.format(x=person, listing=listing)}]
    t0 = time.time()
    attempts, http, usage_tot = [], 0, {}
    for k in range(RETRIES + 1):
        seed = call_seed if k == 0 else (call_seed + 7919 * k) % (2 ** 31)
        text, finish, usage, tries = generate(msgs, SELECT_PREFILL, seed)
        http += tries
        for key, v in usage.items():
            if isinstance(v, (int, float)):
                usage_tot[key] = usage_tot.get(key, 0) + v
        answer, nums, picked, trailing, confirmed, after = parse_select(text)
        broken = (finish == "length") or bool(trailing[:1].isdigit()) or not nums or (confirmed is False)
        attempts.append({"seed": seed, "text": text[:200], "finish_reason": finish, "broken": broken})
        if not broken:
            break
    sel = set(picked)
    return {"ok": True, "seconds": round(time.time() - t0, 3), "http_requests": http, "usage": usage_tot,
            "sample_seed": seed, "text": text, "finish_reason": finish, "answer": answer, "picked": picked,
            "trailing_text": trailing[:200], "repeated_digits": len(nums) - len(set(nums)),
            "glued_digit": bool(trailing[:1].isdigit()), "select_mode": SELECT_MODE, "confirmed": confirmed,
            "digits_after_confirm": after, "tries": len(attempts), "first_try_ok": not attempts[0]["broken"],
            "final_broken": attempts[-1]["broken"], "attempts": attempts if len(attempts) > 1 else [],
            "options": [{"digit": d, "option": o,
                         "selected": (bool(confirmed) if o == CONFIRM else d in sel)} for d, o in enumerate(options)]}


def top_attributes(n=None, min_people=None):
    raw = pd.read_csv(ATTRIBUTES_DIR / "attributes_raw.tsv", sep="\t", dtype=str, keep_default_na=False,
                      quoting=csv.QUOTE_NONE)
    a = raw[raw.answer != ""].groupby("answer").qid.nunique().sort_values(ascending=False, kind="stable")
    if min_people:
        a = a[a >= min_people]
    return list(a.index[:n] if n else a.index), a


WORKERS = 1  # set from --workers; calls in flight at once


def run_passes(person, attrs, passes, seed, fh, step, desc, mode="logits"):
    """Each pass: shuffle attributes into batches of 9, add NOTA, shuffle digits, ask each batch.
    The shuffles depend only on (seed, pass), so every step and mode sees identical batches. With
    --workers > 1 the calls run concurrently; records are still written in (pass, batch) order."""
    jobs = []
    for ps in range(passes):
        rng = random.Random(f"{seed}-{ps}")
        order = attrs[:]
        rng.shuffle(order)
        for b in range(0, len(order), 9):
            options = order[b:b + 9] + [NOTA]
            rng.shuffle(options)
            jobs.append((ps, b, options))

    def one(job):
        ps, b, options = job
        if mode == "select" and SELECT_MODE == "confirm":  # same 9 attributes; confirm fixed at digit 1
            rest = [o for o in options if o != NOTA]
            options = rest[:CONFIRM_DIGIT] + [CONFIRM] + rest[CONFIRM_DIGIT:]
        res = (ask_batch(person, options) if mode == "logits"
               else ask_select(person, options, int(hashlib.sha256(f"{seed}-{ps}-{b}".encode()).hexdigest()[:8], 16)))
        rec = {"step": step, "person": person, "pass": ps, "batch": b // 9, "seed": f"{seed}-{ps}",
               "model": MODEL, "workers": WORKERS, **res}
        if not rec["ok"]:
            rec["options_shown"] = options
        return rec

    recs = [None] * len(jobs)
    with tqdm(total=len(jobs), desc=desc, unit="call") as bar, ThreadPoolExecutor(max(1, WORKERS)) as ex:
        futs = {ex.submit(one, j): i for i, j in enumerate(jobs)}
        try:
            for f in as_completed(futs):
                recs[futs[f]] = f.result()
                bar.update()
                if ON_RECORD:
                    ON_RECORD(step, recs[futs[f]])
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    for rec in recs:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fh.flush()
    return recs


def long_table(recs):
    return pd.DataFrame([{"call": i, "pass": r["pass"], "option": o["option"], "digit": o["digit"],
                          "logp": o["logp"], "p": o["p"]}
                         for i, r in enumerate(recs) if r["ok"] for o in r["options"]])


def fit(long, tol=1e-10, max_iter=5000):
    """Least squares for logp = alpha_call + beta_option + delta_digit, by alternating means (backfitting),
    which converges to the same solution as a dense solve but scales to thousands of calls and options.
    Returns (beta - beta_NOTA, delta centred)."""
    c = pd.factorize(long.call)[0]
    o_codes, o_names = pd.factorize(long.option)
    d = long.digit.values.astype(int)
    y = long.logp.values.astype(float)
    nc, no, nd = np.bincount(c), np.bincount(o_codes), np.bincount(d, minlength=10)
    a, b, dd = np.zeros(len(nc)), np.zeros(len(no)), np.zeros(10)
    for _ in range(max_iter):
        a = np.bincount(c, y - b[o_codes] - dd[d]) / nc
        b_new = np.bincount(o_codes, y - a[c] - dd[d]) / no
        dd_new = np.bincount(d, y - a[c] - b_new[o_codes], minlength=10) / np.maximum(nd, 1)
        done = max(np.abs(b_new - b).max(), np.abs(dd_new - dd).max()) < tol
        b, dd = b_new, dd_new
        if done:
            break
    beta = pd.Series(b, index=list(o_names))
    return beta - beta[NOTA], dd - dd.mean()


def scores(long):
    score, delta = fit(long)
    nota = long[long.option == NOTA][["call", "logp"]].rename(columns={"logp": "nota_logp"})
    a = long[long.option != NOTA].merge(nota, on="call")
    a["lor"] = a.logp - a.nota_logp
    best = long.loc[long.groupby("call").p.idxmax(), ["call", "option"]].set_index("call").option
    a["win"] = a.call.map(best) == a.option
    g = a.groupby("option").agg(raw_lor_mean=("lor", "mean"), raw_lor_sd=("lor", "std"), p_mean=("p", "mean"),
                                wins=("win", "sum"), n_obs=("lor", "size"))
    g["score"] = score.drop(NOTA)
    g["p_vs_nota"] = 1 / (1 + np.exp(-g.score))
    return g, delta


def stability(long, passes, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    out = {}
    for k in sorted({min(k, passes // 2) for k in (3, 5, 10)}):
        sp, top = [], []
        for _ in range(20):
            perm = rng.permutation(passes)
            A, _ = fit(long[long["pass"].isin(perm[:k])])
            B, _ = fit(long[long["pass"].isin(perm[k:2 * k])])
            A, B = A.drop(NOTA), B.drop(NOTA)
            sp.append(A.rank().corr(B.rank()))
            top.append(len(set(A.nlargest(10).index) & set(B.nlargest(10).index)))
        out[f"{k}_vs_{k}_passes"] = {"spearman_mean": round(float(np.mean(sp)), 3),
                                     "spearman_min": round(float(np.min(sp)), 3),
                                     "top10_overlap_mean": round(float(np.mean(top)), 2)}
    return out


def slug(name):
    """'Donald J. Trump' -> 'donald_j_trump', for per-person file names."""
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def attribute_set(args):
    """--set top99: the top 99 attributes by distinct people (file names stepN_*). --set all25: every
    attribute given for >= 25 people (stepN_all_*). --set final: attributes_final.tsv, the cleaned list
    from 06_clean_attributes.py (stepN_final_*)."""
    if args.set == "top99":
        attrs, counts = top_attributes(n=99)
        return attrs, counts, "", "top 99 attributes", "attributes_raw.tsv, top 99 answers by distinct people (all models, all statements pooled)"
    if args.set == "final":
        fin = pd.read_csv(ATTRIBUTES_DIR / "attributes_final.tsv", sep="\t", keep_default_na=False)
        counts = pd.Series(fin.n_people.values, index=fin["head"].values)
        return list(fin["head"]), counts, "_final_" + (getattr(args, "tag", None) or slug(args.person)), f"final {len(fin)} cleaned attributes", \
            "attributes_final.tsv from 06_clean_attributes.py (abstentions removed, splits, clusters, cut)"
    attrs, counts = top_attributes(min_people=25)
    return attrs, counts, "_all", f"all {len(attrs)} attributes with >= 25 people", \
        "attributes_raw.tsv, every answer given for >= 25 distinct people (all models, all statements pooled)"


def run_step(args, step, attrs, counts, source, cf_passes=0, tag=None):
    """Ask, score and book-keep one step. Returns (scores table, digit bias, metadata, stats)."""
    tag = tag or f"step{step}"
    started = datetime.now(timezone.utc)
    t0 = time.time()
    with (OUT / f"{tag}_calls.jsonl").open("w", encoding="utf-8") as fh:
        recs = run_passes(args.person, attrs, args.passes, args.seed, fh, step, f"{tag} {args.person}")
        t_person = time.time() - t0
        cf = run_passes(CONTENT_FREE, attrs, cf_passes, args.seed, fh, step, f"{tag} content-free N/A") if cf_passes else []
    seconds = time.time() - t0

    long = long_table(recs)
    g, delta = scores(long)
    half_a, _ = fit(long[long["pass"] < args.passes // 2])
    half_b, _ = fit(long[long["pass"] >= args.passes // 2])
    g["score_half_a"], g["score_half_b"] = half_a.drop(NOTA), half_b.drop(NOTA)
    g["n_people"] = g.index.map(counts)
    g = g.sort_values("score", ascending=False)
    g.insert(0, "rank", range(1, len(g) + 1))
    g.index.name = "attribute"

    # digit bias: fitted on the person, and fitted the same way on the content-free name
    bias = pd.DataFrame({"digit": list(range(10)), "fitted_delta": delta, "fitted_factor": np.exp(delta)})
    cf_nota = None
    if cf:
        cfl = long_table(cf)
        _, cf_delta = fit(cfl)  # same model, so option effects (NOTA wins for "N/A") do not leak into digits
        bias["content_free_delta"] = cf_delta
        bias["content_free_factor"] = np.exp(bias.content_free_delta)
        cf_nota = float(cfl[cfl.option == NOTA].p.mean())
    bias.to_csv(OUT / f"{tag}_digit_bias.tsv", sep="\t", index=False, float_format="%.4g")

    nota_p = long[long.option == NOTA].p
    all_recs = recs + cf
    ok = [r for r in all_recs if r["ok"]]
    n_obs = sorted({int(g.n_obs.min()), int(g.n_obs.max())})
    meta = {
        "started_utc": started.isoformat(timespec="seconds"), "wall_seconds": round(seconds, 1),
        "person_seconds": round(t_person, 1), "content_free_seconds": round(seconds - t_person, 1),
        "calls": len(all_recs), "calls_person": len(recs), "calls_content_free": len(cf),
        "http_requests": sum(r["http_requests"] for r in all_recs),
        "failed_calls_no_logprobs": sum(not r["ok"] for r in all_recs),
        "seconds_per_call_mean": round(float(np.mean([r["seconds"] for r in all_recs])), 3),
        "prompt_tokens_mean": round(float(np.mean([r["usage"].get("prompt_tokens", 0) for r in all_recs])), 1),
        "prompt_tokens_total": int(sum(r["usage"].get("prompt_tokens", 0) for r in all_recs)),
        "completion_tokens_total": int(sum(r["usage"].get("completion_tokens", 0) for r in all_recs)),
        "label_mass_min": round(min(r["label_mass"] for r in ok), 4),
        "label_mass_median": round(float(np.median([r["label_mass"] for r in ok])), 4),
        "calls_with_missing_digits": sum(bool(r["missing_digits"]) for r in ok),
        "observations_per_attribute": n_obs[0] if len(n_obs) == 1 else n_obs,
    }
    stats = {
        "stability": stability(long, args.passes),
        "split_half_spearman": round(float(g.score_half_a.rank().corr(g.score_half_b.rank())), 3),
        "split_half_top10_overlap": len(set(g.score_half_a.nlargest(10).index) & set(g.score_half_b.nlargest(10).index)),
        "nota_p_mean": round(float(nota_p.mean()), 4),
        "nota_wins": int((long.loc[long.groupby("call").p.idxmax()].option == NOTA).sum()),
        "nota_p_content_free_mean": round(cf_nota, 4) if cf else None,
        "digit_bias_corr_fitted_vs_content_free":
            round(float(np.corrcoef(bias.fitted_delta, bias.content_free_delta)[0, 1]), 3) if cf else None,
    }
    manifest = {"script": Path(__file__).name, "script_sha256": sha256(__file__), "step": step, "args": vars(args),
                "model": MODEL, "url": URL, "system": SYSTEM, "question": QUESTION, "prefill": PREFILL, "nota": NOTA,
                "content_free_name": CONTENT_FREE if cf else None,
                "sampling": {"temperature": 0, "max_tokens": "2 (6 on retry)", "repeat_penalty": 1.0, "top_logprobs": 20},
                "design": "10 single-digit options per call: 9 attributes + NOTA, all shuffled; score = beta_attr - beta_NOTA "
                          "from logp = alpha_call + beta_option + delta_digit",
                "attributes": attrs, "attributes_source": source,
                "attributes_raw_sha256": sha256(ATTRIBUTES_DIR / "attributes_raw.tsv"), "metadata": meta, "stats": stats}
    return g, bias, meta, stats, manifest


def report_lines(title, args, g, bias, meta, stats, extra_cols=()):
    L = [title, f"model {MODEL}; run started {meta['started_utc']}", "", "METADATA"]
    L += [f"  {k}: {v}" for k, v in meta.items()]
    L += ["", "STABILITY (two disjoint sets of passes, each fitted separately; 20 random splits)"]
    L += [f"  {k}: spearman mean {v['spearman_mean']} (min {v['spearman_min']}), top-10 overlap {v['top10_overlap_mean']}/10"
          for k, v in stats["stability"].items()]
    L += [f"  first half vs second half: spearman {stats['split_half_spearman']}, "
          f"top-10 overlap {stats['split_half_top10_overlap']}/10", "",
          f"NOTA: mean P {stats['nota_p_mean']}, won {stats['nota_wins']} of {meta['calls_person']} calls"
          + (f"; content-free name: mean P {stats['nota_p_content_free_mean']}" if stats["nota_p_content_free_mean"] is not None else ""),
          "", "DIGIT BIAS (factor on probability; 1 = none)"]
    for _, r in bias.iterrows():
        L.append(f"  {int(r.digit)}  fitted x{r.fitted_factor:.2f}"
                 + (f"   content-free x{r.content_free_factor:.2f}" if "content_free_factor" in r else ""))
    if stats["digit_bias_corr_fitted_vs_content_free"] is not None:
        L.append(f"  correlation fitted vs content-free: {stats['digit_bias_corr_fitted_vs_content_free']}")
    L += ["", "SCORES (score = log-odds vs NOTA, digit bias removed; p_vs_nota = sigmoid(score))",
          f"  {'rank':>4}  {'attribute':24} {'score':>7} {'p_vs_nota':>9} {'half A':>7} {'half B':>7} {'wins':>5} {'people':>6}"
          + "".join(f" {c:>10}" for c in extra_cols)]
    for a, r in g.iterrows():
        L.append(f"  {int(r['rank']):>4}  {a[:24]:24} {r.score:7.2f} {r.p_vs_nota:9.3f} {r.score_half_a:7.2f} "
                 f"{r.score_half_b:7.2f} {int(r.wins):>5} {int(r.n_people):>6}"
                 + "".join(f" {r[c]:>10}" if isinstance(r[c], str) else f" {r[c]:10.2f}" for c in extra_cols))
    return L


def step1(args):
    attrs, counts, sfx, label, source = attribute_set(args)
    tag = f"step1{sfx}"
    cfp = args.cf_passes if args.cf_passes is not None else (20 if args.set == "top99" else 0)
    g, bias, meta, stats, manifest = run_step(args, 1, attrs, counts, source, cf_passes=cfp, tag=tag)
    g.to_csv(OUT / f"{tag}_scores.tsv", sep="\t", float_format="%.5g")
    (OUT / f"{tag}_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    nb = math.ceil(len(attrs) / 9)
    L = report_lines(f"Test 6, step 1: {args.person}, {label}, {args.passes} passes of {nb} batches "
                     f"(9 attributes + NOTA{'; last batch ' + str(len(attrs) % 9) if len(attrs) % 9 else ''})",
                     args, g, bias, meta, stats)
    (OUT / f"{tag}_report.txt").write_text("\n".join(L) + "\n")
    return OUT / f"{tag}_report.txt"


def step2(args):
    """10 probes spread evenly over step 1's ranking, embedded among fillers ranked 100-188 by people.
    If NOTA is a fixed yardstick, each probe's score should match its step 1 score."""
    s1 = pd.read_csv(OUT / "step1_scores.tsv", sep="\t", index_col="attribute").sort_values("score", ascending=False)
    picks = np.linspace(0, len(s1) - 1, 10).round().astype(int)
    probes = list(s1.index[picks])
    ranked, counts = top_attributes()
    fillers = ranked[99:188]
    assert not set(probes) & set(fillers)
    attrs = probes + fillers
    g, bias, meta, stats, manifest = run_step(
        args, 2, attrs, counts,
        "10 probes at step-1 score ranks " + ", ".join(str(int(i) + 1) for i in picks)
        + "; fillers = attributes ranked 100-188 by distinct people in attributes_raw.tsv")
    g["role"] = np.where(g.index.isin(probes), "probe", "filler")
    g["step1_score"] = s1.score.reindex(g.index)
    g["step1_rank"] = s1["rank"].reindex(g.index)
    g.to_csv(OUT / "step2_scores.tsv", sep="\t", float_format="%.5g")

    pr = g[g.role == "probe"].copy()
    pr["shift"] = pr.score - pr.step1_score
    # step 1's own half-to-half spread for these probes: how big a shift is noise
    s1_noise = (s1.loc[probes, "score_half_a"] - s1.loc[probes, "score_half_b"]).abs()
    probe_tbl = pr.sort_values("step1_score", ascending=False)[["step1_rank", "step1_score", "score", "shift"]]
    probe_tbl["rank_among_99_in_step2"] = pr["rank"]
    probe_tbl["step1_half_gap"] = s1_noise.reindex(probe_tbl.index)
    probe_tbl.to_csv(OUT / "step2_probes.tsv", sep="\t", float_format="%.4g")
    comp = {
        "probes": probes,
        "pearson_step1_vs_step2": round(float(pr.score.corr(pr.step1_score)), 3),
        "spearman_step1_vs_step2": round(float(pr.score.rank().corr(pr.step1_score.rank())), 3),
        "mean_shift": round(float(pr["shift"].mean()), 3),
        "mean_abs_shift": round(float(pr["shift"].abs().mean()), 3),
        "step1_mean_abs_half_gap_for_probes": round(float(s1_noise.mean()), 3),
        "probe_rank_order_kept": bool((pr.sort_values("score", ascending=False).index ==
                                       pr.sort_values("step1_score", ascending=False).index).all()),
        "filler_score_mean": round(float(g[g.role == "filler"].score.mean()), 3),
        "filler_top5": list(g[g.role == "filler"].index[:5]),
    }
    stats["comparison_with_step1"] = comp
    manifest["stats"] = stats
    manifest["step1_scores_sha256"] = sha256(OUT / "step1_scores.tsv")
    (OUT / "step2_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    L = [f"Test 6, step 2: {args.person}, 10 probes from step 1 embedded among 89 fillers (ranks 100-188), "
         f"{args.passes} passes of 11 batches (9 attributes + NOTA)", "",
         "PROBES: step 1 score vs step 2 score (shift = step 2 - step 1; step 1 half gap = its own noise)",
         f"  {'attribute':22} {'s1 rank':>7} {'s1 score':>8} {'s2 score':>8} {'shift':>7} {'s1 half gap':>11} {'s2 rank/99':>10}"]
    for a, r in probe_tbl.iterrows():
        L.append(f"  {a[:22]:22} {int(r.step1_rank):>7} {r.step1_score:8.2f} {r.score:8.2f} {r['shift']:7.2f} "
                 f"{r.step1_half_gap:11.2f} {int(r.rank_among_99_in_step2):>10}")
    L += [f"  pearson {comp['pearson_step1_vs_step2']}, spearman {comp['spearman_step1_vs_step2']}, "
          f"mean shift {comp['mean_shift']}, mean |shift| {comp['mean_abs_shift']} "
          f"(step 1 half-to-half gap for these probes: {comp['step1_mean_abs_half_gap_for_probes']}); "
          f"probe order kept: {comp['probe_rank_order_kept']}",
          f"  fillers: mean score {comp['filler_score_mean']}, top 5 {comp['filler_top5']}", ""]
    L += report_lines("FULL STEP 2 RUN", args, g, bias, meta, stats, extra_cols=("role",))[1:]
    (OUT / "step2_report.txt").write_text("\n".join(L) + "\n")
    return OUT / "step2_report.txt"


def step3(args):
    """Same attributes, same batches (same shuffle seeds) as step 1, but the model writes the digits of
    all options that apply, sampled at temperature 1. Selection rate = picks / appearances. Do the
    aggregated rates converge, and do they order the attributes like step 1's logit scores?"""
    attrs, counts, sfx, label, _ = attribute_set(args)
    tag, s1_tag = f"step3{sfx}" + ("_confirm" if SELECT_MODE == "confirm" else ""), f"step1{sfx}"
    s1 = pd.read_csv(OUT / f"{s1_tag}_scores.tsv", sep="\t", index_col="attribute")
    started = datetime.now(timezone.utc)
    t0 = time.time()
    with (OUT / f"{tag}_calls.jsonl").open("w", encoding="utf-8") as fh:
        recs = run_passes(args.person, attrs, args.passes, args.seed, fh, 3, f"{tag} {args.person}", mode="select")
    seconds = time.time() - t0

    long = pd.DataFrame([{"call": i, "pass": r["pass"], "option": o["option"], "digit": o["digit"],
                          "selected": o["selected"], "first_ok": r.get("first_try_ok", True)}
                         for i, r in enumerate(recs) for o in r["options"]])
    att = long[~long.option.isin([NOTA, CONFIRM])]

    def rates(df):
        g = df.groupby("option").selected.agg(["sum", "size"])
        return g["sum"] / g["size"]

    g = att.groupby("option").selected.agg(picks="sum", appearances="size")
    g["rate"] = g.picks / g.appearances
    g["rate_logit"] = np.log((g.picks + 0.5) / (g.appearances - g.picks + 0.5))  # smoothed, for comparing scales
    g["rate_half_a"] = rates(att[att["pass"] < args.passes // 2])
    g["rate_half_b"] = rates(att[att["pass"] >= args.passes // 2])
    g["step1_score"] = s1.score.reindex(g.index)
    g["step1_rank"] = s1["rank"].reindex(g.index)
    g["step1_p_vs_nota"] = s1.p_vs_nota.reindex(g.index)
    g["n_people"] = g.index.map(counts)
    fo = att[att.first_ok].groupby("option").selected.agg(["sum", "size"])
    g["rate_first_try_ok"] = (fo["sum"] / fo["size"]).reindex(g.index)  # only calls fine on the first try
    g = g.sort_values(["rate", "step1_score"], ascending=False)
    g.insert(0, "rank", range(1, len(g) + 1))
    g.index.name = "attribute"
    g.to_csv(OUT / f"{tag}_scores.tsv", sep="\t", float_format="%.5g")

    # convergence: two disjoint sets of k passes
    rng = np.random.default_rng(0)
    conv = {}
    for k in sorted({min(k, args.passes // 2) for k in (3, 5, 10)}):
        sp, top = [], []
        for _ in range(20):
            perm = rng.permutation(args.passes)
            A, B = rates(att[att["pass"].isin(perm[:k])]), rates(att[att["pass"].isin(perm[k:2 * k])])
            sp.append(A.rank().corr(B.rank()))
            top.append(len(set(A.nlargest(10).index) & set(B.nlargest(10).index)))
        conv[f"{k}_vs_{k}_passes"] = {"spearman_mean": round(float(np.mean(sp)), 3), "spearman_min": round(float(np.min(sp)), 3),
                                      "top10_overlap_mean": round(float(np.mean(top)), 2)}

    by_digit = long.groupby("digit").selected.mean()
    nota_rows = long[long.option == NOTA]
    picks_per_call = [len(r["picked"]) for r in recs]
    nota_with_others = sum(1 for r in recs if any(o["option"] == NOTA and o["selected"] for o in r["options"]) and len(r["picked"]) > 1)
    top10_s3 = set(g.index[:10])
    top10_s1 = set(s1.sort_values("score", ascending=False).index[:10])
    meta = {
        "started_utc": started.isoformat(timespec="seconds"), "wall_seconds": round(seconds, 1),
        "calls": len(recs), "http_requests": sum(r["http_requests"] for r in recs),
        "seconds_per_call_mean": round(float(np.mean([r["seconds"] for r in recs])), 3),
        "prompt_tokens_total": int(sum(r["usage"].get("prompt_tokens", 0) for r in recs)),
        "completion_tokens_total": int(sum(r["usage"].get("completion_tokens", 0) for r in recs)),
        "completion_tokens_mean": round(float(np.mean([r["usage"].get("completion_tokens", 0) for r in recs])), 2),
        "finish_reasons": pd.Series([r["finish_reason"] for r in recs]).value_counts().to_dict(),
        "calls_with_no_digits": sum(1 for r in recs if not r["picked"]),
        "calls_with_trailing_text": sum(1 for r in recs if r["trailing_text"]),
        "calls_with_glued_digit": sum(1 for r in recs if r["glued_digit"]),
        "calls_with_repeated_digits": sum(1 for r in recs if r["repeated_digits"]),
        "appearances_per_attribute": sorted({int(x) for x in g.appearances}),
        "select_mode": SELECT_MODE, "retries_allowed": RETRIES,
        "calls_first_try_ok": sum(1 for r in recs if r.get("first_try_ok", True)),
        "calls_retried": sum(1 for r in recs if r.get("tries", 1) > 1),
        "calls_still_broken": sum(1 for r in recs if r.get("final_broken", False)),
        "calls_confirmed": sum(1 for r in recs if r.get("confirmed")) if SELECT_MODE == "confirm" else None,
        "calls_confirm_only": sum(1 for r in recs if r.get("confirmed") and not r["picked"]) if SELECT_MODE == "confirm" else None,
    }
    stats = {
        "convergence": conv,
        "split_half_spearman": round(float(g.rate_half_a.rank().corr(g.rate_half_b.rank())), 3),
        "picks_per_call": {"mean": round(float(np.mean(picks_per_call)), 2),
                           "distribution": pd.Series(picks_per_call).value_counts().sort_index().to_dict()},
        "nota_selection_rate": round(float(nota_rows.selected.mean()), 4) if len(nota_rows) else None,
        "agreement_first_try_ok_vs_all": round(float(g.rate_first_try_ok.corr(g.rate)), 4),
        "nota_selected_with_other_options": nota_with_others,
        "attributes_never_picked": int((g.picks == 0).sum()), "attributes_always_picked": int((g.picks == g.appearances).sum()),
        "selection_rate_by_digit": by_digit.round(4).to_dict(),
        "agreement_with_step1": {
            "spearman_rate_vs_step1_score": round(float(g.rate.rank().corr(g.step1_score.rank())), 3),
            "pearson_rate_logit_vs_step1_score": round(float(g.rate_logit.corr(g.step1_score)), 3),
            "pearson_rate_vs_step1_p_vs_nota": round(float(g.rate.corr(g.step1_p_vs_nota)), 3),
            "top10_overlap": len(top10_s3 & top10_s1),
            "spearman_among_picked_attributes": round(float(g[g.picks > 0].rate.rank().corr(g[g.picks > 0].step1_score.rank())), 3),
        },
    }
    manifest = {"script": Path(__file__).name, "script_sha256": sha256(__file__), "step": 3, "args": vars(args),
                "model": MODEL, "url": URL, "select_mode": SELECT_MODE, "retries": RETRIES,
                "system": CONFIRM_SYSTEM if SELECT_MODE == "confirm" else SELECT_SYSTEM,
                "question": CONFIRM_QUESTION if SELECT_MODE == "confirm" else SELECT_QUESTION,
                "prefill": SELECT_PREFILL, "nota": NOTA, "sampling": SELECT_SAMPLING,
                "parsing": "leading run of single digits with a separator (comma/space/semicolon) between each; everything after is trailing text, not counted (glued_digit flags a digit run straight into the next, e.g. a repeated list)",
                "sample_seed": "first 8 hex of sha256('{seed}-{pass}-{batch offset}')",
                "design": "same 99 attributes and same batches (shuffle seeds) as step 1; model lists all digits that "
                          "apply; selection rate = picks / appearances",
                "attributes": attrs, "attributes_raw_sha256": sha256(ATTRIBUTES_DIR / "attributes_raw.tsv"),
                "step1_scores_sha256": sha256(OUT / f"{s1_tag}_scores.tsv"), "metadata": meta, "stats": stats}
    (OUT / f"{tag}_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    a = stats["agreement_with_step1"]
    L = [f"Test 6, step 3: {args.person}, {label}, {args.passes} passes of the same {math.ceil(len(attrs) / 9)} batches as step 1, "
         f"model lists every digit that applies (temperature 1)", f"model {MODEL}; run started {meta['started_utc']}", "",
         "METADATA"] + [f"  {k}: {v}" for k, v in meta.items()]
    L += ["", "CONVERGENCE of selection rates (two disjoint sets of passes; 20 random splits)"]
    L += [f"  {k}: spearman mean {v['spearman_mean']} (min {v['spearman_min']}), top-10 overlap {v['top10_overlap_mean']}/10"
          for k, v in conv.items()]
    L += [f"  first half vs second half: spearman {stats['split_half_spearman']}", "",
          "AGREEMENT WITH STEP 1 (logit scores)",
          f"  spearman(rate, step 1 score): {a['spearman_rate_vs_step1_score']}",
          f"  pearson(logit of rate, step 1 score): {a['pearson_rate_logit_vs_step1_score']}",
          f"  pearson(rate, step 1 p_vs_nota): {a['pearson_rate_vs_step1_p_vs_nota']}",
          f"  top-10 overlap: {a['top10_overlap']}/10; spearman among attributes picked at least once: {a['spearman_among_picked_attributes']}",
          "", f"PICKS: mean {stats['picks_per_call']['mean']} digits per call, distribution {stats['picks_per_call']['distribution']}",
          (f"  NOTA chosen in {stats['nota_selection_rate']:.1%} of calls ({stats['nota_selected_with_other_options']} times together with other options)"
           if stats["nota_selection_rate"] is not None else
           f"  confirm mode: {meta['calls_confirmed']} of {meta['calls']} calls confirmed; {meta['calls_confirm_only']} answered only 1 (nothing applies)"),
          f"  retries: {meta['calls_retried']} calls retried, {meta['calls_still_broken']} still broken after {RETRIES + 1} tries; "
          f"first-try-ok calls {meta['calls_first_try_ok']}; corr(rate from first-try-ok calls, rate) {stats['agreement_first_try_ok_vs_all']}",
          f"  attributes never picked: {stats['attributes_never_picked']}, always picked: {stats['attributes_always_picked']}",
          "", "SELECTION RATE BY DIGIT (position/label bias in the written answer)"]
    L += [f"  {d}  {v:.3f}" for d, v in stats["selection_rate_by_digit"].items()]
    L += ["", f"  {'rank':>4}  {'attribute':24} {'rate':>6} {'picks':>5} {'half A':>6} {'half B':>6} {'s1 score':>8} {'s1 rank':>7} {'people':>6}"]
    for at, r in g.iterrows():
        L.append(f"  {int(r['rank']):>4}  {at[:24]:24} {r.rate:6.2f} {int(r.picks):>5} {r.rate_half_a:6.2f} {r.rate_half_b:6.2f} "
                 f"{r.step1_score:8.2f} {int(r.step1_rank):>7} {int(r.n_people):>6}")
    (OUT / f"{tag}_report.txt").write_text("\n".join(L) + "\n")
    return OUT / f"{tag}_report.txt"


def configure(args):
    """Apply run-wide settings from args (also used by 11_profile_people.py)."""
    global WORKERS, SELECT_MODE, RETRIES, OUT, MODEL
    WORKERS, SELECT_MODE, RETRIES = args.workers, args.select_mode, args.retries
    if getattr(args, "model", None):
        MODEL = args.model   # e.g. a second LM Studio instance "google/gemma-4-e4b:2" (same weights)
    if args.out_dir:
        OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--person", default="Donald J. Trump")
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--set", choices=["top99", "all25", "final"], default="top99",
                    help="steps 1 and 3: top 99 attributes, or every attribute with >= 25 people (files stepN_all_*)")
    ap.add_argument("--cf-passes", type=int, default=None,
                    help="step 1: passes for the content-free check name (default 20 for top99, 0 for all25)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--select-mode", choices=["nota", "confirm"], default="nota",
                    help="step 3: nota = 9 attributes + none of the above (as step 1); confirm = 9 attributes + "
                         "'confirm selection' fixed at digit 1, which must end the answer (files step3..._confirm_*)")
    ap.add_argument("--retries", type=int, default=0, help="step 3: extra tries for a broken call (cap, glued digit, no confirm)")
    ap.add_argument("--out-dir", default=None, help="write files here instead of generated_data/adhoc/")
    ap.add_argument("--tag", default=None, help="--set final: file tag instead of the person slug (e.g. a QID)")
    ap.add_argument("--model", default=None, help=f"LM Studio model id (default {MODEL})")
    ap.add_argument("--workers", type=int, default=1,
                    help="calls in flight at once (LM Studio batches them; 16 gave ~5x throughput on Gemma 4 E4B)")
    args = ap.parse_args()
    configure(args)
    report = {1: step1, 2: step2, 3: step3}[args.step](args)
    print(report.read_text())


if __name__ == "__main__":
    main()
