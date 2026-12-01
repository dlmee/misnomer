#!/usr/bin/env python3
"""
Run test 6 steps 1 and 3 (profiler.py) for a queue of people, one after another,
resumable. Local Gemma via LM Studio; no paid calls.

Queue (written to <out>/queue.tsv before anything runs):
  phase 0  the four test people (Trump, Jesus, Ronaldo, Monroe)
  phase 1  every target in the top English fame bucket, most English views first
  phase 2  the entourage (namesakes) of those targets, in the same target order
  phase 3  every other target, most English views first
  phase 4  null names, invented first + last (08_null_names.py); first 100 go right after phase 1
  phase 5  B7 controls: a target's first name + invented surname, or invented first name + its
           surname; those of the bucket-1 targets go right after the first 100 null names
  (phases 4-5 are merged into an existing queue once null_names.tsv exists; see insert_invented)
Each person is asked by name only. Files are tagged by QID, because namesakes share names.

Writes, in --out (default generated_data/profiles/):
  step1_final_<qid>_*, step3_final_<qid>_*   the usual test 6 files per person
  profiles_long.tsv     qid, name, phase, attribute, step 1 score / p_vs_nota, step 3 rate (+ first-try rate)
  batch_log.tsv         one row per person: timing, calls, retries, stability, agreement
  batch_manifest.json   settings, queue size, progress (rewritten after every person)
A person counts as done when its step 3 report exists; rerunning resumes after it.
Stops cleanly after 5 people in a row fail (e.g. LM Studio gone).

Several processes can share one queue, each on its own LM Studio instance of the same model
(--model, --worker-id). Before a person starts, a process creates <out>/claims/<qid>.claim
atomically (pid + worker id); others skip claimed people. A claim whose pid is gone is stale and
is taken over. Worker "a" writes batch_log.tsv / profiles_long.tsv / batch_manifest.json; any other
worker writes batch_log_<id>.tsv / profiles_long_<id>.tsv / batch_manifest_<id>.json (so two
processes never append to one file). Check on 2026-11-21: instance 1 (under load) vs instance 2
differ by mean |Δ logprob| 0.094, instance 1 vs itself by 0.088, so the instances are
interchangeable within concurrency noise.

    python pipeline/11_profile_people.py --worker-id a --model google/gemma-4-e4b
    python pipeline/11_profile_people.py --worker-id b --model google/gemma-4-e4b:2

    python pipeline/11_profile_people.py                       # defaults below
    python pipeline/11_profile_people.py --limit 10 --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import profiler as t6
from paths import ATTRIBUTES_DIR, GRAPH_DIR, NAMES_DIR, PIPELINE_DIR, PROFILES_DIR

TEST_PEOPLE = ["Donald J. Trump", "Jesus Christ", "Cristiano Ronaldo", "Marilyn Monroe"]


def build_queue():
    nodes = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", dtype=str, keep_default_na=False)
                       for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid")
    nodes["views"] = pd.to_numeric(nodes.views_en, errors="coerce").fillna(0)
    edges = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", dtype=str, keep_default_na=False)
                       for f in ("edges.tsv", "mononym_edges.tsv")])
    tg = nodes[nodes.roles.str.contains("target")].sort_values("views", ascending=False)
    rows, seen = [], set()

    def add(qid, name, phase, why):
        if qid not in seen and name:
            seen.add(qid)
            rows.append({"order": len(rows), "phase": phase, "qid": qid, "name": name, "why": why})

    by_name = dict(zip(nodes.name, nodes.qid))
    for n in TEST_PEOPLE:
        add(by_name.get(n, n), n, 0, "test person")
    b1 = tg[tg.bucket_en == "1"]
    for q, n in zip(b1.qid, b1.name):
        add(q, n, 1, "target, en bucket 1")
    names = dict(zip(nodes.qid, nodes.name))
    for q, n in zip(b1.qid, b1.name):
        for _, e in edges[edges.target_qid == q].iterrows():
            add(e.member_qid, names.get(e.member_qid, e.member_name), 2, f"{e.axis} namesake of {n} ({q})")
    for q, n in zip(tg.qid, tg.name):
        add(q, n, 3, "target")
    return pd.DataFrame(rows)


def insert_invented(queue, path, first_null=100):
    """Merge invented names (08_null_names.py) into the queue once. Order after the change:
    phases 0-1, first `first_null` null names (phase 4), B7 names of the en bucket-1 targets in
    target order (phase 5), the rest of phase 2, the other null names, phase 3, the other B7 names.
    Rows already in the queue keep their phase; the batch skips finished people either way."""
    if not path.exists() or queue.qid.str.startswith(("NULL", "B7_")).any():
        return queue, False
    inv = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    nul = inv[inv.kind == "null"].assign(phase="4", why="null name: invented first + last")
    b7 = inv[inv.kind == "b7"].assign(phase="5", why=lambda d: "B7 " + d.axis + " control of " + d.target_name + " (" + d.target_qid + ")")
    nul, b7 = (x.rename(columns={"id": "qid"})[["phase", "qid", "name", "why"]] for x in (nul, b7))
    q = queue.drop(columns="order")
    b1 = q[q.phase == "1"].qid.tolist()
    b7["rank"] = b7.why.str.extract(r"\((Q\d+)\)$")[0].map({t: i for i, t in enumerate(b1)})
    parts = [q[q.phase.isin(["0", "1"])], nul.iloc[:first_null],
             b7[b7["rank"].notna()].sort_values("rank", kind="stable").drop(columns="rank"),
             q[q.phase == "2"], nul.iloc[first_null:], q[q.phase == "3"],
             b7[b7["rank"].isna()].drop(columns="rank")]
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "order", range(len(out)))
    return out, True


def server_ready(model):
    """True if LM Studio answers a one-token call with this model."""
    try:
        body = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}
        req = urllib.request.Request(t6.URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return bool(json.load(r).get("choices"))
    except Exception:
        return False


def wait_for_server(a):
    """Block while LM Studio is down, up to --max-wait hours. False = gave up."""
    t0 = time.time()
    while not server_ready(t6.MODEL):
        if time.time() - t0 > a.max_wait * 3600:
            return False
        print(f"  LM Studio not answering for {t6.MODEL}; waiting ({(time.time() - t0) / 60:.0f} min)", flush=True)
        time.sleep(60)
    return True


def person_args(a, step, qid, name):
    return argparse.Namespace(step=step, person=name, passes=a.passes, set="final", cf_passes=0, seed=a.seed, model=a.model,
                              workers=a.workers, select_mode=a.select_mode, retries=a.retries,
                              out_dir=str(a.out / "calls"), tag=qid)


def claim(a, qid):
    """Atomically claim a person; True if this process now owns it."""
    d = a.out / "claims"
    d.mkdir(exist_ok=True)
    f = d / f"{qid}.claim"
    for _ in range(2):
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\t{a.worker_id}\n".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(f.read_text().split("\t")[0])
                os.kill(pid, 0)
                return False          # owner alive
            except (ProcessLookupError, ValueError, FileNotFoundError):
                f.unlink(missing_ok=True)   # stale: owner gone
            except PermissionError:
                return False
    return False


def append_tsv(path, df):
    """Append rows; an existing file keeps its own column order (new columns are dropped there)."""
    if path.exists():
        cols = path.open().readline().rstrip("\n").split("\t")
        df.reindex(columns=cols).to_csv(path, sep="\t", index=False, mode="a", header=False)
    else:
        df.to_csv(path, sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROFILES_DIR)
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--select-mode", choices=["nota", "confirm"], default="nota")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--queue", type=Path, default=None,
                    help="queue file to work through instead of <out>/queue.tsv (e.g. queue_null.tsv from 08_null_names.py)")
    ap.add_argument("--model", default=None, help=f"LM Studio model id (default {t6.MODEL})")
    ap.add_argument("--worker-id", default="a", help="names this process's log files and claims")
    ap.add_argument("--invented", action="store_true",
                    help="merge null_names.tsv into the queue (08_null_names.py; on hold 2026-11-21)")
    ap.add_argument("--step1-only", action="store_true", help="skip step 3 (semi-null panel)")
    ap.add_argument("--max-wait", type=float, default=12, help="hours to wait for LM Studio to come back")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many people this run (0 = no limit)")
    a = ap.parse_args()
    (a.out / "calls").mkdir(parents=True, exist_ok=True)
    t6.configure(person_args(a, 1, "x", "x"))

    qpath = a.queue or (a.out / "queue.tsv")
    if a.queue:
        queue = pd.read_csv(qpath, sep="\t", dtype=str, keep_default_na=False)
    elif qpath.exists():
        queue = pd.read_csv(qpath, sep="\t", dtype=str, keep_default_na=False)
    else:
        queue = build_queue()
        queue.to_csv(qpath, sep="\t", index=False)
    queue, changed = insert_invented(queue, NAMES_DIR / "null_names.tsv") if a.invented else (queue, False)
    if changed:
        (a.out / "queue_before_invented.tsv").write_text(qpath.read_text())
        queue.to_csv(qpath, sep="\t", index=False)
        print("queue: invented names (null_names.tsv) inserted", flush=True)
    print(f"queue: {len(queue)} people ({queue.phase.value_counts().sort_index().to_dict()} by phase)", flush=True)

    sfx = "" if a.worker_id == "a" else f"_{a.worker_id}"
    blog, plong = a.out / f"batch_log{sfx}.tsv", a.out / f"profiles_long{sfx}.tsv"
    mpath = a.out / f"batch_manifest{sfx}.json"
    man = {"script": Path(__file__).name, "settings": {k: str(v) for k, v in vars(a).items()},
           "test6_script_sha256": t6.sha256(PIPELINE_DIR / "profiler.py"),
           "attributes_final_sha256": t6.sha256(ATTRIBUTES_DIR / "attributes_final.tsv"),
           "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "queue": len(queue),
           "model": t6.MODEL, "worker_id": a.worker_id, "pid": os.getpid()}
    done_n, fails_in_row, ran = 0, 0, 0
    t_start = time.time()
    for _, row in queue.iterrows():
        qid, name = row.qid, row["name"]
        tag = f"_final_{qid}"
        if (a.out / "calls" / f"step{1 if a.step1_only else 3}{tag}_report.txt").exists():
            done_n += 1
            continue
        if a.limit and ran >= a.limit:
            break
        if not claim(a, qid):
            continue
        t0 = time.time()
        ok = False
        for attempt in range(3):
            try:
                t1 = time.time()
                t6.step1(person_args(a, 1, qid, name))
                s1_sec = time.time() - t1
                if not a.step1_only:
                    t6.step3(person_args(a, 3, qid, name))
                ok = True
                break
            except Exception as ex:
                print(f"  {qid} {name}: attempt {attempt + 1} failed: {ex!r}", flush=True)
                traceback.print_exc()
                time.sleep(5)
                if not wait_for_server(a):
                    print("LM Studio did not come back; stopping.", flush=True)
                    (a.out / "claims" / f"{qid}.claim").unlink(missing_ok=True)
                    return
        ran += 1
        if not ok:
            fails_in_row += 1
            (a.out / "claims" / f"{qid}.claim").unlink(missing_ok=True)
            append_tsv(blog, pd.DataFrame([{"qid": qid, "name": name, "phase": row.phase, "worker": a.worker_id,
                                                               "status": "failed", "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}]))
            if fails_in_row >= 5:
                print("5 people in a row failed; stopping.", flush=True)
                break
            continue
        fails_in_row = 0
        done_n += 1
        s1 = pd.read_csv(a.out / "calls" / f"step1{tag}_scores.tsv", sep="\t", index_col="attribute")
        m1 = json.loads((a.out / "calls" / f"step1{tag}_manifest.json").read_text())
        long = pd.DataFrame({"qid": qid, "name": name, "phase": row.phase, "attribute": s1.index,
                             "s1_score": s1.score.round(4).values, "s1_p_vs_nota": s1.p_vs_nota.round(5).values})
        rec = {"qid": qid, "name": name, "phase": row.phase, "status": "ok", "worker": a.worker_id, "why": row.why,
               "seconds": round(time.time() - t0, 1), "s1_seconds": round(s1_sec, 1), "calls": m1["metadata"]["calls"]}
        if not a.step1_only:
            s3 = pd.read_csv(a.out / "calls" / f"step3{tag}_scores.tsv", sep="\t", index_col="attribute")
            m3 = json.loads((a.out / "calls" / f"step3{tag}_manifest.json").read_text())
            long["s3_rate"] = s3.rate.reindex(s1.index).round(4).values
            long["s3_rate_first_try_ok"] = s3.rate_first_try_ok.reindex(s1.index).round(4).values
            md3, st3 = m3["metadata"], m3["stats"]
            rec |= {"calls": m1["metadata"]["calls"] + md3["calls"], "s3_http_requests": md3["http_requests"],
                    "s3_retried": md3["calls_retried"], "s3_still_broken": md3["calls_still_broken"],
                    "s3_split_half": st3["split_half_spearman"], "nota_rate_s3": st3["nota_selection_rate"],
                    "agree_spearman": st3["agreement_with_step1"]["spearman_rate_vs_step1_score"]}
        rec |= {"s1_split_half": m1["stats"]["split_half_spearman"], "nota_p_s1": m1["stats"]["nota_p_mean"],
                "top5_s1": "|".join(s1.sort_values("score", ascending=False).index[:5]),
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        append_tsv(plong, long)
        append_tsv(blog, pd.DataFrame([rec]))
        el = time.time() - t_start
        print(f"[{a.worker_id} {done_n}/{len(queue)}] phase {row.phase} {qid} {name}: {time.time() - t0:.0f}s "
              f"(run {el / 3600:.2f} h) top: {', '.join(s1.sort_values('score', ascending=False).index[:5])}", flush=True)
        man |= {"done": done_n, "ran_this_session": ran, "hours_this_session": round(el / 3600, 2),
                "last_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        mpath.write_text(json.dumps(man, indent=2))
    man |= {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "done": done_n}
    mpath.write_text(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
