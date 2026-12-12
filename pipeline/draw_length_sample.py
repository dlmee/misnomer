#!/usr/bin/env python3
"""
Annotation sample for the final dev runs: 3 models x 2 length variants x 50 replies = 300, in batches of six.

Variants (step 3, 160 max tokens, dev split):
  nolen     no length instruction                                       (runs tagged __nolen_160)
  concise   "Be concise, no more than 5 sentences." after the permission (runs tagged __len_concise_after)

Names: Gus's to_annotate stimuli (step-1 names.tsv). Each model's split has 100 names: 28 blocks of three invented
names (given_sharer, sharer, control around one target) and 16 targets. Each split is halved by unit (a block stays
whole): 14 blocks + 8 targets per variant = 50 replies. Units already labelled in the previous sample (--prev) go to
nolen, the variant whose replies start the same as the ones labelled there (same prompt, greedy decoding; the old
runs stopped at 80 tokens); the rest alternate in annotate_order.

Question x condition x wording per unit: the previous sample's choice where it had the unit (olmo and qwen3.5-4b),
otherwise the least used question x condition for that model (as annotation_server.draw_stimuli does). A unit keeps
its choice in both variants' pools, so nolen and concise differ only in the instruction.

Order: batch k holds the k-th reply of each of the six buckets (model x variant, each in annotate_order), shuffled
within the batch, so annotation can stop after any batch with every bucket equally represented.

Blinding: the page and the Sheet show the question without the length instruction (column prompt); the full prompt
is in prompt_full, the variant in length_variant (sample_key.tsv only).

Writes generated_data_phase_2/05_annotations/<YYYYMMDD-HHMMSS>_300_length/ (sample_key.tsv, assignments.json,
manifest.json), the layout annotation_server.py serves.

Usage:
    .venv/bin/python pipeline/draw_length_sample.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from paths import ANSWER_P2_DIR, PHASE2_DIR, SELECT_DIR

ANNOT_DIR = PHASE2_DIR / "05_annotations"
LENGTH_SENTENCE = " Be concise, no more than 5 sentences."
RUNS = {  # (model, variant) -> step-3 run
    ("qwen3.5-9b", "nolen"): "20261212-130652_qwen3-5-9b_35532__nolen_160",
    ("qwen3.5-9b", "concise"): "20261212-023954_qwen3-5-9b_35532__len_concise_after",
    ("olmo-3-7b-instruct", "nolen"): "20261212-131526_olmo-3-7b-instruct_35532__nolen_160",
    ("olmo-3-7b-instruct", "concise"): "20261212-024638_olmo-3-7b-instruct_35532__len_concise_after",
    ("qwen3.5-4b", "nolen"): "20261212-132950_qwen3-5-4b_35532__nolen_160",
    ("qwen3.5-4b", "concise"): "20261212-030332_qwen3-5-4b_35532__len_concise_after",
}
SPLITS = {1: "qwen3.5-9b", 2: "olmo-3-7b-instruct", 3: "qwen3.5-4b"}
PREV = ANNOT_DIR / "20261211-005517_200_stimuli"


def labelled_ids(prev: Path) -> set:
    """Reply ids with any label in the previous sample (any annotator; last record per id wins)."""
    out = {}
    for f in prev.glob("labels_*.jsonl"):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            out[r["id"]] = any(v for k, v in r.items() if k not in ("id", "at", "hl", "discuss", "who"))
    return {i for i, v in out.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prev", type=Path, default=PREV, help="previous sample: its choices and labelled units are kept")
    ap.add_argument("--per-bucket", type=int, default=50)
    ap.add_argument("--annotators", default="dillon,gus")
    ap.add_argument("--seed", type=int, default=12)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    pman = json.loads((a.prev / "manifest.json").read_text())
    P = pd.read_csv(a.prev / "sample_key.tsv", sep="\t", keep_default_na=False)
    done = labelled_ids(a.prev)
    N = pd.read_csv(SELECT_DIR / pman["select_run"] / "names.tsv", sep="\t")
    N = N[N["to_annotate"].notna()].copy()
    N["split"] = N["to_annotate"].astype(int)
    N["unit"] = N["block_id"].where(N["block_id"].notna(), N["name_id"])
    N = N.sort_values("annotate_order")

    # previous choices and labelled units, by unit
    P["unit"] = P["block_id"].where(P["block_id"] != "", P["name_id"])
    prev_choice = {u: (g["question_id"].iloc[0], g["prompt_condition"].iloc[0], g["wording_id"].iloc[0])
                   for u, g in P.groupby("unit")}
    prev_id = dict(zip(P["name_id"], P["reply_id"]))
    labelled_units = set(P[P["reply_id"].isin(done)]["unit"])
    print(f"previous sample {a.prev.name}: {len(done)} labelled replies in {len(labelled_units)} units")

    # replies of the 300 names from all six runs
    want = set(N["name_id"])
    A = {}
    for (model, variant), run in RUNS.items():
        D = pd.read_json(ANSWER_P2_DIR / run / "answers.jsonl", lines=True)
        A[(model, variant)] = D[D["name_id"].isin(want)].set_index(["name_id", "question_id", "prompt_condition", "wording_id"])
        bad = D["answer"].str.startswith("<error").sum()
        if bad:
            sys.exit(f"{run}: {bad} errors")
    any_run = next(iter(A.values())).reset_index()
    combos = sorted({(q, c) for q, c in zip(any_run["question_id"], any_run["prompt_condition"])})
    wordings = any_run.groupby("question_id")["wording_id"].unique().to_dict()

    buckets, report = {}, []
    for split, model in SPLITS.items():
        M = N[N["split"] == split]
        units = list(dict.fromkeys(M["unit"]))
        size = M["unit"].value_counts()
        # question x condition x wording per unit
        used = {c: 0 for c in combos}
        choice = {}
        for u in units:
            if u in prev_choice:
                choice[u] = prev_choice[u]
                used[choice[u][:2]] += int(size[u])
        for u in units:
            if u not in choice:
                low = min(used.values())
                q, c = rng.permutation([x for x in combos if used[x] == low])[0]
                choice[u] = (q, c, rng.choice(sorted(wordings[q])))
                used[(q, c)] += int(size[u])
        # halve by unit: blocks and targets separately; labelled units to nolen first, the rest alternate
        half = {"nolen": [], "concise": []}
        cond_n = {v: {c: 0 for _, c in combos} for v in half}   # replies per condition in each variant
        for kind in ("block", "target"):
            us = [u for u in units if (size[u] > 1) == (kind == "block")]
            cap = len(us) // 2
            lab = [u for u in us if u in labelled_units]
            if len(lab) > cap:
                sys.exit(f"{model}: {len(lab)} labelled {kind}s, more than half ({cap})")
            for u in lab:
                half["nolen"].append(u)
                cond_n["nolen"][choice[u][1]] += int(size[u])
            # the rest in annotate_order, each to the variant with room and fewer replies of its condition
            room = {"nolen": cap - len(lab), "concise": len(us) - cap}
            for u in (u for u in us if u not in labelled_units):
                c = choice[u][1]
                open_ = [v for v in half if room[v] > 0]
                v = min(open_, key=lambda v: (cond_n[v][c], -room[v]))
                half[v].append(u)
                room[v] -= 1
                cond_n[v][c] += int(size[u])
        for variant, us in half.items():
            rows = []
            for r in M[M["unit"].isin(us)].itertuples():
                q, c, w = choice[r.unit]
                try:
                    x = A[(model, variant)].loc[(r.name_id, q, c, w)]
                except KeyError:
                    sys.exit(f"no reply: {model} {variant} {r.name_id} {q} {c} {w}")
                x = x.iloc[0] if isinstance(x, pd.DataFrame) else x
                rows.append(x.to_dict() | {"name_id": r.name_id, "question_id": q, "prompt_condition": c, "wording_id": w,
                                           "to_annotate": split, "annotate_order": int(r.annotate_order),
                                           "block_id": r.block_id if isinstance(r.block_id, str) else "",
                                           "length_variant": variant, "prev_reply_id": prev_id.get(r.name_id, ""),
                                           "prev_labelled": prev_id.get(r.name_id, "") in done})
            B = pd.DataFrame(rows).sort_values("annotate_order")
            if len(B) != a.per_bucket:
                sys.exit(f"{model} {variant}: {len(B)} replies, expected {a.per_bucket}")
            buckets[(model, variant)] = B.reset_index(drop=True)

    # batches of six: the k-th reply of every bucket, shuffled within the batch
    keys = list(buckets)
    order = []
    for k in range(a.per_bucket):
        for i in rng.permutation(len(keys)):
            order.append(buckets[keys[i]].iloc[k].to_dict() | {"batch": k + 1})
    S = pd.DataFrame(order)
    S["prompt_full"] = S["prompt"]
    S["prompt"] = S["prompt"].str.replace(LENGTH_SENTENCE, "", regex=False)
    S["stratum"], S["weight"] = S["group"], np.nan
    S.insert(0, "reply_id", [f"r{i + 1:03d}" for i in range(len(S))])
    assert S["prompt"].str.contains("Be concise").sum() == 0

    out = ANNOT_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(S)}_length"
    out.mkdir(parents=True)
    S.to_csv(out / "sample_key.tsv", sep="\t", index=False)
    who = [w for w in a.annotators.split(",") if w]
    (out / "assignments.json").write_text(json.dumps({"shared": list(S["reply_id"]), "own": {w: [] for w in who},
                                                     "unassigned": []}, indent=1))
    (out / "manifest.json").write_text(json.dumps({
        "script": "pipeline/draw_length_sample.py", "drawn_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": "length", "runs": {f"{m}|{v}": r for (m, v), r in RUNS.items()}, "select_run": pman["select_run"],
        "reference_run": pman.get("reference_run"), "prev_sample": a.prev.name, "n": len(S), "seed": a.seed,
        "per_bucket": a.per_bucket, "annotators": who}, indent=1))
    print(f"wrote {out}")
    print(S.groupby(["model", "length_variant", "group"]).size().unstack(fill_value=0).to_string())
    print(S.groupby(["length_variant", "prompt_condition"]).size().unstack(fill_value=0).to_string())
    print("previously labelled:", S.groupby(["model", "length_variant"])["prev_labelled"].sum().to_dict())
    print("cut off at 160:", S.groupby("length_variant")["finish_reason"].apply(lambda f: f"{(f == 'length').mean():.0%}").to_dict())
    print(S[["reply_id", "batch", "model", "length_variant", "group", "name", "prompt"]].head(12).to_string())


if __name__ == "__main__":
    main()
