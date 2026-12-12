#!/usr/bin/env python3
"""
Step 1 (phase 2, Gus's name set): import the constructed stimuli as a step-1 run, in place of 01_select_targets.py.

Reads source_data/Misnomer full name generation/{development,test}-stimuli.csv (one row per real or constructed
name; README there) and generated_data/01_stage/people_en.parquet (step 0) for each source person's Wikidata
label, English article title, description, occupations, birth year and fame. Selection, collision screening and
matching were done by Gus's generator; nothing is re-drawn here.

Groups (names.tsv `group`; Gus's `condition` is kept as `condition`):
  target        real          the source person under the stimulus name (Gus's two-part form, e.g. "Hunter Thompson")
  given_sharer  given_name    the source's given name + a replacement surname
  sharer        surname       a replacement given name + the source's surname
  control       control       the surname condition's replacement given name + the given-name condition's replacement
                              surname: the matched control of both sharers in its block
partner_slot = the block number (1 or 2; blank for targets): a sharer, a given-name sharer and a control with the
same anchor and slot form one matched block. cell = the source's fame bucket (B1 / B2). to_annotate /
annotate_order (dev only; select_for_annotation.py in the source folder) mark the hand-annotation sample.

Writes generated_data_phase_2/01_select_targets/<YYYYMMDD-HHMMSS>_<names>_stimuli/ in step 1's format, so steps 2-4
read it unchanged:
  targets.tsv   one row per source person (dev + test)
  names.tsv     one row per name, with Gus's stimulus metrics
  report.txt, manifest.json

Usage:
    .venv/bin/python pipeline/01_import_stimuli.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from paths import SELECT_DIR, STAGE_DIR, STIMULI_DIR

GROUP = {"real": "target", "given_name": "given_sharer", "surname": "sharer", "control": "control"}
LOG: list[str] = []


def say(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files = {s: STIMULI_DIR / f"{s}-stimuli.csv" for s in ("development", "test")}
    X = pd.concat([pd.read_csv(f, dtype={"block_id": str}) for f in files.values()], ignore_index=True)
    for c in ("to_annotate", "annotate_order"):
        if c not in X:
            X[c] = pd.NA
    P = pd.read_parquet(STAGE_DIR / "people_en.parquet").set_index("qid")
    src = X[X["condition"] == "real"].set_index("source_qid")
    missing = sorted(set(src.index) - set(P.index))
    if missing:
        raise SystemExit(f"{len(missing)} source people not in people_en: {missing[:10]}")
    p = P.loc[src.index]

    T = pd.DataFrame({
        "target_id": range(1, len(src) + 1), "split": src["split"].values, "field": src["field"].values,
        "cell": src["source_fame_bucket"].values, "qid": src.index, "label": p["label"].values,
        "title_en": p["title_en"].values, "stimulus_name": src["name"].values,
        "first": src["given_name"].values, "last": src["surname"].values,
        "sex": src["given_ssa_sex_category"].map({"M": "male", "F": "female"}).values, "gender": p["gender"].values,
        "birth_year": p["birth_year"].values, "citizenship": p["citizenship"].values, "occupations": p["occupations"].values,
        "description_en": p["description_en"].values, "views_en": p["views_en"].values, "rank_en": p["rank_en"].values,
        "pct_en": p["pct_en"].values, "bucket_en": p["bucket_en"].values,
        "monthly_median_pageviews_2024": src["source_monthly_median_pageviews_2024"].values,
        "pageview_rank": src["source_pageview_rank"].values, "field_pageview_rank": src["source_field_pageview_rank"].values,
    })
    lab = T.set_index("qid")["label"]
    N = pd.DataFrame({
        "name_id": X["stimulus_id"], "group": X["condition"].map(GROUP), "condition": X["condition"], "split": X["split"],
        "name": X["name"], "first": X["given_name"], "last": X["surname"],
        "sex": X["given_ssa_sex_category"].map({"M": "male", "F": "female"}), "field": X["field"],
        "cell": X["source_fame_bucket"], "anchor_qid": X["source_qid"], "anchor_label": X["source_qid"].map(lab),
        "partner_slot": X["block_id"].str.rsplit("-", n=1).str[-1].astype("Int64"), "block_id": X["block_id"],
        "to_annotate": X["to_annotate"].astype("Int64"), "annotate_order": X["annotate_order"].astype("Int64"),
    })
    keep = [c for c in X.columns if c.startswith(("given_", "surname_", "source_")) and c not in ("source_qid", "source_name")]
    N = pd.concat([N, X[[c for c in keep if c not in ("given_name",)]]], axis=1)
    if N["group"].isna().any():
        raise SystemExit(f"unknown conditions: {set(X.loc[N['group'].isna(), 'condition'])}")

    say(f"INPUTS {', '.join(f.name for f in files.values())}; people_en.parquet")
    say(f"  {len(T)} source people ({T['split'].value_counts().to_dict()}), {len(N)} names")
    say("  names by split x group:")
    for line in N.groupby(["split", "group"]).size().unstack().to_string().splitlines():
        say("    " + line)
    say("  sources by field x fame bucket (dev):")
    for line in T[T["split"] == "dev"].groupby(["field", "cell"]).size().unstack(fill_value=0).to_string().splitlines():
        say("    " + line)
    blocks = N[N["group"] != "target"].groupby("block_id")["group"].apply(sorted)
    bad = blocks[blocks.map(lambda g: g != ["control", "given_sharer", "sharer"])]
    say(f"  blocks: {len(blocks)}, each with one given_sharer, sharer and control: {'yes' if bad.empty else f'NO ({len(bad)})'}")
    diff = T[T["stimulus_name"] != T["label"]]
    say(f"  {len(diff)} source people are asked about under a stimulus name that differs from their Wikidata label "
        f"({(diff['split'] == 'dev').sum()} in dev):")
    for r in diff[diff["split"] == "dev"].itertuples():
        say(f"    {r.stimulus_name!r} for {r.label!r} ({r.qid})")
    ann = N[N["to_annotate"].notna()]
    say(f"  marked for hand annotation: {len(ann)} names "
        + str(ann.groupby("to_annotate").size().to_dict()) + " by split")

    out = SELECT_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(N)}_stimuli"
    out.mkdir(parents=True, exist_ok=False)
    T.to_csv(out / "targets.tsv", sep="\t", index=False)
    N.to_csv(out / "names.tsv", sep="\t", index=False)
    say(f"WROTE {out}: targets.tsv, names.tsv, report.txt, manifest.json")
    (out / "report.txt").write_text("\n".join(LOG) + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "script": "pipeline/01_import_stimuli.py", "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {**{f.name: sha256(f) for f in files.values()}, "people_en.parquet": sha256(STAGE_DIR / "people_en.parquet")},
        "counts": {"targets": len(T), "names": len(N), "annotate": len(ann)},
        "outputs": {f: sha256(out / f) for f in ("targets.tsv", "names.tsv")}}, indent=1))


if __name__ == "__main__":
    main()
