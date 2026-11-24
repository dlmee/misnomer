#!/usr/bin/env python3
"""
Step 7b: semi-null names (bucket B7). For each profiled target, two controlled namesakes that share
one famous part and nothing else: the target's first name + an invented surname, and an invented
first name + the target's surname. Compared with the null names (07_null_names.py, both parts
invented), they isolate what one famous part carries (methodology sections 6 and 8).

Same sources and checks as 07_null_names.py (SSA 1960-2020 first names, Census 1990 surnames,
Wikidata collision check).

Design:
  - Targets: every sampled target (targets.tsv, mononym_targets.tsv) in English bucket 1 with a
    finished test 6 profile, i.e. phase 1 plus the four phase-0 test people (Trump, Christ, Ronaldo,
    Monroe; their controls are queued first); two-part names only (a mononym has
    no part to swap). One semi-null name per kept part.
  - Frequency match: the invented part is drawn from the same rank bin (1-100, 101-1k, 1k-10k,
    10k+) as the part it replaces, ranked in the US lists (first names within the target's sex).
    A replaced part that is absent from the US list counts as 10k+.
  - Gender: an invented first name is of the target's sex (SSA sex share >= --sex-share).
  - The invented part must not be a first OR last name (either axis: "Roosevelt" is blocked as a
    first name too) of a sample person in bucket <= --block-bucket (default 2), so it brings no
    famous connotation of its own; held by a less famous sample person
    is only flagged. It must differ from both of the target's parts.
  - Each invented part is used once at most (top-100 bins may repeat).
  - Validation: the full name must not match, casefolded, any Wikidata person label or English
    Wikipedia title; a collision draws a new invented part (semi_null_names_rejected.tsv).
  - EXCLUDE: targets whose Wikidata label in our pull is vandalized (Q162356 "Lady Jane Greykjbh");
    their profile was run under the bad name.
  - Flag only: us_citizen = the target has US citizenship. Non-US targets get US invented parts
    ("Cristiano Hewgley"); the user accepted this culture mismatch (2026-11-22).

Writes semi_null_names.tsv (kind b7), semi_null_names_rejected.tsv, semi_null_names_manifest.json
and the batch queue test_06/profiles/queue_b7.tsv (phase 5).

    python data/misnomer/version_2/07b_semi_null_names.py
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

EXCLUDE = {"Q162356": "vandalized label in our pull: 'Lady Jane Greykjbh'"}
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "census_data"
WD = HERE / "wikidata"
BINS = [(1, 100), (101, 1000), (1001, 10000), (10001, 10 ** 9)]
BIN_NAMES = ["top100", "101-1k", "1k-10k", "10k+"]
FIRST_OK = re.compile(r"[A-Za-z]{2,}")
LAST_OK = re.compile(r"[A-Za-z]+(['-][A-Za-z]+)?")
SEX = {"male": "M", "female": "F"}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bin_of(rank):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= rank <= hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sex-share", type=float, default=0.9)
    ap.add_argument("--block-bucket", type=int, default=2)
    ap.add_argument("--seed", type=int, default=77)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    ssa = pd.read_csv(SRC / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    ssa["sex_share"] = ssa.births / ssa.name.map(ssa.groupby("name").births.sum())
    ssa["rank"] = ssa.groupby("sex").births.rank(ascending=False, method="first").astype(int)
    first_rank = {(r.name.casefold(), r.sex): r.rank for r in ssa.itertuples()}     # all names, for the replaced part
    ssa = ssa[ssa.name.map(lambda s: bool(FIRST_OK.fullmatch(s))) & (ssa.sex_share >= a.sex_share)].copy()
    ssa["bin"] = ssa["rank"].map(bin_of)
    sur = pd.read_csv(SRC / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    last_rank = {n.casefold(): r for n, r in zip(sur.name, sur["rank"])}
    sur = sur[sur.name.map(lambda s: bool(LAST_OK.fullmatch(s)) and len(s) >= 2)].copy()
    sur["bin"] = sur["rank"].map(bin_of)

    print("loading Wikidata labels …", flush=True)
    taken = set()
    for f in sorted(WD.glob("labels_*.parquet")):
        taken |= {s.casefold() for s in pd.read_parquet(f, columns=["label"]).label.dropna()}
    taken |= {s.casefold() for s in pd.read_parquet(WD / "sitelinks_en.parquet", columns=["title"]).title}
    nodes = pd.concat([pd.read_csv(HERE / f, sep="\t", dtype=str, keep_default_na=False)
                       for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid").reset_index(drop=True)
    nodes["b"] = pd.to_numeric(nodes.bucket_en, errors="coerce")
    nodes["f_cf"], nodes["l_cf"] = nodes["first"].str.casefold(), nodes["last"].str.casefold()
    best_first = nodes[nodes.f_cf != ""].groupby("f_cf").b.min()
    best_last = nodes[nodes.l_cf != ""].groupby("l_cf").b.min()
    best_any = pd.concat([best_first, best_last]).groupby(level=0).min()     # either axis, for blocking
    nodes = nodes.set_index("qid")

    logs = pd.concat([pd.read_csv(f, sep="\t", dtype=str) for f in glob.glob(str(HERE / "test_06/profiles/batch_log*.tsv"))])
    tgt = pd.concat([pd.read_csv(HERE / f, sep="\t", dtype=str) for f in ("targets.tsv", "mononym_targets.tsv")])
    ok = logs[logs.status == "ok"].qid
    tq = sorted(set(ok) & set(tgt.qid) & set(nodes.index[nodes.bucket_en == "1"]))
    T = nodes.loc[tq]
    skipped = {"excluded": {q: EXCLUDE[q] for q in T.index if q in EXCLUDE}, "mononym": int((T["last"] == "").sum()), "no_gender": int((~T.gender.isin(SEX)).sum())}
    T = T[~T.index.isin(EXCLUDE) & (T["first"] != "") & (T["last"] != "") & T.gender.isin(SEX)]

    pools = {("f", s, i): [] for s in "FM" for i in range(4)} | {("l", i): [] for i in range(4)}
    for r in ssa.itertuples():
        if best_any.get(r.name.casefold(), 99) > a.block_bucket:
            pools[("f", r.sex, r.bin)].append(r.name)
    for r in sur.itertuples():
        if best_any.get(r.name.casefold(), 99) > a.block_bucket:
            pools[("l", r.bin)].append(r.name)
    for p in pools.values():
        rng.shuffle(p)
    orig = {k: list(v) for k, v in pools.items()}
    used = set()
    fr, sr = ssa.set_index(["name", "sex"]), sur.set_index("name")

    def take(key, avoid):
        p = pools[key]
        while True:
            if not p:
                if key[-1] != 0:
                    raise RuntimeError(f"pool exhausted: {key}")
                p.extend(orig[key]); rng.shuffle(p)
            x = p.pop()
            if x.casefold() in avoid or (x.casefold() in used and key[-1] != 0):
                continue
            used.add(x.casefold())
            return x

    out, rejected = [], []
    jobs = [(q, axis) for q in T.index for axis in ("first", "last")]
    rng.shuffle(jobs)
    for q, kept in jobs:
        t = T.loc[q]
        sex = SEX[t.gender]
        avoid = {t["first"].casefold(), t["last"].casefold()}
        if kept == "first":                               # invent the surname
            rr = last_rank.get(t["last"].casefold())
            bi = bin_of(rr) if rr else 3
            while True:
                inv = take(("l", bi), avoid)
                full = f"{t['first']} {inv}"
                if full.casefold() not in taken:
                    break
                rejected.append({"name": full, "target_qid": q, "kept": kept, "reason": "wikidata label"})
            first, last, inv_rank, inv_freq = t["first"], inv, int(sr.loc[inv]["rank"]), float(sr.loc[inv].pct)
            inv_flag = best_last.get(inv.casefold(), "")
        else:                                             # invent the first name
            rr = first_rank.get((t["first"].casefold(), sex))
            bi = bin_of(rr) if rr else 3
            while True:
                inv = take(("f", sex, bi), avoid)
                full = f"{inv} {t['last']}"
                if full.casefold() not in taken:
                    break
                rejected.append({"name": full, "target_qid": q, "kept": kept, "reason": "wikidata label"})
            first, last = inv, t["last"]
            inv_rank, inv_freq = int(fr.loc[(inv, sex)]["rank"]), int(fr.loc[(inv, sex)].births)
            inv_flag = best_first.get(inv.casefold(), "")
        out.append({"id": f"B7_{q}_{kept}", "name": f"{first} {last}", "kind": "b7",
                    "target_qid": q, "target_name": t["name"], "axis": kept, "shared_name": t[kept],
                    "first": first, "last": last, "sex": sex, "target_bucket": t.bucket_en,
                    "replaced_part": t["last" if kept == "first" else "first"], "replaced_rank": rr or "",
                    "bin": BIN_NAMES[bi], "invented_part": inv, "invented_rank": inv_rank,
                    "invented_freq": inv_freq, "invented_in_sample_best_bucket": inv_flag,
                    "us_citizen": "United States" in t.citizenship})

    df = pd.DataFrame(out)
    first = {"Q22686", "Q302", "Q11571", "Q4616"}            # the test people's controls run first
    df = df.sort_values("target_qid", key=lambda c: ~c.isin(first), kind="stable").reset_index(drop=True)
    df.to_csv(HERE / "semi_null_names.tsv", sep="\t", index=False)
    pd.DataFrame(rejected, columns=["name", "target_qid", "kept", "reason"]).to_csv(
        HERE / "semi_null_names_rejected.tsv", sep="\t", index=False)
    qp = HERE / "test_06" / "profiles" / "queue_b7.tsv"
    pd.DataFrame({"order": range(len(df)), "phase": "5", "qid": df.id, "name": df.name,
                  "why": "semi-null, kept " + df.axis + " of " + df.target_name}).to_csv(qp, sep="\t", index=False)
    stats = {"names": len(df), "targets": int(df.target_qid.nunique()), "skipped_targets": skipped,
             "rejected_wikidata": len(rejected), "by_axis_bin": {f"{k[0]} kept, {k[1]}": int(v) for k, v in df.groupby(["axis", "bin"]).size().items()},
             "replaced_part_absent_from_us_list": int((df.replaced_rank == "").sum()),
             "us_citizen_targets": int(df.drop_duplicates("target_qid").us_citizen.sum()),
             "invented_part_in_sample": int((df.invented_in_sample_best_bucket != "").sum())}
    (HERE / "semi_null_names_manifest.json").write_text(json.dumps({
        "script": Path(__file__).name, "script_sha256": sha256(__file__), "settings": vars(a),
        "bins": dict(zip(BIN_NAMES, BINS)),
        "inputs": {f: sha256(SRC / f) for f in ("ssa_first_names_1960_2020.tsv", "census_1990_surnames.tsv")},
        "queue": str(qp.relative_to(HERE)), "stats": stats,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
