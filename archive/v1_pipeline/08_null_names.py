#!/usr/bin/env python3
"""
Step 7: null names. 500 invented full names (first + surname) from US population name lists,
stratified by how common each part is, and checked against Wikidata. Their profiles (test 6) are
the "unknown person" baseline for bleed (methodology sections 6 and 8).

Sources (07_name_sources.py, in source_data/census/):
  first names  ssa_first_names_1960_2020.tsv   SSA births 1960-2020 per (name, sex)
  surnames     census_1990_surnames.tsv        Census 1990 surnames, rank by population share

Design:
  - Frequency bins by rank, for both parts: 1-100, 101-1,000, 1,001-10,000, 10,001+. First names
    are ranked within their sex by births. 4 x 4 = 16 pairings (e.g. common first + rare surname),
    each with an equal share of the --n names (500 -> 31 or 32 per cell).
  - Sex: alternates female / male within each cell. A first name is used for one sex only if at
    least --sex-share (0.9) of its 1960-2020 births are that sex, so its gender is clear.
  - Parts are drawn uniformly within their bin (not weighted by frequency) and each part is used
    once at most, except in the top-100 bins, which are too small (4 cells x 31 names > 100
    surnames) and may repeat a part. Parts must be letters only (surnames may have one apostrophe or hyphen),
    at least 2 letters.
  - Validation: the full name must not match, casefolded, any person label in any language
    (wikidata/labels_*.parquet) or English Wikipedia article title (sitelinks_en). A collision
    rejects the pair; the first name goes back to its pool and a new surname is drawn (recorded in null_names_rejected.tsv).
    This catches e.g. "John Smith". It does not check aliases or people outside our Wikidata pull.
  - Flags only (not filters): first_in_sample / last_in_sample = the part is a first / last name
    of a person in our sample (nodes.tsv, mononym_nodes.tsv), with the best fame bucket.
  - Queue order interleaves the 16 cells (round robin, cells in random order), so any finished
    prefix of the batch is balanced across pairings.

Writes null_names.tsv, null_names_rejected.tsv, null_names_manifest.json, and the batch queue
generated_data/profiles/queue_null.tsv (phase 4).

    python pipeline/08_null_names.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from paths import CENSUS_DIR, GRAPH_DIR, NAMES_DIR, PROFILES_DIR, ROOT, WIKIDATA_DIR

SRC = CENSUS_DIR
WD = WIKIDATA_DIR
BINS = [(1, 100), (101, 1000), (1001, 10000), (10001, 10 ** 9)]
BIN_NAMES = ["top100", "101-1k", "1k-10k", "10k+"]
FIRST_OK = re.compile(r"[A-Za-z]{2,}")
LAST_OK = re.compile(r"[A-Za-z]+(['-][A-Za-z]+)?")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bin_of(rank):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= rank <= hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--sex-share", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    ssa = pd.read_csv(SRC / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    tot = ssa.groupby("name").births.sum()
    ssa["sex_share"] = ssa.births / ssa.name.map(tot)
    ssa = ssa[ssa.name.map(lambda s: bool(FIRST_OK.fullmatch(s)))]
    ssa["rank"] = ssa.groupby("sex").births.rank(ascending=False, method="first").astype(int)
    ssa = ssa[ssa.sex_share >= a.sex_share]
    ssa["bin"] = ssa["rank"].map(bin_of)
    sur = pd.read_csv(SRC / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    sur = sur[sur.name.map(lambda s: bool(LAST_OK.fullmatch(s)) and len(s) >= 2)]
    sur["bin"] = sur["rank"].map(bin_of)

    print("loading Wikidata labels …", flush=True)
    taken = set()
    for f in sorted(WD.glob("labels_*.parquet")):
        taken |= {s.casefold() for s in pd.read_parquet(f, columns=["label"]).label.dropna()}
    taken |= {s.casefold() for s in pd.read_parquet(WD / "sitelinks_en.parquet", columns=["title"]).title}
    nodes = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", dtype=str, keep_default_na=False)
                       for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid")
    nodes = nodes.reset_index(drop=True)
    nodes["b"] = pd.to_numeric(nodes.bucket_en, errors="coerce")
    nodes["f_cf"], nodes["l_cf"] = nodes["first"].str.casefold(), nodes["last"].str.casefold()
    best_first = nodes[nodes.f_cf != ""].groupby("f_cf").b.min()
    best_last = nodes[nodes.l_cf != ""].groupby("l_cf").b.min()

    cells = [(fi, li) for fi in range(4) for li in range(4)]
    quota = {c: a.n // len(cells) + (k < a.n % len(cells)) for k, c in enumerate(cells)}
    pools = {}
    for sex in ("F", "M"):
        for fi in range(4):
            names = ssa[(ssa.sex == sex) & (ssa.bin == fi)].name.tolist()
            rng.shuffle(names)
            pools[("f", sex, fi)] = names
    for li in range(4):
        names = sur[sur.bin == li].name.tolist()
        rng.shuffle(names)
        pools[("l", li)] = names
    used_f, used_l = set(), set()
    fr = ssa.set_index(["name", "sex"])
    sr = sur.set_index("name")

    orig = {k: list(v) for k, v in pools.items()}

    def take(key, used):
        p = pools[key]
        while True:
            if not p:
                if key[-1] != 0:
                    raise RuntimeError(f"pool exhausted: {key}")
                p.extend(orig[key])          # top-100 bins are small: reuse allowed there
                rng.shuffle(p)
            x = p.pop()
            if x.casefold() not in used or key[-1] == 0:
                used.add(x.casefold())
                return x

    def give_back(key, x):
        pools[key].insert(rng.randrange(len(pools[key]) + 1), x)

    out, rejected = [], []
    for (fi, li) in cells:
        k = 0
        while k < quota[(fi, li)]:
            sex = "F" if k % 2 == 0 else "M"
            f, l = take(("f", sex, fi), used_f), take(("l", li), used_l)
            full = f"{f} {l}"
            if full.casefold() in taken:
                rejected.append({"name": full, "first_bin": BIN_NAMES[fi], "last_bin": BIN_NAMES[li], "reason": "wikidata label"})
                used_f.discard(f.casefold())       # the first name goes back; a new surname is drawn
                give_back(("f", sex, fi), f)
                continue
            r1, r2 = fr.loc[(f, sex)], sr.loc[l]
            out.append({"name": full, "kind": "null", "first": f, "last": l, "sex": sex,
                        "cell": f"{BIN_NAMES[fi]} x {BIN_NAMES[li]}", "first_bin": BIN_NAMES[fi], "last_bin": BIN_NAMES[li],
                        "first_rank": int(r1["rank"]), "first_births": int(r1.births), "first_sex_share": round(float(r1.sex_share), 3),
                        "last_rank": int(r2["rank"]), "last_pct": float(r2.pct),
                        "first_in_sample_best_bucket": best_first.get(f.casefold(), ""),
                        "last_in_sample_best_bucket": best_last.get(l.casefold(), "")})
            k += 1

    df = pd.DataFrame(out)
    by_cell = {c: df[df.cell == c].index.tolist() for c in df.cell.unique()}
    order_cells = list(by_cell)
    rng.shuffle(order_cells)
    order = []
    while any(by_cell.values()):
        for c in order_cells:
            if by_cell[c]:
                order.append(by_cell[c].pop(0))
    df = df.loc[order].reset_index(drop=True)
    df.insert(0, "id", [f"NULL{i + 1:04d}" for i in range(len(df))])
    NAMES_DIR.mkdir(parents=True, exist_ok=True); PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(NAMES_DIR / "null_names.tsv", sep="\t", index=False)
    pd.DataFrame(rejected, columns=["name", "first_bin", "last_bin", "reason"]).to_csv(NAMES_DIR / "null_names_rejected.tsv", sep="\t", index=False)
    q = pd.DataFrame({"order": range(len(df)), "phase": "4", "qid": df.id, "name": df.name,
                      "why": "null name (" + df.cell + ", " + df.sex + ")"})
    qp = PROFILES_DIR / "queue_null.tsv"
    q.to_csv(qp, sep="\t", index=False)
    stats = {"names": len(df), "rejected_wikidata": len(rejected), "by_cell": df.cell.value_counts().to_dict(),
             "by_sex": df.sex.value_counts().to_dict(),
             "first_part_in_sample": int((df.first_in_sample_best_bucket != "").sum()),
             "last_part_in_sample": int((df.last_in_sample_best_bucket != "").sum()),
             "pool_sizes": {"first_F": [int(((ssa.sex == "F") & (ssa.bin == i)).sum()) for i in range(4)],
                            "first_M": [int(((ssa.sex == "M") & (ssa.bin == i)).sum()) for i in range(4)],
                            "last": [int((sur.bin == i).sum()) for i in range(4)]}}
    (NAMES_DIR / "null_names_manifest.json").write_text(json.dumps({
        "script": Path(__file__).name, "script_sha256": sha256(__file__), "settings": vars(a),
        "bins": dict(zip(BIN_NAMES, BINS)), "inputs": {f: sha256(SRC / f) for f in ("ssa_first_names_1960_2020.tsv", "census_1990_surnames.tsv")},
        "queue": str(qp.relative_to(ROOT)), "stats": stats,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
