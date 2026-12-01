#!/usr/bin/env python3
"""
Step 10: semi-null names, 100 per famous name part: "Donald" + 100 invented surnames, 100 invented
given names + "Trump". Every part of one side and sex uses the same partner list, and the names are
compared with the null names (step 08). Larger successor of step 09.

Design:
  - Kept parts: first name and surname of every English bucket-1 target. Parts shared by several
    targets of one sex are one part. Left out: mononyms, unclear gender, EXCLUDE, family-first names
    (Kim Il-sung: an invented surname after the given name would not be the same name form).
    EPITHETS adds targets whose second part is an epithet (Alexander + "the Great").
  - Partners: --partners (100) invented surnames, and as many given names per sex, from the SSA and
    Census lists; rank bins 101-1k, 1k-10k, 10k+ in turn (top 100 left out: too many real holders).
    No partner is a name part of a sample person in bucket <= --block-bucket. --spares extra partners
    replace pairs that match a Wikidata label or English title (casefolded); such a part then has a
    partner the others lack (column partner says which). Null names' parts may reappear.
  - Queue: person by person, all 100 given-name and 100 surname names of one target before the next.
    Targets that are complete first (profiled, and every sampled real namesake profiled): FIRST in its
    order, then by step 1 top score; then the remaining targets by the same score. A part shared with
    an earlier target (Trump / Trump Jr.) is not repeated.

Writes generated_data/names/panel_parts.tsv, panel_partners.tsv, panel_names.tsv, panel_rejected.tsv,
panel_plan.tsv, panel_manifest.json and generated_data/profiles/queue_panel.tsv (phase 6).

    python pipeline/10_semi_null_panel.py
    python pipeline/11_profile_people.py --queue generated_data/profiles/queue_panel.tsv \\
        --out generated_data/profiles_panel --step1-only --passes 10 --worker-id a --model google/gemma-4-e4b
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

EXCLUDE = {"Q162356": "vandalized label in our pull: 'Lady Jane Greykjbh'"}
EPITHETS = {"Q8409": ("Alexander", "the Great")}     # qid: kept name, epithet
FIRST = ["Q22686", "Q8409", "Q11571", "Q4616", "Q302"]      # Trump, Alexander, Ronaldo, Monroe, Christ (those complete)
SEX = {"male": "M", "female": "F"}
BINS = [(101, 1000), (1001, 10000), (10001, 10 ** 9)]
FIRST_OK = re.compile(r"[A-Z][a-z]+")
LAST_OK = re.compile(r"[A-Za-z]{2,}")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partners", type=int, default=100)
    ap.add_argument("--spares", type=int, default=200)
    ap.add_argument("--sex-share", type=float, default=0.9)
    ap.add_argument("--block-bucket", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1010)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    ssa = pd.read_csv(CENSUS_DIR / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    ssa["share"] = ssa.births / ssa.name.map(ssa.groupby("name").births.sum())
    ssa["rank"] = ssa.groupby("sex").births.rank(ascending=False, method="first").astype(int)
    frank = {(r.name.casefold(), r.sex): (r.rank, r.peak_year) for r in ssa.itertuples()}
    sur = pd.read_csv(CENSUS_DIR / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    lrank = {n.casefold(): (r, None) for n, r in zip(sur.name, sur["rank"])}
    both = lambda f: pd.concat([read(GRAPH_DIR / f"{f}.tsv"), read(GRAPH_DIR / f"mononym_{f}.tsv")], ignore_index=True)
    nodes = both("nodes").drop_duplicates("qid").set_index("qid")
    famous = nodes[pd.to_numeric(nodes.bucket_en, errors="coerce") <= a.block_bucket]
    blocked = {x.casefold() for c in ("first", "last") for x in famous[c] if x}
    fpool = {s: [(r.name, r.rank, r.peak_year) for r in ssa[(ssa.sex == s) & (ssa.share >= a.sex_share)].itertuples()
                 if FIRST_OK.fullmatch(r.name) and r.name.casefold() not in blocked] for s in "FM"}
    lpool = [(n, r, None) for n, r in zip(sur.name, sur["rank"]) if LAST_OK.fullmatch(n) and n.casefold() not in blocked]

    print("loading Wikidata labels …", flush=True)
    taken = set()
    for f in sorted(WIKIDATA_DIR.glob("labels_*.parquet")):
        taken |= {s.casefold() for s in pd.read_parquet(f, columns=["label"]).label.dropna()}
    taken |= {s.casefold() for s in pd.read_parquet(WIKIDATA_DIR / "sitelinks_en.parquet", columns=["title"]).title}

    # partners: side of the PARTNER ("last" = invented surname, for a kept first name)
    used, partners = set(), {}
    total = a.partners + a.spares
    for key, pool in (("last", lpool), ("first_F", fpool["F"]), ("first_M", fpool["M"])):
        by = [[x for x in pool if lo <= x[1] <= hi] for lo, hi in BINS]
        out = []
        while len(out) < total:
            x = rng.choice(by[len(out) % 3])
            if x[0].casefold() not in used:
                used.add(x[0].casefold()); out.append(x)
        partners[key] = out

    # kept parts
    t = both("targets")
    t = t[t.qid.map(nodes.bucket_en) == "1"].drop_duplicates("qid").set_index("qid")
    skipped, eligible = {}, []
    for q in t.index:
        n = nodes.loc[q]
        if q in EXCLUDE: skipped[q] = EXCLUDE[q]
        elif n.gender not in SEX: skipped[q] = "gender"
        elif q in EPITHETS: eligible.append((q, EPITHETS[q][0], EPITHETS[q][1]))
        elif not n["first"] or not n["last"]: skipped[q] = "mononym"
        elif n["name"].casefold().startswith(n["last"].casefold() + " "): skipped[q] = "family-first"
        else: eligible.append((q, n["first"], n["last"]))
    parts, keyed = [], {}
    for q, f, l in eligible:
        sex = SEX[nodes.at[q, "gender"]]
        for side, part in (("first", f), ("last", l)):
            k = (side, part.casefold(), sex)
            if k not in keyed:
                info = frank.get((part.casefold(), sex)) if side == "first" else lrank.get(part.casefold())
                keyed[k] = {"side": side, "part": part, "sex": sex, "targets": [], "info": info,
                            "epithet": q in EPITHETS and side == "last"}
                parts.append(keyed[k])
            keyed[k]["targets"].append(q)
    for i, p in enumerate(parts):
        p["id"] = f"F{i + 1:03d}"
    rejected, names = [], []
    for p in parts:
        key = "last" if p["side"] == "first" else f"first_{p['sex']}"
        tag, slot = "S" if p["side"] == "first" else "G", 0
        for j, (x, rk, _) in enumerate(partners[key]):
            if slot == a.partners:
                break
            full = f"{p['part']} {x}" if p["side"] == "first" else f"{x} {p['part']}"
            if full.casefold() in taken:
                rejected.append({"name": full, "part_id": p["id"], "partner": f"{tag}{j + 1:03d}", "reason": "wikidata label or title"})
                continue
            names.append({"id": f"{p['id']}{tag}{j + 1:03d}", "name": full, "kind": "semi_null", "part_id": p["id"],
                          "part": p["part"], "side": p["side"], "sex": p["sex"], "partner": f"{tag}{j + 1:03d}", "partner_name": x,
                          "partner_rank": rk, "slot": slot,
                          "target_qids": "|".join(p["targets"])})
            slot += 1
        assert slot == a.partners, f"too few partners for {p['part']}"

    # queue order: complete targets first
    logs = [read(f) for f in sorted(PROFILES_DIR.glob("batch_log*.tsv"))]
    done = set(pd.concat(logs).query("status == 'ok'").qid) if logs else set()
    s1 = (pd.concat([pd.read_csv(f, sep="\t", usecols=["qid", "s1_score"]) for f in sorted(PROFILES_DIR.glob("profiles_long*.tsv"))])
          .groupby("qid").s1_score.max()) if done else pd.Series(dtype=float)
    members = both("edges").groupby("target_qid").member_qid.agg(set)
    complete = {q for q, _, _ in eligible if q in done and members.get(q) and members[q] <= done}
    qids = sorted((q for q, _, _ in eligible), key=lambda q: (q not in complete, FIRST.index(q) if q in FIRST else len(FIRST), -s1.get(q, 0)))
    order = {q: i for i, q in enumerate(qids)}
    N = pd.DataFrame(names)
    N["_o"] = N.target_qids.map(lambda x: min(order[q] for q in x.split("|")))
    N["queued_for"] = N._o.map(lambda i: qids[i])
    N["complete"] = N.queued_for.isin(complete)
    Q = N.sort_values(["_o", "slot", "side"], kind="stable")
    plan = pd.DataFrame([{"order": i + 1, "qid": q, "target": nodes.at[q, "name"], "complete": q in complete,
                          "entourage_profiled": len(members.get(q, set()) & done) if q in members.index else 0,
                          "entourage_total": len(members[q]) if q in members.index else 0,
                          "given": int(((N.queued_for == q) & (N.side == "first")).sum()), "surname": int(((N.queued_for == q) & (N.side == "last")).sum())}
                         for i, q in enumerate(qids)])
    plan.to_csv(NAMES_DIR / "panel_plan.tsv", sep="\t", index=False)
    NAMES_DIR.mkdir(parents=True, exist_ok=True); PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    N.drop(columns="_o").to_csv(NAMES_DIR / "panel_names.tsv", sep="\t", index=False)
    pd.DataFrame([{"part_id": p["id"], "side": p["side"], "part": p["part"], "sex": p["sex"], "us_listed": p["info"] is not None,
                   "rank": p["info"][0] if p["info"] else "", "peak_year": (p["info"][1] or "") if p["info"] else "", "epithet": p["epithet"],
                   "target_qids": "|".join(p["targets"]), "targets": "|".join(nodes.at[q, "name"] for q in p["targets"])}
                  for p in parts]).to_csv(NAMES_DIR / "panel_parts.tsv", sep="\t", index=False)
    pd.DataFrame([{"partner": f"{'S' if k == 'last' else 'G'}{j + 1:03d}", "set": k, "name": x[0], "rank": x[1]}
                  for k, v in partners.items() for j, x in enumerate(v)]).to_csv(NAMES_DIR / "panel_partners.tsv", sep="\t", index=False)
    pd.DataFrame(rejected, columns=["name", "part_id", "partner", "reason"]).to_csv(NAMES_DIR / "panel_rejected.tsv", sep="\t", index=False)
    qp = PROFILES_DIR / "queue_panel.tsv"
    pd.DataFrame({"order": range(len(Q)), "phase": "6", "qid": Q.id, "name": Q["name"],
                  "why": "semi-null, kept " + Q.side + " " + Q.part}).to_csv(qp, sep="\t", index=False)
    stats = {"targets": len(eligible), "skipped": pd.Series(list(skipped.values())).value_counts().to_dict(), "famous_parts": len(parts),
             "names": len(N), "duplicate_names": int(N.name.duplicated().sum()), "rejected_wikidata": len(rejected),
             "parts_not_us_listed": sum(p["info"] is None for p in parts), "complete_targets": len(complete), "names_for_complete": int(N.complete.sum())}
    (NAMES_DIR / "panel_manifest.json").write_text(json.dumps({
        "script": Path(__file__).name, "script_sha256": sha256(__file__), "settings": vars(a), "skipped": skipped, "stats": stats,
        "inputs": {f: sha256(CENSUS_DIR / f) for f in ("ssa_first_names_1960_2020.tsv", "census_1990_surnames.tsv")},
        "queue": str(qp.relative_to(ROOT)), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2, default=str))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
