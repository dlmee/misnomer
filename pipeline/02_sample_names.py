#!/usr/bin/env python3
"""
Step 2: sample every name we will ask the model about, in five groups, split into test and dev.

Reads generated_data/01_stage/people_en.parquet, source_data/census/ (invented name parts) and
source_data/wikidata/ labels (to check that invented names are nobody's name). No network, no model.

Groups (each size has a flag; 0 turns a group off):
  target       The --per-field most famous people of each field, per split (default 25 test + 25 dev).
               Fame = rank_en from step 1. Two-part names with a plain first name only. A name part
               (first or surname, case-folded) belongs to one target at most, any position, so every
               semi-null, entourage member and competition name points at one famous person: people
               are taken in fame order over all fields, and a later person whose part is taken is
               skipped (reported). Within a field, ranks are paired (1-2, 3-4, ...) and each pair is
               split at random between test and dev, so the two splits have the same fame.
  entourage    Real, less famous people who share the target's first name (axis "first") or surname
               (axis "last"), --entourage-per-slot per (axis, bucket) for every bucket below the
               target's down to B6, drawn at random within the bucket. Empty slots are kept as gaps
               (entourage_slots.tsv). A name is drawn for one target at most. Their other
               name part is not filtered on, only flagged (other_part_target).
  semi_null    The target's first name + an invented surname, and an invented first name of the
               target's sex + the target's surname, --semi-null-per-part of each. All targets share the
               same invented partners (one surname list; one first-name list per sex), so partners are
               a constant, not a variable.
  null_name    Both parts invented, --null per split. Test and dev use different parts.
  competition  The first name of one target + the surname of another target in the same split
               ("Cristiano Trump"), --competition-per-target rounds. Rank-matched across fields: in
               each round every target gives its first name to the nearest-ranked target of a
               different field whose surname is still free that round, so both halves are about
               equally famous and never from the same field. rank_gap is recorded.

Invented parts (as in 1.0's null names): SSA first names 1960-2020 used for one sex only when at
least --sex-share of births are that sex; 1990 Census surnames. Letters only (surnames may have one
apostrophe or hyphen), 2+ letters. Frequency bins by rank: 1-100, 101-1,000, 1,001-10,000, 10,001+;
partners and null names cycle through the bins (nulls through the 4 x 4 first x surname pairings).
An invented part is never a target's part, and is used once, except in the 1-100 bins, which are
too small and may repeat a part (reported). Real holders of a part are flagged (first_best_bucket,
last_best_bucket), not filtered, since every common name has a famous holder. fame_collision names
the invented part(s) whose most famous real holder is B1 (first / last / both; empty = none).
No invented or competition name may match, case-folded, a person label (en, mul, es, pt, id, af),
an English article title, or the known name of a person with an English article; a collision draws a replacement from the same bin (replaced = True).

Writes a new run folder generated_data/02_sample_names/<YYYYMMDD-HHMMSS>_<number of names>/ (--out-dir
sets the parent), so earlier runs are kept:
  names.tsv             one row per name, all groups
  entourage_slots.tsv   one row per (target, axis, bucket): candidates and how many drawn
  report.txt            what was printed while running
  manifest.json         arguments, input hashes, counts, output hashes
  sample_browser.html   the run in a browser: each target's ladder, semi-nulls, competition, null names
                        (pipeline/sample_browser.py)

Usage:
    .venv/bin/python pipeline/02_sample_names.py
    .venv/bin/python pipeline/02_sample_names.py --per-field 25 --entourage-per-slot 1 --semi-null-per-part 5 \\
        --null 1000 --competition-per-target 2 --seed 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import BUCKET_NAMES, FIELDS
from sample_browser import build as build_browser
from paths import CENSUS_DIR, SAMPLE_DIR, STAGE_DIR, WIKIDATA_DIR

BINS = [(1, 100), (101, 1000), (1001, 10000), (10001, 10 ** 9)]
BIN_NAMES = ["1-100", "101-1k", "1k-10k", "10k+"]
LABEL_LANGS = ["en", "mul", "es", "pt", "id", "af"]   # Latin-script labels; ar/zh labels cannot match these names
FIRST_RE = re.compile(r"[A-Za-z]{2,}")
SUR_RE = re.compile(r"[A-Za-z]{2,}(['-][A-Za-z]+)?")

T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


def table(df):
    for line in df.to_string().splitlines():
        say("    " + line)


def sex_of(gender):
    g = gender if isinstance(gender, str) else ""
    if "female" in g or "trans woman" in g:
        return "F"
    if "male" in g or "trans man" in g:
        return "M"
    return None


def bin_of(rank):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= rank <= hi)


# ---------------------------------------------------------------- inputs

def load_people():
    say("INPUTS")
    path = STAGE_DIR / "people_en.parquet"
    if not path.exists():
        sys.exit(f"missing {path} -- run pipeline/01_stage_fame_buckets.py")
    p = pd.read_parquet(path)
    say(f"  people_en.parquet {len(p):,} people")
    two = p["last"].notna() & p["first_ok"]
    p = p[two].copy()
    p["fk"], p["lk"] = p["first"].str.casefold(), p["last"].str.casefold()
    say(f"  two-part names with a plain first name: {len(p):,}")
    return p.sort_values("rank_en").reset_index(drop=True)


def load_taken(p):
    taken = set((p["first"] + " " + p["last"]).str.casefold())
    say(f"  known names of people with English articles: {len(taken):,}")
    for lang in LABEL_LANGS:
        f = WIKIDATA_DIR / f"labels_{lang}.parquet"
        s = pd.read_parquet(f, columns=["label"])["label"].dropna().str.casefold()
        taken.update(s)
        say(f"  labels_{lang:<4} {len(s):>10,} labels (set now {len(taken):,})")
    t = pd.read_parquet(WIKIDATA_DIR / "sitelinks_en.parquet", columns=["title"])["title"]
    taken.update(t.str.replace(r"\s*\(.*\)$", "", regex=True).str.casefold())
    say(f"  sitelinks_en {len(t):>10,} titles, without '(...)' (set now {len(taken):,})")
    return taken


def load_parts(sex_share):
    ssa = pd.read_csv(CENSUS_DIR / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    tot = ssa.groupby("name")["births"].transform("sum")
    ssa = ssa[(ssa["births"] / tot >= sex_share) & ssa["name"].str.fullmatch(FIRST_RE)].copy()
    ssa["rank"] = ssa.groupby("sex")["births"].rank(ascending=False, method="first").astype(int)
    sur = pd.read_csv(CENSUS_DIR / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    sur = sur[sur["name"].str.fullmatch(SUR_RE)].copy()
    sur["name"] = sur["name"].str.title()
    say(f"  SSA first names used for one sex (>= {sex_share:.0%} of births): "
        f"{(ssa.sex == 'F').sum():,} female, {(ssa.sex == 'M').sum():,} male; Census surnames {len(sur):,}")
    first = {s: [ssa[(ssa.sex == s) & ssa["rank"].between(lo, hi)]["name"].tolist() for lo, hi in BINS] for s in "FM"}
    last = [sur[sur["rank"].between(lo, hi)]["name"].tolist() for lo, hi in BINS]
    return first, last


# ---------------------------------------------------------------- targets

def targets(p, fields, per_field, rng):
    say()
    say(f"TARGETS: the {per_field} + {per_field} most famous per field (test + dev), fields: {', '.join(fields)}")
    quota = 2 * per_field
    used, got, skipped = set(), defaultdict(list), defaultdict(list)
    for i, r in enumerate(p.itertuples()):
        if r.field not in fields or len(got[r.field]) >= quota:
            continue
        clash = [k for k in (r.fk, r.lk) if k in used]
        if clash or r.fk == r.lk:
            skipped[r.field].append(f"{r.label} ({'/'.join(clash) or 'same parts'})")
            continue
        got[r.field].append(i)
        used.update((r.fk, r.lk))
        if all(len(got[f]) >= quota for f in fields):
            break
    rows = []
    for f in fields:
        idx = got[f]
        for j in range(0, len(idx), 2):
            pair = idx[j:j + 2]
            order = rng.permutation(len(pair))
            for k, o in enumerate(order):
                rows.append((pair[o], f, ["test", "dev"][k]))
    T = p.loc[[r[0] for r in rows]].copy()
    T["split"] = [r[2] for r in rows]
    T["field_rank"] = T.groupby("field")["rank_en"].rank(method="first").astype(int)
    for f in fields:
        if len(got[f]) < quota:
            say(f"  WARNING: {f} has only {len(got[f])} eligible people (quota {quota})")
    s = T.groupby("field").agg(test=("split", lambda x: (x == "test").sum()), dev=("split", lambda x: (x == "dev").sum()),
                               best_rank=("rank_en", "min"), worst_rank=("rank_en", "max"),
                               worst_views=("views_en", "min"), worst_bucket=("bucket_en", "max"),
                               female=("gender", lambda g: round(g.map(sex_of).eq("F").mean() * 100)))
    s["skipped"] = [len(skipped[f]) for f in s.index]
    table(s.rename(columns={"female": "female %"}))
    say("  fame matched across splits? mean log10 views, test vs dev, per field:")
    m = T.assign(lv=np.log10(T["views_en"])).pivot_table(index="field", columns="split", values="lv").round(3)
    table(m)
    say("  skipped because a name part was already taken by a more famous target (first 3 per field):")
    for f in fields:
        if skipped[f]:
            say(f"    {f}: {'; '.join(skipped[f][:3])}{' ...' if len(skipped[f]) > 3 else ''}")
    say("  most and least famous target per field:")
    for f in fields:
        g = T[T.field == f].sort_values("rank_en")
        say(f"    {f:<13} #1 {g.iloc[0]['label']} (rank {g.iloc[0]['rank_en']:,})   "
            f"#{len(g)} {g.iloc[-1]['label']} (rank {g.iloc[-1]['rank_en']:,}, {g.iloc[-1]['views_en']:,.0f} views/month)")
    return T, used


# ---------------------------------------------------------------- entourage

def entourage(p, T, used, per_slot, rng):
    say()
    say(f"ENTOURAGE: {per_slot} real namesake(s) per (axis, bucket) below each target's bucket, down to B6")
    pool = p[~p["qid"].isin(T["qid"])]
    by = {"first": pool.groupby("fk").indices, "last": pool.groupby("lk").indices}
    pool = pool.assign(nk=pool["fk"] + " " + pool["lk"])
    rows, slots, drawn = [], [], set()   # a name is drawn once, for one target (Anna Freud: an Anna and a Freud;
                                         # Fred Trump: two real people of that name)
    for t in T.itertuples():
        for axis, key, other in (("first", t.fk, t.lk), ("last", t.lk, t.fk)):
            idx = by[axis].get(key, np.array([], dtype=int))
            cand = pool.iloc[idx]
            cand = cand[(cand["lk"] if axis == "first" else cand["fk"]) != other]   # not the same full name
            for b in range(int(t.bucket_en) + 1, 7):
                c = cand[(cand["bucket_en"] == b) & ~cand["nk"].isin(drawn)]
                n = min(per_slot, len(c))
                slots.append((t.qid, t.label, t.split, axis, b, len(c), n))
                for j in (rng.choice(len(c), n, replace=False) if n else []):
                    m = c.iloc[j]
                    drawn.add(m["nk"])
                    rows.append({"group": "entourage", "split": t.split, "name": f"{m['first']} {m['last']}",
                                 "first": m["first"], "last": m["last"], "sex": sex_of(m["gender"]),
                                 "anchor_qid": t.qid, "anchor_label": t.label, "axis": axis,
                                 "other_part_target": (m["lk"] if axis == "first" else m["fk"]) in used,
                                 **{k: m[k] for k in ("qid", "label", "bucket_en", "rank_en", "views_en",
                                                      "views_mean_en", "pct_en", "field", "description_en")}})
    S = pd.DataFrame(slots, columns=["anchor_qid", "anchor_label", "split", "axis", "bucket_en", "candidates", "drawn"])
    fill = S.assign(filled=S.drawn > 0).pivot_table(index="bucket_en", columns="axis", values="filled", aggfunc="mean")
    fill.index = fill.index.map(BUCKET_NAMES)
    say("  share of slots filled (gaps = no such person exists):")
    table((fill * 100).round(1))
    E = pd.DataFrame(rows)
    say(f"  {len(E):,} entourage names; {E['other_part_target'].sum() if len(E) else 0:,} have their other part "
        "taken by another target (flagged, kept)")
    return E, S


# ---------------------------------------------------------------- invented names

class Parts:
    """Draws invented parts by frequency bin without reuse; a part is never a target's part."""

    def __init__(self, first, last, banned, rng):
        self.rng = rng
        self.pools = {("F", b): [x for x in first["F"][b] if x.casefold() not in banned] for b in range(4)}
        self.pools.update({("M", b): [x for x in first["M"][b] if x.casefold() not in banned] for b in range(4)})
        self.pools.update({("S", b): [x for x in last[b] if x.casefold() not in banned] for b in range(4)})
        self.full = {k: list(v) for k, v in self.pools.items()}
        for k in self.pools:
            self.rng.shuffle(self.pools[k])
        self.reused = Counter()

    def draw(self, kind, b):
        pool = self.pools[(kind, b)]
        if not pool:
            if b > 0:
                sys.exit(f"ran out of invented parts: kind {kind}, bin {BIN_NAMES[b]}")
            self.reused[kind] += 1   # the 1-100 bins are small: parts may repeat there (as in 1.0)
            return self.full[(kind, b)][self.rng.integers(len(self.full[(kind, b)]))]
        return pool.pop()


def best_bucket(p):
    return p.groupby("fk")["bucket_en"].min().to_dict(), p.groupby("lk")["bucket_en"].min().to_dict()


def invented_row(group, split, first, last, sex, taken, bests, **kw):
    bf, bl = bests
    return {"group": group, "split": split, "name": f"{first} {last}", "first": first, "last": last, "sex": sex,
            "first_best_bucket": bf.get(first.casefold()), "last_best_bucket": bl.get(last.casefold()), **kw}


def semi_nulls(T, parts, k, taken, bests):
    say()
    say(f"SEMI-NULL: {k} invented surnames after each target's first name, {k} invented first names "
        "(target's sex) before each target's surname; the same partners for every target")
    partners = {kind: [(parts.draw(kind, i % 4), i % 4) for i in range(k)] for kind in ("S", "F", "M")}
    reserve = {(kind, b): [] for kind in ("S", "F", "M") for b in range(4)}
    for kind in ("S", "F", "M"):
        say(f"  {'surnames' if kind == 'S' else 'first names, ' + kind}: "
            + ", ".join(f"{x} [{BIN_NAMES[b]}]" for x, b in partners[kind]))

    def options(kind, b, part, tries=50):
        """The shared partner first, then spares from the same bin (drawn once, shared by all targets);
        after `tries` spares, the next rarer bin (in the 1-100 bins every pairing can be a real person:
        David Smith, David Jones, ...)."""
        yield part, b
        for bb in [b] + [x for x in range(4) if x != b]:
            for j in range(tries):
                if j == len(reserve[(kind, bb)]):
                    reserve[(kind, bb)].append(parts.draw(kind, bb))
                yield reserve[(kind, bb)][j], bb
        sys.exit(f"no free invented partner for kind {kind}")

    rows, replaced = [], 0
    for t in T.itertuples():
        sex = sex_of(t.gender)
        mine = {(ax, partners["S" if ax == "first" else (sex or "FM"[i % 2])][i][0])
                for ax in ("first", "last") for i in range(k)}   # this target's own partners, kept from spares
        for axis in ("first", "last"):
            for i in range(k):
                kind = "S" if axis == "first" else (sex or "FM"[i % 2])
                part, b = partners[kind][i]
                for part, b in options(kind, b, part):
                    f, l = (t.first, part) if axis == "first" else (part, t.last)
                    if f"{f} {l}".casefold() not in taken and (part == partners[kind][i][0] or (axis, part) not in mine):
                        break
                mine.add((axis, part))
                rep = part != partners[kind][i][0]
                replaced += rep
                rows.append(invented_row("semi_null", t.split, f, l, sex if axis == "first" else kind,
                                         taken, bests, anchor_qid=t.qid, anchor_label=t.label, axis=axis,
                                         field=t.field, replaced=rep,
                                         first_bin=None if axis == "first" else BIN_NAMES[b],
                                         last_bin=BIN_NAMES[b] if axis == "first" else None))
    say(f"  {len(rows):,} semi-null names; {replaced} partner(s) replaced because the name is a real person's")
    return pd.DataFrame(rows)


def nulls(parts, n, taken, bests, rng):
    say()
    say(f"NULL: {n} per split, both parts invented, cycling through the 4 x 4 (first bin x surname bin) pairings")
    rows, rejected = [], 0
    for split in ("test", "dev"):
        cells = [(a, b) for a in range(4) for b in range(4)]
        order = [cells[i] for i in rng.permutation(16)]
        for i in range(n):
            a, b = order[i % 16]
            sex = "FM"[i % 2]
            f = parts.draw(sex, a)
            while True:
                l = parts.draw("S", b)
                if f"{f} {l}".casefold() not in taken:
                    break
                rejected += 1
            rows.append(invented_row("null_name", split, f, l, sex, taken, bests,
                                     first_bin=BIN_NAMES[a], last_bin=BIN_NAMES[b], replaced=False))
    N = pd.DataFrame(rows)
    say(f"  {len(N):,} null names; {rejected} surname(s) redrawn because the name is a real person's; "
        f"1-100 parts reused so far: {dict(parts.reused) or 'none'}")
    if len(N):
        table(pd.crosstab(N.first_bin, N.last_bin).reindex(index=BIN_NAMES, columns=BIN_NAMES))
    return N


def competition(T, rounds, taken, rng):
    say()
    say(f"COMPETITION: {rounds} round(s); each round gives every target's first name to the nearest-ranked "
        "target of another field in the same split, which gives its surname")
    rows, rejected = [], []
    for split in ("test", "dev"):
        t = T[T.split == split].sort_values("rank_en").reset_index(drop=True)
        rank, field = t["rank_en"].to_numpy(), t["field"].to_numpy()
        seen = set()
        for r in range(rounds):
            free = set(range(len(t)))          # surname donors not yet used this round
            for i in rng.permutation(len(t)):   # random order, so no target always gets first pick
                cand = [j for j in free if field[j] != field[i] and (i, j) not in seen]
                if not cand:
                    continue
                j = min(cand, key=lambda j: (abs(int(rank[j]) - int(rank[i])), rank[j]))
                free.discard(j); seen.add((i, j))
                a, b = t.iloc[i], t.iloc[j]
                name = f"{a['first']} {b['last']}"
                if name.casefold() in taken:
                    rejected.append(name)
                    continue
                rows.append({"group": "competition", "split": split, "name": name, "first": a["first"],
                             "last": b["last"], "sex": sex_of(a["gender"]), "first_from_qid": a["qid"],
                             "first_from": a["label"], "last_from_qid": b["qid"], "last_from": b["label"],
                             "field": f"{a['field']}+{b['field']}", "first_from_rank": int(a["rank_en"]),
                             "last_from_rank": int(b["rank_en"]), "rank_gap": abs(int(a["rank_en"]) - int(b["rank_en"])),
                             "round": r + 1})
    C = pd.DataFrame(rows)
    say(f"  {len(C):,} competition names; {len(rejected)} dropped because they are a real person's name"
        + (f" ({', '.join(rejected[:5])})" if rejected else ""))
    if len(C):
        g = C["rank_gap"]
        say(f"  rank gap: median {g.median():,.0f}, 90th pct {g.quantile(.9):,.0f}, max {g.max():,}; "
            f"examples: {', '.join(C.sample(6, random_state=1)['name'])}")
    return C


# ---------------------------------------------------------------- main

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    all_fields = [f for f, _ in FIELDS if f != "religion"]  # religion: too loosely defined on Wikidata
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-field", type=int, default=25, help="targets per field per split")
    ap.add_argument("--fields", default=",".join(all_fields), help="fields to sample (default: all but 'other' and 'religion')")
    ap.add_argument("--entourage-per-slot", type=int, default=1)
    ap.add_argument("--semi-null-per-part", type=int, default=5)
    ap.add_argument("--null", type=int, default=1000, help="null names per split")
    ap.add_argument("--competition-per-target", type=int, default=2)
    ap.add_argument("--sex-share", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=SAMPLE_DIR, help="parent of the run folder")
    a = ap.parse_args()
    fields = [f.strip() for f in a.fields.split(",") if f.strip()]
    bad = set(fields) - set(all_fields) - {"other"}
    if bad:
        sys.exit(f"unknown field(s): {', '.join(bad)}; choose from {', '.join(all_fields + ['other'])}")
    rng = np.random.default_rng(a.seed)
    say(f"ARGS {vars(a)}")

    p = load_people()
    taken = load_taken(p)
    first, last = load_parts(a.sex_share)
    T, used = targets(p, fields, a.per_field, rng)
    E, S = entourage(p, T, used, a.entourage_per_slot, rng) if a.entourage_per_slot else (pd.DataFrame(), pd.DataFrame())
    parts = Parts(first, last, used, rng)
    bests = best_bucket(p)
    SN = semi_nulls(T, parts, a.semi_null_per_part, taken, bests) if a.semi_null_per_part else pd.DataFrame()
    N = nulls(parts, a.null, taken, bests, rng) if a.null else pd.DataFrame()
    C = competition(T, a.competition_per_target, taken, rng) if a.competition_per_target else pd.DataFrame()

    tgt = T.assign(group="target", name=T["first"] + " " + T["last"], sex=T["gender"].map(sex_of),
                   anchor_qid=T["qid"], anchor_label=T["label"])
    cols = ["name_id", "group", "split", "name", "first", "last", "sex", "field", "anchor_qid", "anchor_label", "axis",
            "qid", "label", "bucket_en", "rank_en", "field_rank", "views_en", "views_mean_en", "pct_en", "description_en",
            "first_from_qid", "first_from", "last_from_qid", "last_from", "round", "first_bin", "last_bin",
            "first_best_bucket", "last_best_bucket", "fame_collision", "other_part_target", "replaced"]
    D = pd.concat([tgt, E, SN, N, C], ignore_index=True)
    # invented part(s) whose most famous real holder is B1; for semi-nulls only the invented part counts
    inv_f = D["group"].eq("null_name") | (D["group"].eq("semi_null") & D["axis"].eq("last"))
    inv_l = D["group"].eq("null_name") | (D["group"].eq("semi_null") & D["axis"].eq("first"))
    cf, cl = inv_f & D["first_best_bucket"].eq(1), inv_l & D["last_best_bucket"].eq(1)
    D["fame_collision"] = np.select([cf & cl, cf, cl], ["both", "first", "last"], "")
    say()
    say("FAME COLLISION: invented part(s) whose most famous real holder is B1")
    say("  " + D[D["group"].isin(["semi_null", "null_name"])].assign(fame_collision=lambda x: x["fame_collision"].replace("", "none"))
        .groupby("group")["fame_collision"]
        .value_counts().unstack(fill_value=0).to_string().replace("\n", "\n  "))
    D["name_id"] = [f"{g[0].upper()}{i:05d}" for i, g in enumerate(D["group"])]
    D = D.reindex(columns=cols)
    for c in ("bucket_en", "rank_en", "field_rank", "round", "first_best_bucket", "last_best_bucket"):
        D[c] = D[c].astype("Int64")

    say()
    say("SIZES")
    sz = pd.crosstab(D["group"], D["split"], margins=True, margins_name="total")
    table(sz.reindex(["target", "entourage", "semi_null", "null_name", "competition", "total"]).dropna(how="all").astype(int))
    dup = D[D.duplicated("name", keep=False)]
    say(f"  distinct names {D['name'].nunique():,} of {len(D):,} rows"
        + (f"; repeated (one name in two roles): {', '.join(sorted(set(dup['name']))[:8])}" if len(dup) else ""))
    cross = D.groupby("name")["split"].nunique()
    if (cross > 1).any():
        say(f"  WARNING: {int((cross > 1).sum())} names appear in both test and dev")

    out = a.out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(D)}"
    out.mkdir(parents=True, exist_ok=False)
    D.to_csv(out / "names.tsv", sep="\t", index=False)
    S.to_csv(out / "entourage_slots.tsv", sep="\t", index=False)
    say()
    view = build_browser(out)
    say(f"WROTE {out}: names.tsv ({len(D):,} rows), entourage_slots.tsv ({len(S):,} rows), {view.name}, "
        "report.txt, manifest.json")
    (out / "report.txt").write_text("\n".join(LOG) + "\n")
    manifest = {"script": "pipeline/02_sample_names.py", "args": {k: str(v) for k, v in vars(a).items()},
                "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - T0, 1),
                "inputs": {"people_en.parquet": sha256(STAGE_DIR / "people_en.parquet"),
                           "stage_manifest": json.loads((STAGE_DIR / "manifest.json").read_text())["outputs"]},
                "counts": {g: {s: int(n) for s, n in c.items()} for g, c in
                           D.groupby("group")["split"].value_counts().unstack(fill_value=0).iterrows()},
                "outputs": {f: sha256(out / f) for f in ("names.tsv", "entourage_slots.tsv", "sample_browser.html")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
