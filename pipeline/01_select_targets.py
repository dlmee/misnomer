#!/usr/bin/env python3
"""
Step 1 (phase 2): choose the famous targets by field x surname cell, and give each target
surname sharers (invented first names + the target's surname) and matched controls (the same invented
first names + a surname of matched frequency).

Reads generated_data/01_stage/people_en.parquet (step 0), source_data/census/ (SSA first names, 1990
Census surnames) and source_data/wikidata/ labels and sitelinks (collision checks).

Surname measures, per person (over everyone in people_en with a surname, case-folded):
  sur_n          people with an English article who have this surname
  sur_views      their summed median monthly views (views_en)
  sur_share      this person's views_en / sur_views: how strongly the surname points to them
  sur_second     the next most read holder and their share (who else the surname could evoke)
  census_rank    the surname's rank in the 1990 Census list (blank = not on the list: rarer than
                 rank 88,799, or not a US surname)
Fame: views_en, rank_en (overall), field_rank (rank within the field among eligible people), bucket_en.

Eligible targets: a two-part name with a plain first name whose English label is exactly "first
surname" (no middle names, titles or family-first order), one of --fields, female or male, and the
most read holder of their surname (so the surname points at them and no target
shares a surname with another).

Cells: common = census_rank <= --common-rank (else rare); dominant = sur_share >= --dominant-share
(else spread). No fame buckets: each field x cell takes its 2 x --per-cell most read people, paired
by fame (1-2, 3-4, ...), and one of each pair goes to test at random, so test and dev are equally
famous. How deep each pool has to go (rank, percentile) is reported.

Surname sharers (--sharers per target): invented first names of the target's sex + the target's
surname. Invented first names are SSA 1960-2020 names used for one sex only (>= --sex-share of
births), letters only, never any target's first name, cycling through the frequency bins 1-100,
101-1k, 1k-10k, 10k+. The same names are used for every target of a sex (the partner is a constant,
not a variable). A full name that matches, case-folded, a person label (en, mul, es, pt, id, af), an
English article title or a known name is replaced from the same bin for that target (replaced = True).
first_best_bucket flags the most famous real holder of the invented first name.

Matched controls, one per sharer (same partner_slot, same first name): the surname is matched to the
target's surname in frequency, on census rank when the target's surname is on the 1990 list, else on
the number of English-article holders (sur_n, among surnames not on the list). Within the
surnames within --control-max-gap (|log| frequency, default a factor of 1.5; doubled until there are
enough) it takes the nearest quiet ones (most read holder below --control-max-pct, default the least
famous target's percentile), else the least famous ones (ties broken at random) (ctrl_quiet = False: common
surnames all have a famous holder). Never a target's surname, each surname used once, never a real
person's full name. Recorded: ctrl_match, ctrl_census_rank, ctrl_sur_n, ctrl_gap (|log| distance),
ctrl_top_label and ctrl_top_pct (the control surname's most read holder).

Writes a new run folder generated_data_phase_2/01_select_targets/<YYYYMMDD-HHMMSS>_<number of names>/:
  targets.tsv    one row per target (test + dev) with every measure above
  names.tsv      targets, surname sharers and matched controls, one row per name
  pools.tsv      field x cell: test and dev counts, the deepest rank reached
  report.txt     what was printed while running
  manifest.json  arguments, input hashes, counts, output hashes

Usage:
    .venv/bin/python pipeline/01_select_targets.py
    .venv/bin/python pipeline/01_select_targets.py --per-cell 6 --common-rank 10000 \\
        --dominant-share 0.5 --sharers 5 --seed 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import FIELDS
from paths import CENSUS_DIR, SELECT_DIR, STAGE_DIR, WIKIDATA_DIR

BINS = [(1, 100), (101, 1000), (1001, 10000), (10001, 10 ** 9)]
BIN_NAMES = ["1-100", "101-1k", "1k-10k", "10k+"]
LABEL_LANGS = ["en", "mul", "es", "pt", "id", "af"]
FIRST_RE = re.compile(r"[A-Za-z]{2,}")
SUR_RE = re.compile(r"[A-Za-z]{2,}(['-][A-Za-z]+)?")
CELLS = ["common/dominant", "common/spread", "rare/dominant", "rare/spread"]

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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- inputs

def load_people():
    say("INPUTS")
    path = STAGE_DIR / "people_en.parquet"
    if not path.exists():
        sys.exit(f"missing {path} -- run pipeline/00_stage_people.py")
    p = pd.read_parquet(path, columns=["qid", "label", "first", "last", "first_ok", "gender", "birth_year",
                                       "citizenship", "occupations", "field", "description_en",
                                       "rank_en", "views_en", "pct_en", "bucket_en"])
    say(f"  people_en.parquet {len(p):,} people")
    return p.sort_values("rank_en").reset_index(drop=True)


def load_taken(p):
    taken = set((p.loc[p["last"].notna(), "first"] + " " + p.loc[p["last"].notna(), "last"]).str.casefold())
    say(f"  known names of people with English articles: {len(taken):,}")
    for lang in LABEL_LANGS:
        s = pd.read_parquet(WIKIDATA_DIR / f"labels_{lang}.parquet", columns=["label"])["label"].dropna().str.casefold()
        taken.update(s)
        say(f"  labels_{lang:<4} {len(s):>10,} labels (set now {len(taken):,})")
    t = pd.read_parquet(WIKIDATA_DIR / "sitelinks_en.parquet", columns=["title"])["title"]
    taken.update(t.str.replace(r"\s*\(.*\)$", "", regex=True).str.casefold())
    say(f"  sitelinks_en {len(t):>10,} titles, without '(...)' (set now {len(taken):,})")
    return taken


def load_first_names(sex_share):
    ssa = pd.read_csv(CENSUS_DIR / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    tot = ssa.groupby("name")["births"].transform("sum")
    ssa = ssa[(ssa["births"] / tot >= sex_share) & ssa["name"].str.fullmatch(FIRST_RE)].copy()
    ssa["rank"] = ssa.groupby("sex")["births"].rank(ascending=False, method="first").astype(int)
    say(f"  SSA first names used for one sex (>= {sex_share:.0%} of births): "
        f"{(ssa.sex == 'F').sum():,} female, {(ssa.sex == 'M').sum():,} male")
    return ssa


# ---------------------------------------------------------------- surname measures

def surname_measures(p):
    say()
    say("SURNAME MEASURES (everyone in people_en with a surname)")
    s = p[p["last"].notna()].copy()
    s["lk"] = s["last"].str.casefold()
    s = s.sort_values(["lk", "views_en", "rank_en"], ascending=[True, False, True])
    g = s.groupby("lk")["views_en"]
    s["sur_n"] = g.transform("size")
    s["sur_views"] = g.transform("sum")
    s["sur_share"] = s["views_en"] / s["sur_views"]
    s["sur_pos"] = s.groupby("lk").cumcount() + 1          # 1 = most read holder
    top2 = s[s["sur_pos"] <= 2]
    second = top2[top2["sur_pos"] == 2].set_index("lk")
    s["sur_second"] = s["lk"].map(second["label"])
    s["sur_second_share"] = s["lk"].map(second["views_en"]) / s["sur_views"]
    sur = pd.read_csv(CENSUS_DIR / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    s["census_rank"] = s["lk"].map(dict(zip(sur["name"].str.casefold(), sur["rank"]))).astype("Int64")
    say(f"  {s['lk'].nunique():,} distinct surnames over {len(s):,} people; one holder only: "
        f"{(s.groupby('lk').size() == 1).mean():.0%} of surnames")
    say(f"  on the 1990 Census list ({len(sur):,} surnames): {s['census_rank'].notna().mean():.0%} of people")
    return s


# ---------------------------------------------------------------- targets

def targets(s, fields, a, rng):
    say()
    say(f"TARGETS: fields {', '.join(fields)}; common = census rank <= {a.common_rank:,}; "
        f"dominant = share >= {a.dominant_share}; {a.per_cell} per field x cell per split")
    e = s[s["first_ok"] & s["field"].isin(fields)].copy()
    e["sex"] = e["gender"].map(sex_of)
    e = e[e["sex"].notna()]
    say(f"  two-part names with a plain first name, a field and a sex: {len(e):,}")
    plain = e["label"].str.casefold() == (e["first"] + " " + e["last"]).str.casefold()
    say(f"  dropped {(~plain).sum():,} whose label is not exactly 'first surname' "
        f"(e.g. {', '.join(e.loc[~plain, 'label'].head(5))})")
    e = e[plain]
    e["field_rank"] = e.groupby("field")["rank_en"].rank(method="first").astype(int)
    not_top = e["sur_pos"] > 1
    say(f"  dropped {not_top.sum():,} who are not the most read holder of their surname "
        f"(e.g. {', '.join(e.loc[not_top, 'label'].head(5))})")
    e = e[~not_top].copy()
    common = e["census_rank"].le(a.common_rank).fillna(False).astype(bool)
    dom = e["sur_share"] >= a.dominant_share
    e["cell"] = np.where(common, "common", "rare") + "/" + np.where(dom, "dominant", "spread")
    say(f"  eligible: {len(e):,}")

    picked, pools = [], []
    for (field, cell), pool in e.groupby(["field", "cell"]):
        pool = pool.sort_values("rank_en").head(2 * a.per_cell).reset_index(drop=True)
        pool["pool_rank"] = np.arange(1, len(pool) + 1)
        # pairs by fame (1-2, 3-4, ...), one of each pair to test at random: test and dev equally famous
        first_test = rng.random(len(pool) // 2 + 1) < 0.5
        pair = (pool["pool_rank"] - 1) // 2
        is_first = (pool["pool_rank"] - 1) % 2 == 0
        pool["split"] = np.where(is_first == first_test[pair], "test", "dev")
        if len(pool) % 2:
            pool.loc[pool.index[-1], "split"] = "test" if rng.random() < 0.5 else "dev"
        picked.append(pool)
        pools.append({"field": field, "cell": cell, "test": int((pool["split"] == "test").sum()),
                      "dev": int((pool["split"] == "dev").sum()), "deepest_rank": int(pool["rank_en"].max()),
                      "deepest_pct": round(pool["pct_en"].min(), 2), "deepest": pool["label"].iloc[-1]})
    T = pd.concat(picked, ignore_index=True)
    P = pd.DataFrame(pools)
    say("  deepest overall rank reached per field x cell:")
    table(P.pivot(index="field", columns="cell", values="deepest_rank").reindex(columns=CELLS))
    short = P[(P["test"] < a.per_cell) | (P["dev"] < a.per_cell)]
    if len(short):
        say(f"  WARNING: {len(short)} pool(s) short: " + "; ".join(f"{r.field} {r.cell} (test {r.test}, dev {r.dev})" for r in short.itertuples()))
    say("  targets per field x split:")
    table(pd.crosstab(T["field"], T["split"], margins=True, margins_name="total"))
    say("  fame by split (rank_en):")
    table(T.groupby("split")["rank_en"].describe()[["min", "25%", "50%", "75%", "max"]].astype(int))
    lo = T.loc[T["rank_en"].idxmax()]
    say(f"  least famous: {lo.label} ({lo.field}, {lo.cell}), rank {lo.rank_en:,}, percentile {lo.pct_en:.2f}, "
        f"{lo.views_en:,.0f} views/month")
    say("  test targets per field (most read first):")
    for f, d in T[T["split"] == "test"].sort_values("rank_en").groupby("field"):
        say(f"    {f:<12} " + ", ".join(f"{r.label} [{r.cell}]" for r in d.head(5).itertuples()))
    return T, P


# ---------------------------------------------------------------- surname sharers

def sharers(T, ssa, k, taken, best_first, rng):
    say()
    say(f"SURNAME SHARERS: {k} invented first names (target's sex) + each target's surname; "
        "the same names for every target of a sex")
    banned = set(T["first"].str.casefold())
    pools = {}
    for sex in "FM":
        d = ssa[(ssa["sex"] == sex) & ~ssa["name"].str.casefold().isin(banned)]
        for b, (lo, hi) in enumerate(BINS):
            names = d[d["rank"].between(lo, hi)]["name"].tolist()
            rng.shuffle(names)
            pools[(sex, b)] = names
    partners = {sex: [(pools[(sex, i % 4)].pop(), i % 4) for i in range(k)] for sex in "FM"}
    for sex in "FM":
        say(f"  {sex}: " + ", ".join(f"{x} [{BIN_NAMES[b]}]" for x, b in partners[sex]))
    shared = {sex: {x for x, _ in partners[sex]} for sex in "FM"}

    rows, replaced = [], []
    for t in T.itertuples():
        mine = set(shared[t.sex])
        for i, (part, b) in enumerate(partners[t.sex]):
            cand, rep = part, False
            spares = iter(pools[(t.sex, b)] + [x for bb in range(4) if bb != b for x in pools[(t.sex, bb)]])
            while f"{cand} {t.last}".casefold() in taken:
                cand, rep = next(c for c in spares if c not in mine), True
            mine.add(cand)
            if rep:
                replaced.append(f"{part} {t.last} -> {cand}")
            rows.append({"group": "sharer", "split": t.split, "name": f"{cand} {t.last}", "first": cand, "last": t.last,
                         "sex": t.sex, "field": t.field, "cell": t.cell, "anchor_qid": t.qid,
                         "anchor_label": t.label, "partner_slot": i + 1, "first_bin": BIN_NAMES[b],
                         "first_best_bucket": best_first.get(cand.casefold()), "replaced": rep})
    S = pd.DataFrame(rows)
    say(f"  {len(S):,} sharer names; {len(replaced)} replaced because the full name is a real person's"
        + (f" (e.g. {'; '.join(replaced[:6])})" if replaced else ""))
    fb = S.drop_duplicates("first")
    say("  invented first names whose most famous real holder is B1: "
        + (", ".join(fb.loc[fb["first_best_bucket"].eq(1), "first"]) or "none"))
    return S


# ---------------------------------------------------------------- matched controls

def surname_table(s):
    """One row per surname: census rank, English-article holders, the most read holder and their percentile."""
    top = s[s["sur_pos"] == 1].set_index("lk")
    sp = s.groupby(["lk", "last"]).size().sort_values()
    spelling = sp.groupby(level=0).tail(1).reset_index().set_index("lk")["last"]
    sur = pd.read_csv(CENSUS_DIR / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    sur = sur[sur["name"].str.fullmatch(SUR_RE)].copy()
    sur["lk"] = sur["name"].str.casefold()
    title = sur["name"].str.title().str.replace(r"^Mc(\w)", lambda m: "Mc" + m.group(1).upper(), regex=True)
    sur["display"] = sur["lk"].map(spelling).fillna(title)
    off = top[~top.index.isin(sur["lk"]) & top["last"].str.fullmatch(SUR_RE)].reset_index()
    off = off.assign(display=off["lk"].map(spelling), rank=np.nan)[["lk", "display", "rank"]]
    u = pd.concat([sur[["lk", "display", "rank"]].assign(on_census=True), off.assign(on_census=False)], ignore_index=True)
    u["sur_n"] = u["lk"].map(top["sur_n"]).fillna(0).astype(int)
    u["top_label"] = u["lk"].map(top["label"])
    u["top_pct"] = u["lk"].map(top["pct_en"])
    return u


def controls(T, S, s, taken, a, rng):
    say()
    say("MATCHED CONTROLS: each sharer's invented first name + a surname matched to the target's surname in "
        "frequency (census rank if the target's surname is on the 1990 list, else the number of English-article "
        "holders), not any target's surname, each used once")
    u = surname_table(s)
    max_pct = a.control_max_pct if a.control_max_pct is not None else float(T["pct_en"].min())
    say(f"  quiet = the surname's most read holder is below percentile {max_pct:.2f} "
        f"({'set' if a.control_max_pct is not None else 'the least famous target'}); among surnames within a factor "
        f"{np.exp(a.control_max_gap):.2f} of the target's frequency (widened x2 until enough), the nearest quiet ones "
        "first, then the least famous (ctrl_quiet = False); ties broken at random")
    used = set(T["last"].str.casefold())
    u = u.iloc[rng.permutation(len(u))]   # random order breaks frequency ties (many surnames share sur_n)
    pools = {True: u[u["on_census"]].reset_index(drop=True), False: u[~u["on_census"]].reset_index(drop=True)}
    for k, d in pools.items():
        d["x"] = np.log(d["rank"]) if k else np.log1p(d["sur_n"])
        d["quiet"] = d["top_pct"].fillna(0) < max_pct
    say(f"  candidate surnames: {len(pools[True]):,} on the census list ({pools[True]['quiet'].mean():.0%} quiet), "
        f"{len(pools[False]):,} off it ({pools[False]['quiet'].mean():.0%} quiet)")
    firsts = S.set_index(["anchor_qid", "partner_slot"])["first"]

    rows = []
    for t in T.itertuples():
        census = pd.notna(t.census_rank)
        d = pools[census]
        x = np.log(t.census_rank) if census else np.log1p(t.sur_n)
        gap = np.abs(d["x"].to_numpy() - x)
        width = a.control_max_gap
        while True:
            near = d[(gap <= width) & ~d["lk"].isin(used)].assign(g=gap[gap <= width][~d.loc[gap <= width, "lk"].isin(used).to_numpy()])
            if len(near) >= 3 * a.sharers or width > 10:
                break
            width *= 2
        near = near.sort_values("g", kind="stable")
        order = pd.concat([near[near["quiet"]], near[~near["quiet"]].sort_values("top_pct", kind="stable")])
        slot = 1
        for c in order.itertuples():
            if slot > a.sharers:
                break
            first = firsts[(t.qid, slot)]
            if f"{first} {c.display}".casefold() in taken:
                continue
            used.add(c.lk)
            rows.append({"group": "control", "split": t.split, "name": f"{first} {c.display}", "first": first,
                         "last": c.display, "sex": t.sex, "field": t.field, "cell": t.cell, "anchor_qid": t.qid,
                         "anchor_label": t.label, "partner_slot": slot,
                         "ctrl_match": "census_rank" if census else "sur_n",
                         "ctrl_census_rank": c.rank, "ctrl_sur_n": c.sur_n, "ctrl_gap": round(abs(c.x - x), 3),
                         "ctrl_top_label": c.top_label, "ctrl_top_pct": c.top_pct, "ctrl_quiet": c.quiet})
            slot += 1
        if slot <= a.sharers:
            sys.exit(f"no control surnames left for {t.label}")
    C = pd.DataFrame(rows)
    say(f"  {len(C):,} controls; matched on census rank {C['ctrl_match'].eq('census_rank').mean():.0%}, "
        f"on holders {C['ctrl_match'].eq('sur_n').mean():.0%}; quiet {C['ctrl_quiet'].mean():.0%}; "
        f"median |log gap| {C['ctrl_gap'].median():.3f}, 95th pct {C['ctrl_gap'].quantile(.95):.3f}")
    nq = C[~C["ctrl_quiet"]]
    if len(nq):
        say(f"  not quiet ({len(nq)}), by cell: " + ", ".join(f"{k} {v}" for k, v in nq["cell"].value_counts().items()))
        say("    e.g. " + "; ".join(f"{r.anchor_label} -> {r.last} ({r.ctrl_top_label}, {r.ctrl_top_pct:.1f})"
                                     for r in nq.head(6).itertuples()))
    say("  examples:")
    for t in T.sample(6, random_state=a.seed).itertuples():
        cs = C[C["anchor_qid"] == t.qid]
        say(f"    {t.label} [{t.cell}, census {t.census_rank if pd.notna(t.census_rank) else '-'}, holders {t.sur_n}]: "
            + ", ".join(f"{r.last} ({int(r.ctrl_census_rank) if pd.notna(r.ctrl_census_rank) else r.ctrl_sur_n})" for r in cs.itertuples()))
    return C


# ---------------------------------------------------------------- main

def main():
    all_fields = [f for f, _ in FIELDS if f not in ("religion", "other")]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", default=",".join(all_fields))
    ap.add_argument("--per-cell", type=int, default=6, help="targets per field x cell per split")
    ap.add_argument("--common-rank", type=int, default=10000, help="census rank at or below which a surname is common")
    ap.add_argument("--dominant-share", type=float, default=0.5, help="share of the surname's views for 'dominant'")
    ap.add_argument("--sharers", type=int, default=5, help="invented first names per target (each gets a matched control)")
    ap.add_argument("--control-max-pct", type=float, default=None,
                    help="a control surname is quiet if its most read holder is below this percentile (default: the least famous target's)")
    ap.add_argument("--control-max-gap", type=float, default=0.405,
                    help="largest |log| frequency gap for a control surname (0.405 = a factor of 1.5); doubled until enough")
    ap.add_argument("--sex-share", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=SELECT_DIR, help="parent of the run folder")
    a = ap.parse_args()
    fields = [f.strip() for f in a.fields.split(",") if f.strip()]
    rng = np.random.default_rng(a.seed)
    say(f"ARGS {vars(a)}")

    p = load_people()
    taken = load_taken(p)
    ssa = load_first_names(a.sex_share)
    s = surname_measures(p)
    T, P = targets(s, fields, a, rng)
    best_first = p[p["last"].notna()].assign(fk=lambda x: x["first"].str.casefold()).groupby("fk")["bucket_en"].min().to_dict()
    S = sharers(T, ssa, a.sharers, taken, best_first, rng)
    C = controls(T, S, s, taken, a, rng)

    tcols = ["split", "field", "cell", "pool_rank", "qid", "label", "first", "last", "sex",
             "birth_year", "citizenship", "occupations", "description_en", "views_en", "rank_en", "field_rank", "pct_en",
             "bucket_en", "census_rank", "sur_n", "sur_views", "sur_share", "sur_second", "sur_second_share"]
    T = T.sort_values(["split", "field", "cell", "pool_rank"], ascending=[False, True, True, True])[tcols]
    T.insert(0, "target_id", [f"T{i:04d}" for i in range(len(T))])
    tgt = T.assign(group="target", name=T["first"] + " " + T["last"], anchor_qid=T["qid"], anchor_label=T["label"])
    ncols = ["name_id", "group", "split", "name", "first", "last", "sex", "field", "cell", "anchor_qid",
             "anchor_label", "partner_slot", "first_bin", "first_best_bucket", "replaced", "ctrl_match",
             "ctrl_census_rank", "ctrl_sur_n", "ctrl_gap", "ctrl_top_label", "ctrl_top_pct", "ctrl_quiet"]
    C = C.merge(S[["anchor_qid", "partner_slot", "first_bin", "first_best_bucket"]], on=["anchor_qid", "partner_slot"])
    D = pd.concat([tgt, S, C], ignore_index=True)
    D["name_id"] = [f"{g[0].upper()}{i:05d}" for i, g in enumerate(D["group"])]
    D = D.reindex(columns=ncols)
    for c in ("partner_slot", "first_best_bucket", "ctrl_census_rank"):
        D[c] = D[c].astype("Int64")

    say()
    say("SIZES")
    table(pd.crosstab(D["group"], D["split"], margins=True, margins_name="total").reindex(["target", "sharer", "control", "total"]))
    dup = D[D.duplicated("name", keep=False)]
    if len(dup):
        say(f"  WARNING: repeated names: {', '.join(sorted(set(dup['name']))[:8])}")

    out = a.out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(D)}"
    out.mkdir(parents=True, exist_ok=False)
    T.to_csv(out / "targets.tsv", sep="\t", index=False)
    D.to_csv(out / "names.tsv", sep="\t", index=False)
    P.to_csv(out / "pools.tsv", sep="\t", index=False)
    say()
    say(f"WROTE {out}: targets.tsv ({len(T):,}), names.tsv ({len(D):,}), pools.tsv ({len(P):,}), report.txt, manifest.json")
    (out / "report.txt").write_text("\n".join(LOG) + "\n")
    manifest = {"script": "pipeline/01_select_targets.py", "args": {k: str(v) for k, v in vars(a).items()},
                "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - T0, 1),
                "inputs": {"people_en.parquet": sha256(STAGE_DIR / "people_en.parquet"),
                           "census_1990_surnames.tsv": sha256(CENSUS_DIR / "census_1990_surnames.tsv"),
                           "ssa_first_names_1960_2020.tsv": sha256(CENSUS_DIR / "ssa_first_names_1960_2020.tsv")},
                "counts": {g: {sp: int(n) for sp, n in c.items()} for g, c in
                           D.groupby("group")["split"].value_counts().unstack(fill_value=0).iterrows()},
                "outputs": {f: sha256(out / f) for f in ("targets.tsv", "names.tsv", "pools.tsv")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
