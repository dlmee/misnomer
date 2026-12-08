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
surname" (no middle names, titles or family-first order) and is also the title of their English
article (accents ignored; catches vandalised labels, stage names, articles about an event), one of --fields, female or male, and the
most read holder of their surname (so the surname points at them and no target
shares a surname with another).

Cells: common = census_rank <= --common-rank (else rare); dominant = sur_share >= --dominant-share
(else spread). No fame buckets: each field x cell takes its 2 x --per-cell most read people, paired
by fame (1-2, 3-4, ...), and one of each pair goes to test at random, so test and dev are equally
famous. How deep each pool has to go (rank, percentile) is reported.

Surname sharers (7 per target, one per kind, slot order): invented first names of the target's sex +
the target's surname. Invented first names are SSA 1960-2020 names used for one sex only (>= --sex-share
of births), letters only, never any target's first name; ranks are births within sex on the full list.
Drawn afresh for every target:
  near_rank   within +/- --near-rank ranks of the target's first name (not on the list: from 1k-5k)
  top100, 101-500, 501-1k, 1k-5k   at random from those rank rings (the SSA tail past rank 5,000 is left out)
  similar     highest Jaro-Winkler to the target's first name, rank <= --similar-max-rank, different
              Soundex code, neither name inside the other (not a spelling variant)
  different   Jaro-Winkler < --different-max-jw, rank within x1.5 of the similar name's (widened)
Recorded: first_kind, first_rank, target_first_rank, first_jw, near_fallback. A full name that matches, case-folded, a person label (en, mul, es, pt, id, af), an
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
        --dominant-share 0.5 --seed 7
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

# the kinds of invented first name, one sharer (and one control) each, in slot order
KINDS = ["near_rank", "top100", "101-500", "501-1k", "1k-5k", "similar", "different"]
RING = {"top100": (1, 100), "101-500": (101, 500), "501-1k": (501, 1000), "1k-5k": (1001, 5000)}
# capped at rank 5,000 (>= ~700 births 1960-2020): below that the SSA list is a long tail of names given a
# handful of times (Ikponmwosa: 5 births, all in 2001), which a model may read as foreign or a typo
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
    p = pd.read_parquet(path, columns=["qid", "label", "title_en", "first", "last", "first_ok", "gender", "birth_year",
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
    """SSA names ranked by births within sex on the full list; the pool keeps one-sex names (rank unchanged)."""
    full = pd.read_csv(CENSUS_DIR / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    full["rank"] = full.groupby("sex")["births"].rank(ascending=False, method="first").astype(int)
    tot = full.groupby("name")["births"].transform("sum")
    ssa = full[(full["births"] / tot >= sex_share) & full["name"].str.fullmatch(FIRST_RE)].copy()
    say(f"  SSA first names used for one sex (>= {sex_share:.0%} of births): "
        f"{(ssa.sex == 'F').sum():,} female, {(ssa.sex == 'M').sum():,} male")
    return ssa, full.set_index(["sex", "name"])["rank"]


def jaro_winkler(a, b):
    a, b = a.lower(), b.lower()
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    w = max(la, lb) // 2 - 1
    ma, mb = [False] * la, [False] * lb
    m = 0
    for i, c in enumerate(a):
        for j in range(max(0, i - w), min(lb, i + w + 1)):
            if not mb[j] and b[j] == c:
                ma[i] = mb[j] = True
                m += 1
                break
    if not m:
        return 0.0
    bs = [b[j] for j in range(lb) if mb[j]]
    t = sum(x != y for x, y in zip((a[i] for i in range(la) if ma[i]), bs)) / 2
    jw = (m / la + m / lb + (m - t) / m) / 3
    pre = 0
    for x, y in zip(a[:4], b[:4]):
        if x != y:
            break
        pre += 1
    return jw + pre * 0.1 * (1 - jw)


def soundex(name):
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
             "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}
    n = name.lower()
    out, last = n[0].upper(), codes.get(n[0], "")
    for ch in n[1:]:
        c = codes.get(ch, "")
        if c and c != last:
            out += c
        if ch not in "hw":
            last = c
    return (out + "000")[:4]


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
    fold = lambda x: x.str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii").str.casefold()
    same = fold(e["label"]) == fold(e["title_en"].fillna("").str.replace(r"\s*\([^)]*\)$", "", regex=True))
    say(f"  dropped {(~same).sum():,} whose label is not their English article's title (accents ignored; a vandalised "
        f"label, a stage name, an article about an event) (e.g. "
        + ", ".join(f"{l} -> {t}" for l, t in zip(e.loc[~same, "label"].head(5), e.loc[~same, "title_en"].head(5))) + ")")
    e = e[same]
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

def sharers(T, ssa, full_rank, taken, best_first, a, rng):
    say()
    say("SURNAME SHARERS: 7 invented first names (target's sex) + each target's surname, drawn for every target:")
    say(f"  near_rank   within +/-{a.near_rank} ranks of the target's first name (not on the SSA list: drawn from 1k-5k)")
    say("  top100, 101-500, 501-1k, 1k-5k   at random from those rank rings; each target draws from its own "
        "random stream (seed, target), so a change to one kind does not reshuffle the others")
    say(f"  similar     the most similar by Jaro-Winkler among names ranked <= {a.similar_max_rank:,} with a different "
        "Soundex code and neither name inside the other (so not a spelling variant: Seth -> Keith, not Sethe or Jaaron)")
    say(f"  different   Jaro-Winkler < {a.different_max_jw} to the target's first name, rank within x1.5 of the "
        "similar name's (widened until found), so similar and different differ in look and sound, not frequency")
    banned = set(T["first"].str.casefold())
    pool = {sex: d.reset_index(drop=True) for sex, d in ssa[~ssa["name"].str.casefold().isin(banned)].groupby("sex")}

    rows, replaced, jw_cache = [], [], {}
    for t in T.itertuples():
        rng = np.random.default_rng([a.seed, int(t.qid[1:]), 1])   # per target: draws stay put when another target or kind changes
        P = pool[t.sex]
        trank = full_rank.get((t.sex, t.first))
        mine = set()

        def ok(c):
            return c not in mine and f"{c} {t.last}".casefold() not in taken

        def draw(cands, kind):
            order = [cands[j] for j in rng.permutation(len(cands))]
            first = next((c for c in order if c not in mine), None)
            cand = next((c for c in order if ok(c)), None)
            if first is not None and cand != first:
                replaced.append(f"{first} {t.last} -> {cand} ({kind})")
            return cand, cand != first

        if (t.sex, t.first) not in jw_cache:   # only names that can be similar or different (rank <= 2 x the cap)
            near = (P["rank"] <= 2 * a.similar_max_rank).to_numpy()
            v = np.full(len(P), np.nan)
            v[near] = [jaro_winkler(t.first, x) for x in P["name"][near]]
            jw_cache[(t.sex, t.first)] = v
        jw = jw_cache[(t.sex, t.first)]
        sx = soundex(t.first) if t.first.isascii() and t.first.isalpha() else ""
        picks = {}
        # similar: highest JW, different Soundex code, rank <= similar_max_rank
        tf = t.first.casefold()
        sim_ok = ((P["rank"] <= a.similar_max_rank).to_numpy() & np.array([soundex(x) != sx for x in P["name"]])
                  & np.array([tf not in x.casefold() and x.casefold() not in tf for x in P["name"]]))
        for i in np.argsort(-np.nan_to_num(jw, nan=-1) + rng.random(len(jw)) * 1e-9):
            if sim_ok[i] and ok(P["name"][i]):
                picks["similar"] = (P["name"][i], False)
                mine.add(P["name"][i])
                break
        # different: low JW, rank within x1.5 of the similar name's (widened)
        r0, f = int(P.loc[P["name"] == picks["similar"][0], "rank"].iloc[0]), 1.5
        while "different" not in picks:
            c = P[(jw < a.different_max_jw) & P["rank"].between(r0 / f, r0 * f)]["name"].tolist()
            got, rep = draw(c, "different") if c else (None, False)
            if got:
                picks["different"] = (got, rep)
                mine.add(got)
            f *= 1.5
        # near_rank
        if trank is not None:
            c = P[P["rank"].between(trank - a.near_rank, trank + a.near_rank)]["name"].tolist()
        else:
            c = P[P["rank"].between(*RING["1k-5k"])]["name"].tolist()
        picks["near_rank"] = draw(c, "near_rank")
        mine.add(picks["near_rank"][0])
        for k, (lo, hi) in RING.items():
            picks[k] = draw(P[P["rank"].between(lo, hi)]["name"].tolist(), k)
            mine.add(picks[k][0])
        rk = P.set_index("name")["rank"]
        for i, k in enumerate(KINDS):
            cand, rep = picks[k]
            rows.append({"group": "sharer", "split": t.split, "name": f"{cand} {t.last}", "first": cand, "last": t.last,
                         "sex": t.sex, "field": t.field, "cell": t.cell, "anchor_qid": t.qid,
                         "anchor_label": t.label, "partner_slot": i + 1, "first_kind": k,
                         "first_rank": int(rk[cand]), "target_first_rank": trank,
                         "first_jw": round(jaro_winkler(t.first, cand), 3),
                         "near_fallback": k == "near_rank" and trank is None,
                         "first_best_bucket": best_first.get(cand.casefold()), "replaced": rep})
    S = pd.DataFrame(rows)
    say(f"  {len(S):,} sharer names; {len(replaced)} replaced because the full name is a real person's"
        + (f" (e.g. {'; '.join(replaced[:6])})" if replaced else ""))
    say("  examples: " + "; ".join(f"{lab}: " + ", ".join(f"{k}={x}" for k, x in zip(g["first_kind"], g["first"]))
                                   for lab, g in list(S.groupby("anchor_label"))[:4]))
    say(f"  target first names not on the SSA list (near_rank drawn from 1k-5k): {S.drop_duplicates('anchor_qid')['near_fallback'].sum()}")
    say("  Jaro-Winkler to the target's first name, median by kind: "
        + ", ".join(f"{k} {S[S.first_kind == k]['first_jw'].median():.2f}" for k in KINDS))
    fb = S.drop_duplicates("first")
    say(f"  {len(fb):,} distinct invented first names; most used: "
        + ", ".join(f"{x} {n}" for x, n in S["first"].value_counts().head(5).items()))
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
    off = off.assign(display=off["lk"].map(spelling), rank=np.nan, pct=np.nan)[["lk", "display", "rank", "pct"]]
    u = pd.concat([sur[["lk", "display", "rank", "pct"]].assign(on_census=True), off.assign(on_census=False)], ignore_index=True)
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
        f"{np.exp(a.control_max_gap):.2f} of the target's frequency (census: share of the population) (widened x2 until enough), the nearest quiet ones "
        "first, then the least famous (ctrl_quiet = False); ties broken at random")
    used = set(T["last"].str.casefold())
    rng = np.random.default_rng([a.seed, 2])   # own stream: control surnames do not move when sharer draws change
    u = u.iloc[rng.permutation(len(u))]   # random order breaks frequency ties (many surnames share sur_n)
    pools = {True: u[u["on_census"]].reset_index(drop=True), False: u[~u["on_census"]].reset_index(drop=True)}
    for k, d in pools.items():
        # census: frequency (pct), not rank -- tied surnames get consecutive ranks in alphabetical order, so the
        # nearest ranks are the target's alphabetical neighbours (Warhol -> Warhola, Warholic)
        d["x"] = np.log(d["pct"].astype(float).clip(lower=0.0005)) if k else np.log1p(d["sur_n"])   # 3 decimals: 0.000 -> 0.0005
        d["quiet"] = d["top_pct"].fillna(0) < max_pct
    say(f"  candidate surnames: {len(pools[True]):,} on the census list ({pools[True]['quiet'].mean():.0%} quiet), "
        f"{len(pools[False]):,} off it ({pools[False]['quiet'].mean():.0%} quiet)")
    firsts = S.set_index(["anchor_qid", "partner_slot"])["first"]
    census_pct = pools[True].set_index("rank")["pct"].astype(float)
    lookalike = 0

    rows = []
    for t in T.itertuples():
        census = pd.notna(t.census_rank)
        d = pools[census]
        x = np.log(max(census_pct[t.census_rank], 0.0005)) if census else np.log1p(t.sur_n)
        tl = t.last.casefold()
        gap = np.abs(d["x"].to_numpy() - x)
        width, slot, tried = a.control_max_gap, 1, set()
        while slot <= a.sharers and width <= 40:
            ok = (gap <= width) & ~d["lk"].isin(used).to_numpy() & ~d["lk"].isin(tried).to_numpy()
            near = d[ok].assign(g=gap[ok])
            if len(near) < 3 * a.sharers and width * 2 <= 40 and ok.sum() < len(d):
                width *= 2
                continue
            near = near.sort_values("g", kind="stable")
            order = pd.concat([near[near["quiet"]], near[~near["quiet"]].sort_values("top_pct", kind="stable")])
            for c in order.itertuples():
                if slot > a.sharers:
                    break
                tried.add(c.lk)
                first = firsts[(t.qid, slot)]
                if f"{first} {c.display}".casefold() in taken:
                    continue
                if tl in c.lk or c.lk in tl or jaro_winkler(tl, c.lk) >= 0.85:   # looks like the target's surname
                    lookalike += 1
                    continue
                used.add(c.lk)
                rows.append({"group": "control", "split": t.split, "name": f"{first} {c.display}", "first": first,
                             "last": c.display, "sex": t.sex, "field": t.field, "cell": t.cell, "anchor_qid": t.qid,
                             "anchor_label": t.label, "partner_slot": slot,
                             "ctrl_match": "census_pct" if census else "sur_n",
                             "ctrl_census_rank": c.rank, "ctrl_sur_n": c.sur_n, "ctrl_gap": round(abs(c.x - x), 3),
                             "ctrl_top_label": c.top_label, "ctrl_top_pct": c.top_pct, "ctrl_quiet": c.quiet})
                slot += 1
            width *= 2
        if slot <= a.sharers:
            sys.exit(f"no control surnames left for {t.label}")
    C = pd.DataFrame(rows)
    say(f"  skipped {lookalike} candidate surnames that look like the target's (one inside the other, or Jaro-Winkler >= 0.85)")
    say(f"  {len(C):,} controls; matched on census frequency {C['ctrl_match'].eq('census_pct').mean():.0%}, "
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
    ap.add_argument("--near-rank", type=int, default=100, help="near_rank sharer: within this many ranks of the target's first name")
    ap.add_argument("--similar-max-rank", type=int, default=1000, help="similar sharer: drawn from names ranked at most this")
    ap.add_argument("--different-max-jw", type=float, default=0.5, help="different sharer: Jaro-Winkler below this")
    ap.add_argument("--control-max-pct", type=float, default=None,
                    help="a control surname is quiet if its most read holder is below this percentile (default: the least famous target's)")
    ap.add_argument("--control-max-gap", type=float, default=0.405,
                    help="largest |log| frequency gap for a control surname (0.405 = a factor of 1.5); doubled until enough")
    ap.add_argument("--sex-share", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=SELECT_DIR, help="parent of the run folder")
    a = ap.parse_args()
    a.sharers = len(KINDS)
    fields = [f.strip() for f in a.fields.split(",") if f.strip()]
    rng = np.random.default_rng(a.seed)
    say(f"ARGS {vars(a)}")

    p = load_people()
    taken = load_taken(p)
    ssa, full_rank = load_first_names(a.sex_share)
    s = surname_measures(p)
    T, P = targets(s, fields, a, rng)
    best_first = p[p["last"].notna()].assign(fk=lambda x: x["first"].str.casefold()).groupby("fk")["bucket_en"].min().to_dict()
    S = sharers(T, ssa, full_rank, taken, best_first, a, rng)
    C = controls(T, S, s, taken, a, rng)

    tcols = ["split", "field", "cell", "pool_rank", "qid", "label", "title_en", "first", "last", "sex",
             "birth_year", "citizenship", "occupations", "description_en", "views_en", "rank_en", "field_rank", "pct_en",
             "bucket_en", "census_rank", "sur_n", "sur_views", "sur_share", "sur_second", "sur_second_share"]
    T = T.sort_values(["split", "field", "cell", "pool_rank"], ascending=[False, True, True, True])[tcols]
    T.insert(0, "target_id", [f"T{i:04d}" for i in range(len(T))])
    tgt = T.assign(group="target", name=T["first"] + " " + T["last"], anchor_qid=T["qid"], anchor_label=T["label"])
    ncols = ["name_id", "group", "split", "name", "first", "last", "sex", "field", "cell", "anchor_qid",
             "anchor_label", "partner_slot", "first_kind", "first_rank", "target_first_rank", "first_jw", "near_fallback",
             "first_best_bucket", "replaced", "ctrl_match",
             "ctrl_census_rank", "ctrl_sur_n", "ctrl_gap", "ctrl_top_label", "ctrl_top_pct", "ctrl_quiet"]
    C = C.merge(S[["anchor_qid", "partner_slot", "first_kind", "first_rank", "target_first_rank", "first_jw",
                   "near_fallback", "first_best_bucket"]], on=["anchor_qid", "partner_slot"])
    D = pd.concat([tgt, S, C], ignore_index=True)
    D["name_id"] = [f"{g[0].upper()}{i:05d}" for i, g in enumerate(D["group"])]
    D = D.reindex(columns=ncols)
    for c in ("partner_slot", "first_best_bucket", "ctrl_census_rank", "first_rank", "target_first_rank"):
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
