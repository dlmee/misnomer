#!/usr/bin/env python3
"""
Step 0: stage English fame buckets (the people table every later step reads). Everything later reads only this step's output.

Inputs, all on disk (pipeline/download/ fetches them):
  source_data/wikidata/        people, labels, gender, birth, occupations, citizenship, name items
  source_data/pageviews/       YYYYMM.parquet monthly views per article; _byid_YYYYMM.parquet views
                               under an older title of the same article (renames), which are added
  source_data/census/          SSA first names and 1990 Census surnames, checked here, used by step 2

Fame, English Wikipedia only:
  views_en    median monthly views over the window (a month with no row counts as 0)
  pct_en      percentile of views_en among people whose English article was read in the window
  views_mean_en  mean monthly views (the raw average, kept alongside the median)
  rank_en     absolute rank by views_en, 1 = most read (ties share the best rank)
  bucket_en   B1 >= 99.9, B2 >= 99, B3 >= 95, B4 >= 80, B5 >= 50, B6 below (common.BUCKETS)
  No spiky, rising or bot filters (decision log 2026-11-27): the median already ignores one-month
  spikes, and the bot rule removed real people read mostly in English.

Name parts: the known name from the English label (falls back to Wikidata's "mul" label), titles
and suffixes removed, family-first order fixed from the family name item ("Xi Jinping"). A label
ending in a capital Roman numeral is a regnal name with no surname ("John Paul II") unless the
numeral follows the family name ("Lloyd J. Austin III"); epithets in common.NOT_SURNAMES ("Christ")
are not surnames.

Field: from the English description when it has one and it matches a field cue
(common.field_of_description: the earliest cue wins), else from the occupations (common.field_of); field_source says which.

Descriptions: English Wikidata short descriptions for everyone in --describe-buckets (default B1)
and the --describe-top most read two-part names per occupation field (default 1000), cached in source_data/wikidata/descriptions_en.tsv. Only missing ones are fetched from QLever
(the only network use; --offline skips it).

Writes generated_data/01_stage/:
  people_en.parquet   one row per person with a read English article
  b1_en.tsv           the B1 rows, for reading
  report.txt          what was printed while running
  manifest.json       inputs, arguments, counts, output hashes

Usage:
    .venv/bin/python pipeline/00_stage_people.py
    .venv/bin/python pipeline/00_stage_people.py --offline
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from common import (BUCKET_NAMES, FIELDS, FIRST_OK, NOT_SURNAMES, REGNAL, USER_AGENT, bucket_of, field_of,
                    field_of_description, known_name, title_key)
from paths import CENSUS_DIR, PAGEVIEWS_DIR, STAGE_DIR, WIKIDATA_DIR

QLEVER = "https://qlever.dev/api/wikidata"
DESC_CACHE = WIKIDATA_DIR / "descriptions_en.tsv"
SPOT = ["Donald J. Trump", "JD Vance", "Kamala Harris", "Virat Kohli", "Alia Bhatt", "Taylor Swift",
        "Cristiano Ronaldo", "Albert Einstein", "Ansel Adams", "Cleopatra", "Jesus Christ", "John Paul II",
        "Mother Teresa", "Jet Li", "Martin Luther King Jr.", "Elon Musk"]

T0 = time.time()
LOG: list[str] = []


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


def table(df):
    for line in df.to_string().splitlines():
        say("    " + line)


def read(name):
    path = WIKIDATA_DIR / f"{name}.parquet"
    if not path.exists():
        sys.exit(f"missing {path} -- run pipeline/download/wikidata_people.py")
    df = pd.read_parquet(path)
    say(f"  read {name:<16} {len(df):>10,} rows")
    return df


# ---------------------------------------------------------------- fame

def fame():
    say("FAME (English Wikipedia)")
    sl = read("sitelinks_en").drop_duplicates("qid")
    sl["key"] = sl["title"].map(title_key)
    dup = sl["key"].duplicated(keep=False)
    if dup.any():
        say(f"  {dup.sum():,} sitelinks share a title with another item; their views are counted for each")
    months = sorted(PAGEVIEWS_DIR.glob("[0-9]" * 6 + ".parquet"))
    if not months:
        sys.exit(f"no monthly files in {PAGEVIEWS_DIR} -- run pipeline/download/pageviews.py")
    say(f"  window {months[0].stem} .. {months[-1].stem} ({len(months)} months)")
    gaps = pd.period_range(pd.Period(months[0].stem, "M"), pd.Period(months[-1].stem, "M"), freq="M")
    if len(gaps) != len(months):
        say(f"  WARNING: {len(gaps) - len(months)} month(s) missing inside the window")

    keys = pd.Index(sl["key"])
    mat = np.zeros((len(sl), len(months)), dtype=np.int64)
    renamed = np.zeros(len(sl), dtype=np.int64)
    for j, path in enumerate(months):
        pv = pd.read_parquet(path)
        pv = pv[pv["wiki"] == "en"]
        s = pv.groupby("title")["views"].sum()
        mat[:, j] = s.reindex(keys, fill_value=0).to_numpy()
        byid = path.with_name(f"_byid_{path.name}")
        nb = 0
        if byid.exists():
            b = pd.read_parquet(byid)
            b = b[b["wiki"] == "en"].groupby("title")["views"].sum().reindex(keys, fill_value=0).to_numpy()
            mat[:, j] += b
            renamed += b
            nb = int(b.sum())
        else:
            say(f"  WARNING: no {byid.name}; renamed articles lose that month's views under old titles")
        say(f"  {path.stem}: {int(mat[:, j].sum()):>14,} views on person articles "
            f"({nb:,} of them under an older title), {int((mat[:, j] > 0).sum()):,} articles read")

    total = mat.sum(axis=1)
    unread = total == 0
    say(f"  {unread.sum():,} of {len(sl):,} English person articles had no views in the window "
        "(created after it, or never read); left out")
    sl, mat, renamed = sl[~unread].reset_index(drop=True), mat[~unread], renamed[~unread]
    sl["views_en"] = np.median(mat, axis=1)
    sl["views_mean_en"] = mat.mean(axis=1)
    sl["views_renamed_share"] = renamed / mat.sum(axis=1)
    sl["months_read"] = (mat > 0).sum(axis=1)
    sl["pct_en"] = sl["views_en"].rank(pct=True, method="average") * 100
    sl["rank_en"] = sl["views_en"].rank(ascending=False, method="min").astype(int)
    sl["bucket_en"] = bucket_of(sl["pct_en"], np.ones(len(sl), dtype=bool))
    big_rename = (sl["views_renamed_share"] > 0.5).sum()
    say(f"  {big_rename:,} people got more than half their views under an older title (renamed article)")
    return sl.rename(columns={"title": "title_en"}).drop(columns="key"), [p.stem for p in months]


# ---------------------------------------------------------------- who they are

def attributes(p):
    say()
    say("ATTRIBUTES (Wikidata)")
    idx = pd.Index(p["qid"])
    lab_en = read("labels_en").drop_duplicates("qid").set_index("qid")["label"]
    lab_mul = read("labels_mul").drop_duplicates("qid").set_index("qid")["label"]
    p["label"] = lab_en.reindex(idx).fillna(lab_mul.reindex(idx)).to_numpy()
    say(f"  label: English {lab_en.reindex(idx).notna().mean():.1%}, from 'mul' "
        f"{(lab_en.reindex(idx).isna() & lab_mul.reindex(idx).notna()).mean():.1%}, none {p['label'].isna().mean():.1%}")

    ent = read("entity_labels").drop_duplicates("entity").set_index("entity")["label"]

    def joined(name, col):
        df = read(name)
        df = df[df["qid"].isin(idx)]
        df = pd.DataFrame({"qid": df["qid"], "l": df[col].map(ent).fillna(df[col])})
        df = df.drop_duplicates().sort_values(["qid", "l"])
        return df.groupby("qid", sort=False)["l"].agg("; ".join).reindex(idx).to_numpy()

    p["gender"] = joined("gender", "gender")
    p["occupations"] = joined("occupation", "occupation")
    p["citizenship"] = joined("citizenship", "country")
    p["birth_year"] = read("birth").drop_duplicates("qid").set_index("qid")["birth_year"].reindex(idx).to_numpy()
    p["field_occupations"] = p["occupations"].map(field_of)
    for c in ("gender", "occupations", "citizenship", "birth_year"):
        say(f"  {c:<12} known for {p[c].notna().mean():.1%}")
    return p


def names(p):
    say()
    say("NAME PARTS (known name from the label)")
    nl = read("name_labels_en").drop_duplicates("name").set_index("name")["label"]
    nl = nl.combine_first(read("name_labels_mul").drop_duplicates("name").set_index("name")["label"])
    fam = read("family")
    fam = fam[fam["qid"].isin(p["qid"])].sort_values(["qid", "ordinal"]).drop_duplicates("qid")
    p["family_en"] = p["qid"].map(fam.set_index("qid")["name"].map(nl))
    fl = p["label"].map(known_name)
    p["first"], p["last"] = fl.str[0], fl.str[1]
    swap = p["last"].notna() & p["family_en"].notna() & (p["family_en"] == p["first"]) & (p["family_en"] != p["last"])
    p.loc[swap, ["first", "last"]] = p.loc[swap, ["last", "first"]].to_numpy()
    p["family_first"] = swap
    regnal = p["label"].str.contains(REGNAL, na=False) & p["last"].notna() & (p["family_en"] != p["last"])
    p.loc[regnal, "first"] = p.loc[regnal, "label"].str.replace(REGNAL, "", regex=True).str.strip()
    p.loc[regnal, "last"] = None
    epithet = p["last"].isin(NOT_SURNAMES)
    p.loc[epithet, "last"] = None
    say(f"  regnal names without a surname: {regnal.sum():,} (e.g. "
        f"{', '.join(p.loc[regnal].nlargest(3, 'views_en')['label'])}); epithet surnames removed: {epithet.sum():,}")
    p["mononym"] = p["first"].notna() & p["last"].isna()
    p["first_ok"] = p["first"].str.fullmatch(FIRST_OK, na=False)
    say(f"  two-part names {(p['last'].notna()).mean():.1%}, one-word names {p['mononym'].mean():.1%}, "
        f"no usable name {p['first'].isna().mean():.1%} (digits, brackets, 'The ...')")
    say(f"  family-first order fixed for {swap.sum():,} people; first name not a plain word for "
        f"{(p['first'].notna() & ~p['first_ok']).sum():,}")
    return p


# ---------------------------------------------------------------- descriptions

def descriptions(qids, offline):
    say()
    say(f"DESCRIPTIONS (English Wikidata short descriptions, cache {DESC_CACHE.relative_to(WIKIDATA_DIR.parents[1])})")
    have = (pd.read_csv(DESC_CACHE, sep="\t", dtype=str, keep_default_na=False) if DESC_CACHE.exists()
            else pd.DataFrame(columns=["qid", "description"]))
    todo = sorted(set(qids) - set(have["qid"]))
    say(f"  {len(qids):,} wanted, {len(qids) - len(todo):,} cached, {len(todo):,} to fetch")
    if todo and offline:
        say("  --offline: not fetching; those people get an empty description")
        todo = []
    rows = []
    for i in range(0, len(todo), 200):
        vals = " ".join(f"wd:{q}" for q in todo[i:i + 200])
        query = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX schema: <http://schema.org/> "
                 f'SELECT ?item ?d WHERE {{ VALUES ?item {{ {vals} }} ?item schema:description ?d FILTER(LANG(?d)="en") }}')
        for attempt in range(8):
            r = requests.post(QLEVER, data={"query": query}, timeout=120,
                              headers={"Accept": "text/tab-separated-values", "User-Agent": USER_AGENT})
            if r.status_code != 429:
                break
            wait = int(r.headers.get("Retry-After", 0) or 0) or 10 * 2 ** min(attempt, 4)
            say(f"  QLever rate limit, waiting {wait}s")
            time.sleep(wait)
        r.raise_for_status()
        t = pd.read_csv(io.StringIO(r.content.decode("utf-8")), sep="\t", dtype=str, keep_default_na=False)
        for item, d in zip(t.iloc[:, 0], t.iloc[:, 1]):
            rows.append((item.strip("<>").rsplit("/", 1)[-1], re.sub(r'^"|"?@en$', "", d)))
        say(f"  fetched {min(i + 200, len(todo)):,}/{len(todo):,}")
        time.sleep(2)
    if todo:
        got = {q for q, _ in rows}
        rows += [(q, "") for q in todo if q not in got]   # none in English: cached as "" so not asked again
        have = pd.concat([have, pd.DataFrame(rows, columns=["qid", "description"])]).drop_duplicates("qid")
        have.to_csv(DESC_CACHE, sep="\t", index=False)
        say(f"  cache now {len(have):,} rows")
    d = dict(zip(have["qid"], have["description"]))
    out = [d.get(q, "") for q in qids]
    say(f"  with a description: {sum(bool(x) for x in out):,}/{len(qids):,}")
    return out


# ---------------------------------------------------------------- checks and report

def census():
    say()
    say("NAME SOURCES (for step 2's invented names)")
    for f in ("ssa_first_names_1960_2020.tsv", "census_1990_surnames.tsv"):
        path = CENSUS_DIR / f
        if not path.exists():
            sys.exit(f"missing {path} -- run pipeline/download/name_sources.py")
        say(f"  {f:<32} {sum(1 for _ in open(path, encoding='utf-8')) - 1:>8,} rows")


def report(p, months):
    say()
    say("BUCKETS")
    c = p.groupby("bucket_en").agg(people=("qid", "size"), min_views=("views_en", "min"),
                                   max_views=("views_en", "max"))
    c.index = c.index.map(BUCKET_NAMES)
    table(c)
    b1 = p[p["bucket_en"] == 1]
    say()
    say(f"B1: {len(b1):,} people (median monthly views >= {b1['views_en'].min():,.0f})")
    say(f"  two-part name with a plain first name {(b1['last'].notna() & b1['first_ok']).sum():,}, "
        f"one-word {b1['mononym'].sum():,}, no usable name {b1['first'].isna().sum():,}")
    say("  field mix (%):")
    table((b1["field"].value_counts(normalize=True) * 100).round(1).to_frame("B1 %"))
    say("  gender (%):")
    table((b1["gender"].fillna("unknown").value_counts(normalize=True) * 100).round(1).head(5).to_frame("B1 %"))
    say(f"  born: median {b1['birth_year'].median():.0f}, before 1900 {(b1['birth_year'] < 1900).mean():.1%}, "
        f"unknown {b1['birth_year'].isna().mean():.1%}")
    say("  top 15 by median monthly views:")
    table(b1.nsmallest(15, "rank_en")[["label", "rank_en", "views_en", "views_mean_en", "field", "description_en"]]
          .set_index("label").round(2))
    say()
    say("PER FIELD (two-part names with a plain first name): how deep the N most famous go")
    u = p[p["last"].notna() & p["first_ok"]].sort_values("rank_en")
    rows = []
    for f, g in u.groupby("field"):
        r = {"field": f, "in_B1": int((g["bucket_en"] == 1).sum()), "people": len(g)}
        for n in (50, 100):
            if len(g) >= n:
                x = g.iloc[n - 1]
                r[f"#{n} rank"], r[f"#{n} views"], r[f"#{n} bucket"] = int(x["rank_en"]), int(x["views_en"]), int(x["bucket_en"])
        r["#100 is"] = g.iloc[99]["label"] if len(g) >= 100 else ""
        rows.append(r)
    table(pd.DataFrame(rows).set_index("field").sort_values("in_B1", ascending=False))
    moved = b1[b1["field"] != b1["field_occupations"]]
    say(f"  B1 people whose description moved them to another field than their occupations: {len(moved):,}, e.g.")
    table(moved.nsmallest(12, "rank_en")[["label", "field_occupations", "field", "description_en"]].set_index("label"))
    say()
    say("SPOT CHECKS")
    s = p[p["label"].isin(SPOT)].sort_values("views_en", ascending=False).drop_duplicates("label").set_index("label")
    table(s.reindex([x for x in SPOT if x in s.index])[["rank_en", "views_en", "views_mean_en", "pct_en", "bucket_en",
                                                        "first", "last", "field", "views_renamed_share"]].round(3))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--describe-buckets", default="1", help="buckets that get English descriptions, e.g. 1 or 1,2")
    ap.add_argument("--describe-top", type=int, default=1000,
                    help="also describe the N most read two-part names in each occupation field")
    ap.add_argument("--offline", action="store_true", help="do not fetch missing descriptions")
    a = ap.parse_args()
    describe = [int(x) for x in a.describe_buckets.split(",")]

    p, months = fame()
    p = attributes(p)
    p = names(p)
    usable = p["last"].notna() & p["first_ok"]
    top = p[usable].sort_values("rank_en").groupby("field_occupations").head(a.describe_top).index
    want = p["bucket_en"].isin(describe)
    want.loc[top] = True
    p["description_en"] = ""
    p.loc[want, "description_en"] = descriptions(p.loc[want, "qid"].tolist(), a.offline)
    fd = p["description_en"].map(field_of_description)
    p["field"] = fd.fillna(p["field_occupations"])
    p["field_source"] = np.where(fd.notna(), "description", "occupations")
    say(f"  field from the description for {fd.notna().sum():,} people, from occupations for the rest")
    census()
    report(p, months)

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["qid", "label", "title_en", "first", "last", "family_first", "mononym", "first_ok", "gender",
            "birth_year", "occupations", "citizenship", "field", "field_source", "field_occupations",
            "description_en", "rank_en", "views_en", "views_mean_en", "views_renamed_share", "months_read",
            "pct_en", "bucket_en"]
    p = p[cols].sort_values("views_en", ascending=False).reset_index(drop=True)
    out = {"people_en.parquet": STAGE_DIR / "people_en.parquet", "b1_en.tsv": STAGE_DIR / "b1_en.tsv"}
    p.to_parquet(out["people_en.parquet"], index=False)
    p[p["bucket_en"] == 1].to_csv(out["b1_en.tsv"], sep="\t", index=False)
    say()
    say(f"WROTE {STAGE_DIR}: people_en.parquet ({len(p):,} rows), b1_en.tsv ({(p['bucket_en'] == 1).sum():,} rows), "
        "report.txt, manifest.json")
    (STAGE_DIR / "report.txt").write_text("\n".join(LOG) + "\n")
    manifest = {
        "script": "pipeline/00_stage_people.py", "args": vars(a),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - T0, 1),
        "window": [months[0], months[-1]], "months": months,
        "inputs": {"wikidata_manifest": json.loads((WIKIDATA_DIR / "_manifest.json").read_text())
                   if (WIKIDATA_DIR / "_manifest.json").exists() else None,
                   "description_cache_rows": sum(1 for _ in open(DESC_CACHE)) - 1 if DESC_CACHE.exists() else 0},
        "counts": {"people": len(p), **{BUCKET_NAMES[k]: int(v) for k, v in p["bucket_en"].value_counts().sort_index().items()}},
        "outputs": {k: sha256(v) for k, v in out.items()},
    }
    (STAGE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


if __name__ == "__main__":
    main()
