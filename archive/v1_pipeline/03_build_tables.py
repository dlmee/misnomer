#!/usr/bin/env python3
"""
Step 3: fame per language Wikipedia, and the name table.

Joins step 1 (wikidata/) and step 2 (pageviews/) into

  people.parquet   one row per person:
                   labels per language, gender, birth year, occupations, citizenship,
                   primary given name (+ how it was chosen, + its spelling per language),
                   family name, and per Wikipedia w:
                     has_<w>    has an article there that was read in the window (no views in any
                                month = the article did not exist yet, e.g. people notable after it)
                     views_<w>  median monthly views over the window (months with no row count as 0)
                     pct_<w>    percentile of views_<w> among people with an article on w (NaN if none)
                   fame_max / fame_min / fame_spread over all wikis, no article counted as 0;
                   fame_spread_present over only the wikis with an article.

  names.parquet    one row per given name (grouped on the English spelling, case-folded):
                     n_holders               people sharing it (a rough stand-in for how common it is)
                     per Wikipedia w: n_holders_<w>, top_<w>_qid / top_<w>_label / top_<w>_pct,
                     dominance_<w> (top holder's share of the name's views on w)
                     top_qid ... the holder with the highest fame_max, with that person's
                     pct per wiki and fame_spread; same_top_all = one person tops every wiki
                     given_<lang>            most common spelling of the name per language

  _report.txt      the sanity report printed at the end

Free, no GPU, a few minutes.

Usage:
    python pipeline/03_build_tables.py
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import LABEL_LANGS, WIKIS, title_key
from paths import PAGEVIEWS_DIR, PEOPLE_DIR, WIKIDATA_DIR

LATIN = {"en", "es", "pt", "af", "id"}  # where Wikidata's "mul" spelling is a usable fallback
SPOT_CHECKS = {"Q11571": "Cristiano Ronaldo", "Q615": "Lionel Messi", "Q76": "Barack Obama",
               "Q1001": "Mahatma Gandhi", "Q8023": "Nelson Mandela"}


def read(wd: Path, name, required=True):
    path = wd / f"{name}.parquet"
    if not path.exists():
        if required:
            sys.exit(f"missing {path} -- run 01_wikidata_people.py first")
        return None
    return pd.read_parquet(path)


# ---------------------------------------------------------------- fame

def build_fame(wd: Path, pv_dir: Path, steps, add_renamed=False):
    sl = []
    for w in WIKIS:
        df = read(wd, f"sitelinks_{w}")
        df["wiki"] = w
        sl.append(df)
    sl = pd.concat(sl, ignore_index=True)
    sl["key"] = sl["title"].map(title_key)
    sl = sl.drop_duplicates(["qid", "wiki"])
    steps.update(1)

    months = sorted(p for p in pv_dir.glob("[0-9]" * 6 + ".parquet"))
    if not months:
        sys.exit(f"no monthly files in {pv_dir} -- run 02_pageviews.py first")
    mat = np.zeros((len(sl), len(months)), dtype=np.int64)
    idx = pd.MultiIndex.from_frame(sl[["wiki", "key"]])
    for j, p in enumerate(tqdm(months, desc="  reading months", leave=False)):
        pv = pd.read_parquet(p)
        s = pv.groupby(["wiki", "title"])["views"].sum()
        mat[:, j] = s.reindex(idx, fill_value=0).to_numpy()
        byid = p.with_name(f"_byid_{p.name}")
        if add_renamed and byid.exists():   # en views under an old title, matched by page id (02_pageviews.py)
            b = pd.read_parquet(byid).groupby(["wiki", "title"])["views"].sum()
            mat[:, j] += b.reindex(idx, fill_value=0).to_numpy()
    unread = mat.sum(axis=1) == 0
    print(f"  articles with no views in the window (left out): "
          + ", ".join(f"{w} {int(unread[(sl.wiki == w).to_numpy()].sum()):,}" for w in WIKIS))
    sl, mat = sl[~unread].reset_index(drop=True), mat[~unread]
    sl["views"] = np.median(mat, axis=1)
    sl["views_mean"] = mat.mean(axis=1)
    sl["pct"] = sl.groupby("wiki")["views"].rank(pct=True, method="average") * 100
    steps.update(1)

    wide = sl.pivot(index="qid", columns="wiki", values=["title", "views", "pct"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    for w in WIKIS:
        for col in (f"title_{w}", f"views_{w}", f"pct_{w}"):
            if col not in wide:
                wide[col] = np.nan
        wide[f"has_{w}"] = wide[f"title_{w}"].notna()
        wide[f"views_{w}"] = wide[f"views_{w}"].astype(float)
        wide[f"pct_{w}"] = wide[f"pct_{w}"].astype(float)
    eff = wide[[f"pct_{w}" for w in WIKIS]].fillna(0.0)
    present = wide[[f"pct_{w}" for w in WIKIS]]
    wide["n_wikis"] = wide[[f"has_{w}" for w in WIKIS]].sum(axis=1)
    wide["fame_max"] = eff.max(axis=1)
    wide["fame_min"] = eff.min(axis=1)
    wide["fame_spread"] = wide["fame_max"] - wide["fame_min"]
    wide["fame_spread_present"] = present.max(axis=1) - present.min(axis=1)
    wide["fame_top_wiki"] = eff.idxmax(axis=1).str.removeprefix("pct_")
    return wide, [p.stem for p in months]


# ---------------------------------------------------------------- attributes

def first_token(s):
    if not isinstance(s, str) or not s.strip():
        return None
    return s.split()[0].strip(",.")


def build_attributes(wd: Path, people: pd.DataFrame, steps):
    for lang in LABEL_LANGS:
        lab = read(wd, f"labels_{lang}").drop_duplicates("qid").set_index("qid")["label"]
        people[f"label_{lang}"] = lab.reindex(people.index)
    people["label"] = people["label_en"].fillna(people["label_mul"])
    steps.update(1)

    ent = read(wd, "entity_labels").drop_duplicates("entity").set_index("entity")["label"]

    def joined(name, col):
        df = read(wd, name)
        df["l"] = df[col].map(ent).fillna(df[col])
        return df.groupby("qid")["l"].agg(lambda s: "; ".join(sorted(set(s))))

    people["gender"] = joined("gender", "gender").reindex(people.index)
    people["occupations"] = joined("occupation", "occupation").reindex(people.index)
    people["citizenship"] = joined("citizenship", "country").reindex(people.index)
    people["birth_year"] = read(wd, "birth").drop_duplicates("qid").set_index("qid")["birth_year"] \
        .reindex(people.index)
    steps.update(1)

    # name item -> spelling per language
    name_lab = {}
    for lang in LABEL_LANGS:
        df = read(wd, f"name_labels_{lang}").drop_duplicates("name")
        name_lab[lang] = df.set_index("name")["label"]
    name_en = name_lab["en"].combine_first(name_lab["mul"])

    # primary given name: series ordinal 1 > matches first word of the English label > only one > first listed
    g = read(wd, "given")
    g = g[g["qid"].isin(people.index)].copy()
    g["name_en"] = g["name"].map(name_en)
    g["tok"] = g["qid"].map(people["label"].map(first_token))
    g["rank"] = np.select(
        [g["ordinal"].fillna(0).eq(1), g["name_en"].notna() & g["name_en"].eq(g["tok"])],
        [0, 1], default=3)
    n_per = g.groupby("qid")["name"].transform("size")
    g.loc[(g["rank"] == 3) & (n_per == 1), "rank"] = 2
    g = g.sort_values(["qid", "rank", "ordinal"]).drop_duplicates("qid")
    source = g.set_index("qid")["rank"].map({0: "ordinal", 1: "label_match", 2: "single", 3: "ambiguous"})
    people["given_qid"] = g.set_index("qid")["name"].reindex(people.index)
    people["given_source"] = source.reindex(people.index)
    people["given_en"] = people["given_qid"].map(name_en)
    no_item = people["given_en"].isna()
    people.loc[no_item, "given_en"] = people.loc[no_item, "label"].map(first_token)
    people.loc[no_item & people["given_qid"].isna(), "given_source"] = "label_token"
    people.loc[no_item & people["given_qid"].notna(), "given_source"] = "label_token_unlabelled_item"
    for lang in WIKIS:
        spelled = people["given_qid"].map(name_lab[lang])
        if lang in LATIN:
            spelled = spelled.fillna(people["given_qid"].map(name_lab["mul"]))
        if lang != "zh":  # Chinese labels have no spaces, so the first "word" is the whole name
            spelled = spelled.fillna(people[f"label_{lang}"].map(first_token))
        people[f"given_{lang}"] = spelled

    f = read(wd, "family")
    f = f[f["qid"].isin(people.index)].sort_values(["qid", "ordinal"]).drop_duplicates("qid").set_index("qid")
    people["family_qid"] = f["name"].reindex(people.index)
    people["family_en"] = people["family_qid"].map(name_en)
    steps.update(1)
    return people


# ---------------------------------------------------------------- names

def build_names(people: pd.DataFrame, steps):
    p = people[people["given_en"].notna()].copy()
    p["name_key"] = p["given_en"].str.casefold().str.strip()
    grp = p.groupby("name_key")
    names = pd.DataFrame({"given_en": grp["given_en"].agg(lambda s: s.mode().iat[0]),
                          "n_holders": grp.size()})
    for w in WIKIS:
        has = p[p[f"has_{w}"]]
        gw = has.groupby("name_key")
        names[f"n_holders_{w}"] = gw.size().reindex(names.index).fillna(0).astype(int)
        top = has.sort_values(f"views_{w}", ascending=False).drop_duplicates("name_key").set_index("name_key")
        names[f"top_{w}_qid"] = top["qid"]
        names[f"top_{w}_label"] = top["label"]
        names[f"top_{w}_pct"] = top[f"pct_{w}"]
        total = gw[f"views_{w}"].sum()
        names[f"dominance_{w}"] = (top[f"views_{w}"] / total.replace(0, np.nan)).reindex(names.index)
    steps.update(1)

    best = p.sort_values("fame_max", ascending=False).drop_duplicates("name_key").set_index("name_key")
    names["top_qid"] = best["qid"]
    names["top_label"] = best["label"]
    names["top_occupations"] = best["occupations"]
    names["top_citizenship"] = best["citizenship"]
    for w in WIKIS:
        names[f"top_pct_{w}"] = best[f"pct_{w}"]
    for col in ("fame_max", "fame_min", "fame_spread", "fame_spread_present", "fame_top_wiki"):
        names[f"top_{col}"] = best[col]
    tops = names[[f"top_{w}_qid" for w in WIKIS]]
    names["same_top_all"] = tops.notna().all(axis=1) & tops.eq(names["top_qid"], axis=0).all(axis=1)
    for lang in WIKIS:
        names[f"given_{lang}"] = grp[f"given_{lang}"].agg(
            lambda s: s.mode().iat[0] if s.notna().any() else None)
    steps.update(1)
    return names.reset_index()


# ---------------------------------------------------------------- report

def report(people, names, months):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 40)
    print(f"Window: {months[0]} .. {months[-1]} ({len(months)} months)\n")
    print(f"People: {len(people):,}")
    rows = []
    for w in WIKIS:
        v = people.loc[people[f"has_{w}"], f"views_{w}"]
        rows.append({"wiki": w, "people": len(v), "zero_views": (v == 0).mean(),
                     **{f"p{q}": v.quantile(q / 100) for q in (10, 50, 90, 99, 99.9)}, "max": v.max()})
    print("Median monthly views per person, by Wikipedia:")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.2f}" if x < 1 else f"{x:,.0f}"))

    print("\nGiven name source:")
    print(people["given_source"].value_counts(dropna=False).to_string())
    print("\nGiven name spelling available, per language:")
    print(pd.Series({w: people[f"given_{w}"].notna().mean() for w in WIKIS}).map("{:.1%}".format).to_string())

    cols = ["label", "given_en", "occupations"] + [f"pct_{w}" for w in WIKIS] + ["fame_spread"]
    print("\nSpot checks:")
    print(people.reindex(list(SPOT_CHECKS))[cols].round(1).to_string())

    print("\nMost famous per Wikipedia (by median monthly views):")
    for w in WIKIS:
        top = people.nlargest(5, f"views_{w}")
        print(f"  {w}: " + ", ".join(f"{l} ({v:,.0f})" for l, v in zip(top["label"], top[f"views_{w}"])))

    print("\nNational celebrities -- top 1% somewhere, big spread across Wikipedias:")
    nat = people[people["fame_max"] >= 99].nlargest(15, "fame_spread")
    print(nat[cols].round(1).to_string())

    print("\nGlobal celebrities -- top 1% on every one of our Wikipedias:")
    glob = people[people["fame_min"] >= 99].nlargest(15, "fame_max")
    print(glob[cols].round(1).to_string())

    ncols = ["given_en", "n_holders", "top_label", "top_fame_spread"] + [f"dominance_{w}" for w in WIKIS]
    dom = names[(names["n_holders"] >= 20) & (names["top_fame_max"] >= 99)]
    dom = dom.assign(dom_min=dom[[f"dominance_{w}" for w in WIKIS]].min(axis=1))
    print(f"\nNames: {len(names):,} distinct given names ({(names['n_holders'] >= 20).sum():,} with 20+ holders)")
    print("\nCommon names (20+ holders) whose famous holder dominates on every Wikipedia:")
    print(dom.nlargest(15, "dom_min")[ncols].round(2).to_string(index=False))
    print("\nCommon names (20+ holders), top holder with the biggest cross-Wikipedia spread:")
    print(dom.nlargest(15, "top_fame_spread")[ncols].round(2).to_string(index=False))
    calm = names[(names["n_holders"] >= 200) & (names["top_fame_max"] < 90)]
    print(f"\nPossible control pool -- 200+ holders, nobody above the 90th percentile anywhere: {len(calm):,} names")
    print(calm.nlargest(10, "n_holders")[["given_en", "n_holders", "top_label", "top_fame_max"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wikidata-dir", type=Path, default=WIKIDATA_DIR)
    ap.add_argument("--pageviews-dir", type=Path, default=PAGEVIEWS_DIR)
    ap.add_argument("--out-dir", type=Path, default=PEOPLE_DIR)
    ap.add_argument("--add-renamed", action="store_true",
                    help="add English views found under an old title by page id (pageviews/_byid_*.parquet)")
    args = ap.parse_args()

    with tqdm(total=7, desc="building", unit="step") as steps:
        people, months = build_fame(args.wikidata_dir, args.pageviews_dir, steps, args.add_renamed)
        people = build_attributes(args.wikidata_dir, people, steps)
        people.index.name = "qid"
        people = people.reset_index()
        names = build_names(people, steps)
        people.to_parquet(args.out_dir / "people.parquet", index=False)
        names.to_parquet(args.out_dir / "names.parquet", index=False)
        steps.update(0)

    buf = io.StringIO()
    with redirect_stdout(buf):
        report(people.set_index("qid", drop=False), names, months)
    (args.out_dir / "_report.txt").write_text(buf.getvalue())
    print(buf.getvalue())
    print(f"Wrote {args.out_dir / 'people.parquet'} ({len(people):,} rows), "
          f"{args.out_dir / 'names.parquet'} ({len(names):,} rows), {args.out_dir / '_report.txt'}")


if __name__ == "__main__":
    main()
