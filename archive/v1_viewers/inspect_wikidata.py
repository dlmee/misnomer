#!/usr/bin/env python3
"""
Look around step 1's output (wikidata/) without writing anything.

    python viewers/inspect_wikidata.py                      # overview
    python viewers/inspect_wikidata.py "Cristiano Ronaldo"  # people whose label contains this
    python viewers/inspect_wikidata.py --qid Q11571 Q615    # exact people
    python viewers/inspect_wikidata.py --name Cristiano     # a given name: spellings, holders
    python viewers/inspect_wikidata.py --random 5           # random people, to eyeball quality

Searches match English labels (falling back to "mul"), case-insensitive; use --lang ar etc. to search another script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from functools import lru_cache

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import LABEL_LANGS, WIKIS  # noqa: E402
from paths import WIKIDATA_DIR  # noqa: E402


@lru_cache(None)
def t(name):
    return pd.read_parquet(WIKIDATA_DIR / f"{name}.parquet")


@lru_cache(None)
def labels(lang):
    return t(f"labels_{lang}").drop_duplicates("qid").set_index("qid")["label"]


@lru_cache(None)
def name_label(lang):
    return t(f"name_labels_{lang}").drop_duplicates("name").set_index("name")["label"]


@lru_cache(None)
def ent():
    return t("entity_labels").drop_duplicates("entity").set_index("entity")["label"]


def en_label(qid):
    return labels("en").get(qid) or labels("mul").get(qid)


def name_spellings(nq):
    return {lang: name_label(lang).get(nq) for lang in LABEL_LANGS if name_label(lang).get(nq)}


def profile(qid):
    print(f"\n=== {qid}  {en_label(qid) or '(no English label)'}  https://www.wikidata.org/wiki/{qid}")
    for lang in LABEL_LANGS:
        lab = labels(lang).get(qid)
        if lab:
            print(f"  label {lang:<4} {lab}")
    for w in WIKIS:
        sl = t(f"sitelinks_{w}")
        hit = sl.loc[sl["qid"] == qid, "title"]
        print(f"  {w}.wikipedia  {hit.iat[0] if len(hit) else '-'}")
    for kind in ("given", "family"):
        rows = t(kind)[t(kind)["qid"] == qid].sort_values("ordinal")
        for _, r in rows.iterrows():
            sp = name_spellings(r["name"])
            ordn = "" if pd.isna(r["ordinal"]) else f" #{r['ordinal']}"
            print(f"  {kind:<7}{ordn:<4} {r['name']:<11} " + ", ".join(f"{k}={v}" for k, v in sp.items()))
    for name, col in (("gender", "gender"), ("occupation", "occupation"), ("citizenship", "country")):
        vals = t(name).loc[t(name)["qid"] == qid, col]
        print(f"  {name:<12} " + "; ".join(sorted(ent().get(v, v) for v in vals)))
    by = t("birth").loc[t("birth")["qid"] == qid, "birth_year"]
    print(f"  birth year   {by.iat[0] if len(by) else '-'}")


def overview():
    m = json.loads((WIKIDATA_DIR / "_manifest.json").read_text())
    print(f"{'query':<20} {'rows':>11} {'count':>11}")
    for k, v in m.items():
        c = v["count_query"]
        print(f"{k:<20} {v['rows']:>11,} {('' if c is None else f'{c:,}'):>11}")
    qids = pd.concat([t(f"sitelinks_{w}")["qid"] for w in WIKIS])
    per = qids.value_counts()
    print(f"\nPeople with an article on at least one of {WIKIS}: {len(per):,}")
    print("Articles per person (how many of our Wikipedias):")
    print(per.value_counts().sort_index().to_string())
    n = len(per)
    print("\nCoverage among those people:")
    for name, col in (("given", "qid"), ("family", "qid"), ("occupation", "qid"),
                      ("citizenship", "qid"), ("gender", "qid"), ("birth", "qid")):
        print(f"  {name:<12} {t(name)[col].nunique() / n:6.1%}")
    for lang in LABEL_LANGS:
        print(f"  label_{lang:<6} {labels(lang).index.nunique() / n:6.1%}")
    g = t("given")
    print(f"\nGiven names: {g['name'].nunique():,} distinct name items; "
          f"{g.groupby('qid').size().gt(1).mean():.1%} of people have more than one; "
          f"{g['ordinal'].notna().mean():.1%} of rows carry an ordinal")
    top = g.drop_duplicates(["qid", "name"])["name"].value_counts().head(15)
    print("Most shared given-name items:")
    for nq, c in top.items():
        print(f"  {c:>7,}  {nq:<11} {name_label('en').get(nq) or name_label('mul').get(nq)}")


def by_name(text):
    en = name_label("en").combine_first(name_label("mul"))
    items = en[en.str.casefold() == text.casefold()].index
    if not len(items):
        print(f"no given/family-name item spelled {text!r}")
        return
    g = t("given")
    for nq in items:
        holders = g.loc[g["name"] == nq, "qid"].unique()
        print(f"\n=== {nq}  {text}  https://www.wikidata.org/wiki/{nq}  ({len(holders):,} people have it as a given name)")
        for lang, s in name_spellings(nq).items():
            print(f"  {lang:<4} {s}")
        counts = pd.Series({q: sum(q in set(t(f'sitelinks_{w}')['qid']) for w in WIKIS) for q in holders[:5000]})
        for q in counts.sort_values(ascending=False).index[:10]:
            print(f"  {q:<11} on {counts[q]} of our Wikipedias  {en_label(q)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("search", nargs="?", help="substring of a person's label")
    ap.add_argument("--lang", default="en", help="label language to search (default en, falls back to mul)")
    ap.add_argument("--qid", nargs="*")
    ap.add_argument("--name", help="a given name, e.g. Cristiano")
    ap.add_argument("--random", type=int)
    ap.add_argument("--max", type=int, default=5, help="max people to show for a search")
    args = ap.parse_args()

    if args.qid:
        for q in args.qid:
            profile(q)
    elif args.name:
        by_name(args.name)
    elif args.random:
        for q in t("sitelinks_en")["qid"].sample(args.random):
            profile(q)
    elif args.search:
        lab = labels(args.lang)
        if args.lang == "en":
            lab = lab.combine_first(labels("mul"))
        hits = lab[lab.str.contains(args.search, case=False, regex=False)]
        exact = hits[hits.str.casefold() == args.search.casefold()]
        hits = pd.concat([exact, hits.drop(exact.index)])
        print(f"{len(hits):,} matches" + (f", showing {args.max}" if len(hits) > args.max else ""))
        for q in hits.index[:args.max]:
            profile(q)
    else:
        overview()


if __name__ == "__main__":
    main()
