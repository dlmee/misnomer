#!/usr/bin/env python3
"""
Summaries of people.parquet / names.parquet for the Namesake Fame Atlas page.

Writes atlas/<name>.json as {rows, meta}; meta carries this script's own text so the
numbers can be checked and rerun. Read-only on the step 3 outputs, a minute or two.

    python viewers/export_atlas.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import WIKIS  # noqa: E402
from paths import ATLAS_DIR, PEOPLE_DIR  # noqa: E402

OUT = ATLAS_DIR
SEED = 7
BANDS = [(0, 50, "below median"), (50, 90, "50–90th"), (90, 99, "90–99th"),
         (99, 99.9, "99–99.9th"), (99.9, 100.01, "top 0.1%")]
OTHERS = [w for w in WIKIS if w != "en"]


def band_of(pct):
    out = pd.Series(pd.NA, index=pct.index, dtype="object")
    for lo, hi, name in BANDS:
        out[(pct >= lo) & (pct < hi)] = name
    return out


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    if v is pd.NA or v is None:
        return None
    return v


def write(name, df, note):
    OUT.mkdir(exist_ok=True)
    rows = [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]
    meta = [{"label": "export_atlas.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": "people.parquet, names.parquet (03_build_tables.py), 12 months Nov 2025 – Oct 2026"},
            {"label": "What", "value": note}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))
    print(f"{name:<14} {len(rows):>7,} rows  {(OUT / f'{name}.json').stat().st_size / 1e6:.2f} MB")


def main():
    cols = (["qid", "label", "given_en", "given_source", "gender", "birth_year", "occupations", "citizenship",
             "n_wikis", "fame_max", "fame_min", "fame_spread", "fame_spread_present", "fame_top_wiki"]
            + [f"{p}_{w}" for w in WIKIS for p in ("views", "pct", "has")])
    p = pd.read_parquet(PEOPLE_DIR / "people.parquet", columns=cols)
    names = pd.read_parquet(PEOPLE_DIR / "names.parquet")
    p["band"] = band_of(p["fame_max"])

    # 1. distribution of median monthly views, per Wikipedia
    edges = np.round(np.arange(0, 6.61, 0.2), 1)
    rows = []
    for w in WIKIS:
        v = p.loc[p[f"has_{w}"], f"views_{w}"]
        counts, _ = np.histogram(np.log10(v + 1), bins=edges)
        rows += [{"wiki": w, "log_lo": edges[i], "views_lo": round(10 ** edges[i] - 1, 1), "n": int(c),
                  "share": c / len(v)} for i, c in enumerate(counts)]
    write("hist", pd.DataFrame(rows), "Histogram of log10(median monthly views + 1), bins of 0.2, per Wikipedia.")

    # 2. quantiles + agreement with English
    rows = []
    for w in WIKIS:
        v = p.loc[p[f"has_{w}"], f"views_{w}"]
        both = p[p["has_en"] & p[f"has_{w}"]]
        rho = both[f"pct_en"].corr(both[f"pct_{w}"], method="spearman") if w != "en" else 1.0
        rows.append({"wiki": w, "people": len(v), "zero_share": (v == 0).mean(),
                     "p10": v.quantile(.1), "p50": v.median(), "p90": v.quantile(.9), "p99": v.quantile(.99),
                     "p999": v.quantile(.999), "max": v.max(),
                     "also_on_en": len(both), "rank_corr_with_en": rho})
    write("summary", pd.DataFrame(rows), "Per Wikipedia: people with an article, view quantiles, Spearman rank correlation of percentiles with English among people on both.")

    # 3. decile x decile: English vs each other Wikipedia, among people on both
    rows = []
    for w in OTHERS:
        both = p[p["has_en"] & p[f"has_{w}"]]
        de = np.minimum((both["pct_en"] // 10).astype(int), 9)
        do = np.minimum((both[f"pct_{w}"] // 10).astype(int), 9)
        tab = pd.crosstab(de, do).reindex(index=range(10), columns=range(10), fill_value=0)
        for i in range(10):
            for j in range(10):
                rows.append({"wiki": w, "en_decile": i + 1, "other_decile": j + 1, "n": int(tab.iat[i, j])})
    write("pairs", pd.DataFrame(rows), "People on both English and the other Wikipedia, counted by English percentile decile and other-Wikipedia decile.")

    # 4. who sits in each fame band (band = highest percentile on any of the 7 Wikipedias)
    rows = []
    for lo, hi, name in BANDS:
        b = p[p["band"] == name]
        g = b["gender"].fillna("")
        rows.append({"band": name, "people": len(b),
                     "female_share": g.str.contains("female").mean(),
                     "median_birth_year": b["birth_year"].median(),
                     "born_after_1960": (b["birth_year"] >= 1960).mean(),
                     "mean_wikis": b["n_wikis"].mean(),
                     "given_from_wikidata": b["given_source"].isin(["ordinal", "label_match", "single", "ambiguous"]).mean()})
    write("bands", pd.DataFrame(rows), "Fame band = highest percentile reached on any of the seven Wikipedias.")

    occ = p[["band", "occupations"]].dropna().copy()
    occ["occupation"] = occ["occupations"].str.split("; ")
    occ = occ.explode("occupation")
    top = occ["occupation"].value_counts().head(14).index
    band_n = p["band"].value_counts()
    rows = []
    for _, _, name in BANDS:
        sub = occ[(occ["band"] == name) & occ["occupation"].isin(top)]
        vc = sub["occupation"].value_counts()
        rows += [{"band": name, "occupation": o, "share": vc.get(o, 0) / band_n[name]} for o in top]
    write("occupations", pd.DataFrame(rows), "Share of people in each fame band listing each of the 14 most common occupations (people can list several).")

    # 5. people sample: top 60 per Wikipedia by views + 700 random per band
    rng = np.random.default_rng(SEED)
    picks = set()
    for w in WIKIS:
        picks |= set(p.nlargest(60, f"views_{w}")["qid"])
    for _, _, name in BANDS:
        b = p.loc[p["band"] == name, "qid"].to_numpy()
        picks |= set(rng.choice(b, size=min(700, len(b)), replace=False))
    s = p[p["qid"].isin(picks)].copy()
    s["occupation"] = s["occupations"].fillna("").str.split("; ").str[:2].str.join(", ")
    s["country"] = s["citizenship"].fillna("").str.split("; ").str[0]
    keep = (["qid", "label", "given_en", "gender", "birth_year", "occupation", "country", "n_wikis", "band",
             "fame_max", "fame_spread", "fame_spread_present", "fame_top_wiki"]
            + [f"pct_{w}" for w in WIKIS] + [f"views_{w}" for w in WIKIS])
    s = s[keep].sort_values("fame_max", ascending=False)
    write("people", s, f"Sample: the 60 most viewed people on each Wikipedia, plus 700 random people per fame band (seed {SEED}).")

    # 6. names with 20+ holders
    dom = names[[f"dominance_{w}" for w in WIKIS]]
    n = names[names["n_holders"] >= 20].copy()
    n["dominance_mean"] = dom.loc[n.index].mean(axis=1)
    n["dominance_min"] = dom.loc[n.index].min(axis=1)
    n["top_occupation"] = n["top_occupations"].fillna("").str.split("; ").str[0]
    n = n[["given_en", "n_holders", "top_label", "top_occupation", "top_fame_max", "top_fame_spread",
           "top_fame_spread_present", "dominance_mean", "dominance_min"]
          + [f"dominance_{w}" for w in WIKIS]].sort_values("n_holders", ascending=False)
    write("names", n, "Given names shared by 20+ people. Dominance = the most-viewed holder's share of all views for the name on that Wikipedia.")

    # 7. possible automated traffic: English far above what the other Wikipedias predict
    many = p[p["has_en"] & (p[[f"has_{w}" for w in OTHERS]].sum(axis=1) >= 4) & (p["views_en"] >= 20000)].copy()
    other_pct = many[[f"pct_{w}" for w in OTHERS]].mean(axis=1)
    many["en_minus_others"] = many["pct_en"] - other_pct
    logs = np.log10(many[[f"views_{w}" for w in OTHERS]] + 1).mean(axis=1)
    many["en_vs_others_x"] = (many["views_en"] + 1) / (10 ** logs)
    f = many.nlargest(25, "en_vs_others_x")[["qid", "label", "occupations", "views_en", "views_es", "views_pt",
                                             "views_zh", "en_vs_others_x", "pct_en"]]
    f["occupations"] = f["occupations"].fillna("").str.split("; ").str[:2].str.join(", ")
    write("flags", f, "People with 20k+ English views a month and 4+ other articles, ranked by English views divided by the geometric mean of their other-Wikipedia views.")


if __name__ == "__main__":
    main()
