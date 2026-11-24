#!/usr/bin/env python3
"""
Write sample_view.html: a self-contained page for browsing sample.tsv by its attributes.

Also reads name_stats.tsv and quotas.tsv from 04_sample.py. Click any bar to filter (values within a panel are OR'd, panels are AND'd); every panel
recounts under the other panels' filters, so e.g. clicking "sport" shows its occupation mix.
Rerun after 04_sample.py to refresh. Takes a second.

    python data/misnomer/version_2/view_sample.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import HERE, WIKIS

TEMPLATE = HERE / "view_sample_template.html"
OUT = HERE / "sample_view.html"


def era(y):
    if pd.isna(y):
        return "unknown"
    y = int(y)
    if y < 1500:
        return "before 1500"
    if y < 1800:
        return "1500–1799"
    if y < 1900:
        return "1800s"
    if y < 1940:
        return "1900–1939"
    if y < 1960:
        return "1940–1959"
    if y < 1980:
        return "1960–1979"
    return "1980 on"


def split(v):
    return [] if pd.isna(v) or not str(v).strip() else [x for x in str(v).split("; ") if x]


def num(v, nd=3):
    return None if pd.isna(v) else round(float(v), nd)


def main():
    s = pd.read_csv(HERE / "sample.tsv", sep="\t")
    parts = s["stratum"].str.split("/")
    rows = []
    for i, r in s.iterrows():
        p = parts[i]
        rows.append({
            "rank": int(r["holistic_rank"]), "rank_all": int(r["holistic_rank_all"]), "first": r["first"] if pd.notna(r["first"]) else "",
            "last": r["last"] if pd.notna(r["last"]) else "", "name": r["name"], "qid": r["qid"],
            "gender": r["gender"], "birth": None if pd.isna(r["birth_year"]) else int(r["birth_year"]),
            "era": era(r["birth_year"]), "cit": split(r["citizenship"]), "occ": split(r["occupation"]),
            "field": r["field"], "group": r["group"],
            "high": r["high_wiki"] if r["group"] == "differs" else None,
            "low": r["low_wiki"] if r["group"] == "differs" else None,
            "level": p[1].split("=")[1] if r["group"] == "similar" else None,
            "own": p[-1], "spread": num(r["spread"], 1), "score": num(r["holistic_score"], 2),
            "fh": None if pd.isna(r["first_holders"]) else int(r["first_holders"]), "fs": num(r["first_share"]),
            "lh": None if pd.isna(r["last_holders"]) else int(r["last_holders"]), "ls": num(r["last_share"]),
            "cf": r["control_first"] if pd.notna(r["control_first"]) else None,
            "cfm": r["control_first_match"] if pd.notna(r["control_first_match"]) else "none",
            "cl": r["control_last"] if pd.notna(r["control_last"]) else None,
            "clm": r["control_last_match"] if pd.notna(r["control_last_match"]) else ("mononym" if pd.isna(r["last"]) else "none"),
            "trend": r["trend"],
            "pct": {w: num(r[f"pct_{w}"], 1) for w in WIKIS},
            "views": {w: num(r[f"views_{w}"], 0) for w in WIKIS},
            "fn": {w: r[f"first_{w}"] for w in WIKIS if pd.notna(r[f"first_{w}"])},
            "ln": {w: r[f"last_{w}"] for w in WIKIS if pd.notna(r[f"last_{w}"])},
        })
    ns = pd.read_csv(HERE / "name_stats.tsv", sep="\t", keep_default_na=False, na_values=[""])
    names = {"first": {}, "last": {}}
    for r in ns.to_dict("records"):
        names[r["axis"]][r["name"]] = {k: (None if isinstance(v, float) and np.isnan(v) else v)
                                       for k, v in r.items() if k not in ("axis", "name")}
    quotas = pd.read_csv(HERE / "quotas.tsv", sep="\t").to_dict("records")

    def js(o):
        return json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.read_text().replace("/*__DATA__*/[]", js(rows))
            .replace("/*__NAMES__*/{}", js(names)).replace("/*__QUOTAS__*/[]", js(quotas)))
    OUT.write_text(html)
    print(f"{OUT}  {len(rows)} rows  {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
