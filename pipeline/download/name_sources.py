#!/usr/bin/env python3
"""
Name sources for invented (null / B7) names: aggregate the SSA baby-name files for 1960-2020 into
one table, and read the 1990 Census surname list. Both are US government works (public domain).

Inputs (added by the user to source_data/census/ on 2026-11-22):
  names.zip                  SSA national baby names (yobYYYY.txt: name,sex,count; names given to
                             >= 5 babies of that sex in that year)
  surnames_1990_census.txt   Census 1990 surnames (dist.all.last): fixed-width name, frequency %,
                             cumulative frequency %, rank

Writes to source_data/census/:
  ssa_first_names_1960_2020.tsv   one row per (name, sex): births 1960-2020, years present, peak
                                  year and its births, first and last year present
  census_1990_surnames.tsv        name, pct (share of the 1990 population), cum_pct, rank
  name_sources_manifest.json      input checksums, year range, row counts

    python pipeline/07_name_sources.py           # --keep-zip to keep names.zip
"""

from __future__ import annotations

import sys
import argparse
import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # common.py, paths.py
from paths import CENSUS_DIR

SRC = CENSUS_DIR


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first-year", type=int, default=1960)
    ap.add_argument("--last-year", type=int, default=2020)
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()
    man = {"script": Path(__file__).name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "years": [a.first_year, a.last_year], "inputs": {}}

    zp = SRC / "names.zip"
    if zp.exists():
        man["inputs"]["names.zip"] = {"sha256": sha256(zp), "bytes": zp.stat().st_size,
                                      "source": "https://www.ssa.gov/oact/babynames/names.zip (downloaded by the user)"}
        frames, years = [], []
        with zipfile.ZipFile(zp) as z:
            for n in sorted(z.namelist()):
                m = re.fullmatch(r"yob(\d{4})\.txt", n)
                if m and a.first_year <= int(m.group(1)) <= a.last_year:
                    y = int(m.group(1))
                    d = pd.read_csv(io.BytesIO(z.read(n)), header=None, names=["name", "sex", "births"],
                                    dtype={"name": str, "sex": str, "births": int}, keep_default_na=False)
                    frames.append(d.assign(year=y))
                    years.append(y)
            man["inputs"]["names.zip"]["year_files_in_zip"] = sum(bool(re.fullmatch(r"yob\d{4}\.txt", n)) for n in z.namelist())
        assert years == list(range(a.first_year, a.last_year + 1)), f"missing years: {sorted(set(range(a.first_year, a.last_year + 1)) - set(years))}"
        d = pd.concat(frames)
        peak = d.sort_values("births", ascending=False).drop_duplicates(["name", "sex"]).set_index(["name", "sex"])
        g = d.groupby(["name", "sex"]).agg(births=("births", "sum"), years_present=("year", "nunique"),
                                           first_year=("year", "min"), last_year=("year", "max"))
        g["peak_year"], g["peak_births"] = peak.year.reindex(g.index), peak.births.reindex(g.index)
        g = g.reset_index().sort_values(["births", "name"], ascending=[False, True])
        g.to_csv(SRC / "ssa_first_names_1960_2020.tsv", sep="\t", index=False)
        man["ssa"] = {"rows_name_sex": len(g), "distinct_names": int(g.name.nunique()),
                      "both_sexes": int(g.name.duplicated().sum()), "births_total": int(g.births.sum()),
                      "by_sex": g.groupby("sex").agg(names=("name", "size"), births=("births", "sum")).astype(int).to_dict("index")}
        if not a.keep_zip:
            zp.unlink()
            man["inputs"]["names.zip"]["deleted_after_aggregation"] = True
    elif (SRC / "ssa_first_names_1960_2020.tsv").exists():
        print("names.zip already aggregated and removed; keeping ssa_first_names_1960_2020.tsv")

    sp = SRC / "surnames_1990_census.txt"
    rows = [ln.split() for ln in sp.read_text().splitlines() if ln.strip()]
    s = pd.DataFrame(rows, columns=["name", "pct", "cum_pct", "rank"])
    s["name"] = s.name.str.title()
    s[["pct", "cum_pct"]] = s[["pct", "cum_pct"]].astype(float)
    s["rank"] = s["rank"].astype(int)
    s.to_csv(SRC / "census_1990_surnames.tsv", sep="\t", index=False)
    man["inputs"]["surnames_1990_census.txt"] = {"sha256": sha256(sp), "bytes": sp.stat().st_size,
                                                 "source": "https://www2.census.gov/topics/genealogy/1990surnames/dist.all.last (downloaded by the user)"}
    man["census_1990"] = {"rows": len(s), "distinct_names": int(s.name.nunique()), "max_rank": int(s["rank"].max()),
                          "cum_pct_covered": float(s.cum_pct.max()), "rows_pct_rounding_to_zero": int((s.pct == 0).sum())}
    old = json.loads((SRC / "name_sources_manifest.json").read_text()) if (SRC / "name_sources_manifest.json").exists() else {}
    if "ssa" not in man and "ssa" in old:
        man["ssa"], man["inputs"]["names.zip"] = old["ssa"], old["inputs"].get("names.zip")
    (SRC / "name_sources_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("ssa", "census_1990") if k in man}, indent=2))


if __name__ == "__main__":
    main()
