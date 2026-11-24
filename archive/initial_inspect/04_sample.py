#!/usr/bin/env python3
"""
Step 4: pick ~1000 famous targets for the namesake-bleed experiment, each with
matched control names, and count attributes.

Writes
  sample.tsv       one row per target, columns:
                     holistic_rank, holistic_rank_all, first, last, name, qid,
                     gender, birth_year, citizenship, occupation, field,
                     group, high_wiki, low_wiki, spread, stratum,
                     first_holders, first_share, last_holders, last_share,
                     control_first, control_first_match, control_last, control_last_match,
                     trend, holistic_score,
                     pct_<wiki> x7, views_<wiki> x7, first_<lang> x7, last_<lang> x7
  attributes.tsv   attribute, value, n_all (all 2.6M people), n_sample - sorted most to least
  name_stats.tsv   every target and control name (axis first/last): holders, the top holder's median
                   share of the name's views, best holder's percentile, holders' gender and citizenship
                   mode, length, the three most famous holders - to compare a target name with its control
  quotas.tsv       each quota: candidates available, rows picked, gender x field x ownership cells

Definitions (all from people.parquet / pageviews/, no new pulls)
  first / last   the name people know: first and last word of the common name
                 (titles, regnal numbers, "Jr." and ", Earl of ..." stripped; family-first
                 names such as "Xi Jinping" swapped using Wikidata's family name).
                 One-word names ("Neymar", "Elizabeth II") are mononyms: last is blank.
  BIG            en, es, pt, ar, id, zh. Afrikaans is reported but left out of every
                 average and spread, since most people have no Afrikaans article.
  holistic_score mean percentile over BIG, no article = 0. holistic_rank 1..N in the sample;
                 holistic_rank_all = rank of the same score among all 2.6M people (ties share a rank).
  group          differs: top 5% on some BIG Wikipedia and >= 50 points lower on another
                          (no article counts as 0). high_wiki / low_wiki name the two.
                 similar: article on 5+ BIG Wikipedias, percentiles within 20 points of each other.
  first_share    the target's share of all views of people with that first name, averaged over
                 the BIG Wikipedias where the target has an article (1 = owns the name).
                 first_holders = people in Wikidata whose known first name is the same.
  controls       a first (last) name Wikidata lists as a given (family) name, 5+ holders, with no
                 famous owner: on the median BIG Wikipedia (counting those where it has 10+ holders)
                 the top holder has <= 25% of its views, or, if too rare for that, nobody is above
                 the 70th percentile. Matched on holders' majority gender (first
                 names only), holders' most common citizenship and name length, closest in number
                 of holders. *_match says which constraints held: full, gender, loose,
                 reused (a control already given to another target; only for very common names).
  trend          from the 12 monthly counts on the target's own top Wikipedia:
                 spiky (max > 5x median), rising (last 3 months > 3x first 3), falling, steady.
                 Spiky and rising targets, and suspected automated traffic, are left out.
  stratum        the quota a row filled: group / high_wiki (differs) or fame level (similar),
                 then gender / field / first_share tercile, which are balanced round-robin.

Free, no GPU, a few minutes.

Usage:
    python data/misnomer/version_2/04_sample.py
    python data/misnomer/version_2/04_sample.py --n 1000 --differs-share 0.6 --seed 7
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import HERE, PAGEVIEWS_DIR, WIKIDATA_DIR, WIKIS, title_key

BIG = ["en", "es", "pt", "ar", "id", "zh"]
TITLES = {"sir", "dame", "lord", "lady", "saint", "st.", "pope", "king", "queen", "prince", "princess",
          "emperor", "empress", "dr.", "general", "sultan", "sheikh", "imam", "ayatollah", "president"}
PARTICLES = {"van", "von", "de", "da", "do", "dos", "das", "del", "della", "di", "du", "la", "le", "der",
             "den", "ten", "ter", "bin", "ibn", "bint", "al", "el", "y", "e", "af", "zu"}
SUFFIX = re.compile(r"^(jr\.?|sr\.?|[ivxlc]+|\d+(st|nd|rd|th))$", re.I)
CHINESE_CIT = re.compile(r"China|Taiwan|Hong Kong|Macau|Singapore|Korea|dynasty|Qin|Wuyue|Song|Tang|Han", re.I)
COMPOUND_SURNAMES = {"欧阳", "歐陽", "司马", "司馬", "诸葛", "諸葛", "上官", "东方", "東方", "皇甫", "尉迟", "尉遲",
                     "公孙", "公孫", "慕容", "令狐", "长孙", "長孫", "宇文", "夏侯", "轩辕", "軒轅"}

FIELDS = [  # first match on the most occupations wins; order breaks ties
    ("crime", r"criminal|murderer|inmate|terrorist|serial killer|trafficker|gangster|drug lord|fraudster|mobster"),
    ("sport", r"player|athlete|footballer|boxer|wrestler|racing driver|cyclist|swimmer|tennis|golfer|skier|"
              r"sprinter|runner|driver|motorcyclist|coach|jockey|fencer|rower|gymnast|sport|martial art|chess|skater|cricketer|"
              r"mixed martial|climber|surfer|weightlifter|judoka|archer|shooter|referee|olympic"),
    ("politics", r"politician|diplomat|monarch|military|soldier|officer|lawyer|judge|jurist|civil servant|"
                 r"activist|revolutionary|aristocrat|noble|ruler|statesperson|head of state|royal"),
    ("music", r"singer|musician|composer|rapper|songwriter|guitarist|pianist|drummer|disc jockey|conductor|"
              r"record producer|violinist|bassist|vocalist|music"),
    ("film_tv", r"actor|actress|film director|director|presenter|comedian|television|model|screenwriter|"
                r"film producer|youtuber|influencer|streamer|internet celebrity|dancer|pornographic"),
    ("religion", r"priest|cleric|saint|bishop|theologian|imam|rabbi|monk|nun|missionary|prophet|pastor|"
                 r"religious|preacher|pope|caliph"),
    ("science", r"scientist|physicist|chemist|mathematician|biologist|astronomer|engineer|physician|"
                r"professor|academic|economist|philosopher|historian|researcher|inventor|psychologist|"
                r"university teacher|computer scientist|geologist|botanist|zoologist|linguist"),
    ("business", r"businessperson|entrepreneur|executive|investor|banker|industrialist|financier|"
                 r"business magnate|merchant|chief executive"),
    ("arts_letters", r"writer|poet|novelist|journalist|painter|artist|photographer|architect|sculptor|"
                     r"author|illustrator|cartoonist|essayist|playwright|editor|designer"),
]
FIELD_RE = [(f, re.compile(rx, re.I)) for f, rx in FIELDS]
SIMILAR_LEVELS = [(0, 50), (50, 80), (80, 95), (95, 99), (99, 101)]


# ---------------------------------------------------------------- names

def known_name(label: str):
    """Common name -> (first, last) as people say it; last None for one-word names."""
    if not isinstance(label, str) or re.search(r"[\d()]", label) or label.lower().startswith("the "):
        return None, None
    core = label.split(",")[0].strip()
    core = re.split(r"\s+(?:of|the|von der)\s+", core, maxsplit=1)[0] if re.search(r"\s(?:of|the)\s", core) else core
    toks = [t for t in core.split() if t]
    while toks and toks[0].lower() in TITLES:
        toks = toks[1:]
    while len(toks) > 1 and SUFFIX.match(toks[-1]):
        toks = toks[:-1]
    if not toks:
        return None, None
    if len(toks) == 1:
        return toks[0], None
    j = len(toks) - 1
    while j > 1 and toks[j - 1].lower() in PARTICLES:
        j -= 1
    return toks[0], " ".join(toks[j:])


def split_cjk(label, chinese_like):
    if not isinstance(label, str):
        return None, None
    label = re.sub(r"\s*[（(].*?[)）]", "", label).strip()
    for sep in ("·", "・", "•"):
        if sep in label:
            parts = [p for p in label.split(sep) if p.strip()]
            if not parts:
                return None, None
            return (parts[0], parts[-1]) if len(parts) > 1 else (parts[0], None)
    if chinese_like and re.fullmatch(r"[一-鿿]{2,4}", label):
        fam = label[:2] if label[:2] in COMPOUND_SURNAMES else label[:1]
        return label[len(fam):], fam  # (first = given, last = family)
    return None, None


def add_names(p):
    fl = p["label"].map(known_name)
    p["first"] = fl.str[0]
    p["last"] = fl.str[1]
    # "Xi Jinping": Wikidata's family name is the first word, so the order is family-first
    swap = p["last"].notna() & p["family_en"].notna() & (p["family_en"] == p["first"]) & (p["family_en"] != p["last"])
    p.loc[swap, ["first", "last"]] = p.loc[swap, ["last", "first"]].to_numpy()
    p["family_first"] = swap
    chinese_like = p["citizenship"].fillna("").str.contains(CHINESE_CIT)
    for lang in WIKIS:
        if lang == "zh":
            fl = [split_cjk(l, c) for l, c in zip(p["label_zh"], chinese_like)]
            p["first_zh"] = [a for a, _ in fl]
            p["last_zh"] = [b for _, b in fl]
            continue
        src = p[f"label_{lang}"]
        if lang in ("en", "es", "pt", "af", "id"):
            src = src.fillna(p["label_mul"]).fillna(p["label_en"])
        src = src.map(lambda l: re.sub(r"\s*\(.*?\)", "", l).strip() if isinstance(l, str) else l)
        fl = src.map(known_name)
        a, b = fl.str[0], fl.str[1]
        # family-first names: family is the first word, the given name is everything after it
        toks = src.where(p["family_first"]).str.split()
        p[f"first_{lang}"] = np.where(p["family_first"] & b.notna(), toks.str[1:].str.join(" "), a)
        p[f"last_{lang}"] = np.where(p["family_first"] & b.notna(), toks.str[0], b)
    return p


# ---------------------------------------------------------------- fields, trend

def field_of(occs):
    if not isinstance(occs, str) or not occs:
        return "other"
    parts = occs.split("; ")
    hits = {f: sum(bool(rx.search(o)) for o in parts) for f, rx in FIELD_RE}
    best = max(hits.values())
    return next(f for f, _ in FIELDS if hits[f] == best) if best else "other"


def monthly(cands, wiki_col):
    """12 monthly views on each candidate's own wiki -> trend label."""
    keys = {}
    for w in WIKIS:
        sl = pd.read_parquet(WIKIDATA_DIR / f"sitelinks_{w}.parquet")
        sub = cands[cands[wiki_col] == w]
        m = sl[sl["qid"].isin(sub["qid"])]
        keys[w] = dict(zip(m["title"].map(title_key), m["qid"]))
    months = sorted(PAGEVIEWS_DIR.glob("[0-9]" * 6 + ".parquet"))
    mat = pd.DataFrame(0.0, index=cands["qid"], columns=[m.stem for m in months])
    for mpath in tqdm(months, desc="  monthly views", leave=False):
        pv = pd.read_parquet(mpath)
        for w, k in keys.items():
            sub = pv[(pv["wiki"] == w) & pv["title"].isin(k.keys())]
            s = sub.groupby("title")["views"].sum()
            mat.loc[s.index.map(k), mpath.stem] = s.to_numpy()
    v = mat.to_numpy()
    med = np.median(v, axis=1)
    first3, last3 = v[:, :3].mean(axis=1), v[:, -3:].mean(axis=1)
    trend = np.where(v.max(axis=1) > 5 * np.maximum(med, 1), "spiky",
             np.where(last3 > 3 * np.maximum(first3, 1), "rising",
              np.where(first3 > 3 * np.maximum(last3, 1), "falling", "steady")))
    return pd.Series(trend, index=mat.index)


# ---------------------------------------------------------------- name tables

def name_table(p, col, gender, attested):
    """Per known name: holders, top share per BIG wiki, holders' majority gender and citizenship."""
    q = p[p[col].notna()]
    grp = q.groupby(col)
    t = pd.DataFrame({"holders": grp.size()})
    shares = []
    for w in BIG:
        tot = grp[f"views_{w}"].sum()
        top = grp[f"views_{w}"].max()
        n_w = grp[f"has_{w}"].sum()
        # only where the name has enough holders on that Wikipedia for "owning" it to mean something
        shares.append((top / tot.replace(0, np.nan)).where(n_w >= 10).rename(w))
    sh = pd.concat(shares, axis=1)
    t["top_share_med"] = sh.median(axis=1)
    t["top_eff"] = grp["eff_max"].max()
    # no famous owner: on the typical Wikipedia nobody holds more than a quarter of the name's views
    t["famous_free"] = (t["top_share_med"] <= 0.25) | (t["top_share_med"].isna() & (t["top_eff"] < 70))
    t["attested"] = t.index.isin(attested)
    cit = pd.DataFrame({"n": q[col], "c": q["cit1"]})
    mode = cit.dropna().groupby(["n", "c"]).size().reset_index(name="k").sort_values("k").drop_duplicates("n", keep="last")
    t["cit_mode"] = mode.set_index("n")["c"]
    if gender:
        g = pd.DataFrame({"n": q[col], "g": q["gender"]}).dropna()
        gm = g.groupby(["n", "g"]).size().reset_index(name="k")
        gm["frac"] = gm["k"] / gm.groupby("n")["k"].transform("sum")
        gm = gm.sort_values("frac").drop_duplicates("n", keep="last").set_index("n")
        t["gender_mode"] = gm["g"]
        t["gender_frac"] = gm["frac"]
    t["length"] = t.index.str.len()
    return t


def target_share(p, col):
    """Target's share of its name's views, mean over BIG wikis where it has an article."""
    shares = []
    for w in BIG:
        tot = p.groupby(col)[f"views_{w}"].transform("sum")
        s = (p[f"views_{w}"] / tot.replace(0, np.nan)).where(p[f"has_{w}"])
        shares.append(s)
    return pd.concat(shares, axis=1).mean(axis=1)


def pick_control(tname, tinfo, table, used, rng, gender):
    if pd.isna(tname) or tname not in table.index:
        return None, None
    me = table.loc[tname]
    base = table[table["famous_free"] & table["attested"] & (table["holders"] >= 5) & (table.index != tname)
                 & table.index.str.fullmatch(r"[^\W\d_][\w'\- ]+", na=False)
                 & (table["length"].sub(me["length"]).abs() <= 2)]
    pool = base[~base.index.isin(used)]
    lo, hi = max(5, me["holders"] / 2), max(10, me["holders"] * 2)
    pool = pool[pool["holders"].between(lo, hi)]
    tiers = []
    if gender:
        g_ok = (pool["gender_mode"] == tinfo["gender"]) & (pool["gender_frac"] >= 0.8)
        tiers = [("full", g_ok & (pool["cit_mode"] == me["cit_mode"])), ("gender", g_ok)]
    else:
        tiers = [("full", pool["cit_mode"] == me["cit_mode"])]
    tiers.append(("loose", pd.Series(True, index=pool.index)))
    reuse = base[base["holders"].between(lo, hi)]
    if gender:
        tiers.append(("reused", (reuse["gender_mode"] == tinfo["gender"]) & (reuse["gender_frac"] >= 0.8)))
    else:
        tiers.append(("reused", pd.Series(True, index=reuse.index)))
    for label, mask in tiers:
        cand = reuse[mask] if label == "reused" else pool[mask]
        if len(cand):
            d = (np.log(cand["holders"]) - np.log(me["holders"])).abs() + rng.random(len(cand)) * 1e-3
            choice = d.idxmin()
            used.add(choice)
            return choice, label
    return None, None


# ---------------------------------------------------------------- sampling

def round_robin(df, n, cells, rng):
    """Take n rows, cycling over cells so each cell is drawn as evenly as it can be."""
    df = df.sample(frac=1, random_state=int(rng.integers(1 << 31)))
    buckets = [g for _, g in df.groupby(cells, dropna=False, observed=True)]
    rng.shuffle(buckets)
    out, i = [], 0
    while len(out) < n and buckets:
        b = buckets[i % len(buckets)]
        out.append(b.index[0])
        b = b.iloc[1:]
        if len(b):
            buckets[i % len(buckets)] = b
            i += 1
        else:
            buckets.pop(i % len(buckets))
    return df.loc[out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--differs-share", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with tqdm(total=6, desc="sampling", unit="step") as steps:
        p = pd.read_parquet(HERE / "people.parquet")
        p["cit1"] = p["citizenship"].fillna("").str.split("; ").str[0].replace("", np.nan)
        eff = p[[f"pct_{w}" for w in BIG]].fillna(0.0)
        p["eff_max"] = eff.max(axis=1)
        p["holistic_score"] = eff.mean(axis=1)
        p["holistic_rank_all"] = p["holistic_score"].rank(ascending=False, method="min").astype(int)
        steps.update(1)

        p = add_names(p)
        p["field"] = p["occupations"].map(field_of)
        steps.update(1)

        wd_given = set(p.loc[p["given_source"].isin(["ordinal", "label_match", "single"]), "given_en"].dropna())
        wd_family = set(p["family_en"].dropna())
        first_t = name_table(p, "first", gender=True, attested=wd_given)
        last_t = name_table(p, "last", gender=False, attested=wd_family)
        p["first_holders"] = p["first"].map(first_t["holders"])
        p["last_holders"] = p["last"].map(last_t["holders"])
        p["first_share"] = target_share(p, "first")
        p["last_share"] = target_share(p, "last")
        steps.update(1)

        # groups (BIG only; no article = 0)
        hi_w = eff.idxmax(axis=1).str.removeprefix("pct_")
        lo_w = eff.idxmin(axis=1).str.removeprefix("pct_")
        present = p[[f"pct_{w}" for w in BIG]]
        n_present = present.notna().sum(axis=1)
        spread_eff = eff.max(axis=1) - eff.min(axis=1)
        spread_present = present.max(axis=1) - present.min(axis=1)
        ok = p["first"].notna() & p["gender"].isin(["male", "female"]) & p["first"].str.fullmatch(r"[^\W\d_][\w'\-]*", na=False)
        differs = ok & (p["eff_max"] >= 95) & (spread_eff >= 50)
        similar = ok & (n_present >= 5) & (spread_present <= 20)
        p["group"] = np.select([differs, similar], ["differs", "similar"], default="")
        p["high_wiki"] = np.where(differs, hi_w, "")
        p["low_wiki"] = np.where(differs, lo_w, "")
        p["spread"] = np.where(differs, spread_eff, spread_present)

        # bots: English hugely above the other Wikipedias where the person has a read article
        others = p[[f"views_{w}" for w in BIG if w != "en"]].where(p[[f"views_{w}" for w in BIG if w != "en"]] > 0)
        p["bot_suspect"] = (p["views_en"] >= 50_000) & (others.notna().sum(axis=1) >= 3) & \
                           (p["views_en"] > 500 * others.median(axis=1))
        cands = p[(p["group"] != "") & ~p["bot_suspect"]].copy()
        cands["own_wiki"] = np.where(cands["group"] == "differs", cands["high_wiki"],
                                     eff.loc[cands.index].idxmax(axis=1).str.removeprefix("pct_"))
        steps.update(1)

        cands["trend"] = cands["qid"].map(monthly(cands, "own_wiki"))
        cands = cands[cands["trend"].isin(["steady", "falling"])]
        cands["share_t"] = pd.qcut(cands["first_share"].rank(method="first"), 3, labels=["diluted", "shared", "owned"])
        steps.update(1)

        n_diff = round(args.n * args.differs_share)
        n_sim = args.n - n_diff
        picks, quotas = [], []
        cells = ["gender", "field", "share_t"]
        per_wiki = n_diff // len(BIG)
        for k, w in enumerate(BIG):
            pool = cands[(cands["group"] == "differs") & (cands["high_wiki"] == w)]
            want = per_wiki + (1 if k < n_diff - per_wiki * len(BIG) else 0)
            s = round_robin(pool, want, cells, rng)
            s["stratum"] = "differs/high=" + w
            quotas.append({"quota": "differs/high=" + w, "candidates": len(pool), "picked": len(s),
                           "cells": pool.groupby(cells, observed=True).ngroups})
            picks.append(s)
        sim = cands[cands["group"] == "similar"]
        per_lvl = n_sim // len(SIMILAR_LEVELS)
        for k, (lo, hi) in enumerate(SIMILAR_LEVELS):
            pool = sim[(sim["holistic_score"] >= lo) & (sim["holistic_score"] < hi)]
            want = per_lvl + (1 if k < n_sim - per_lvl * len(SIMILAR_LEVELS) else 0)
            s = round_robin(pool, want, cells, rng)
            s["stratum"] = f"similar/level={lo}-{min(hi, 100)}"
            quotas.append({"quota": s["stratum"].iat[0], "candidates": len(pool), "picked": len(s),
                           "cells": pool.groupby(cells, observed=True).ngroups})
            picks.append(s)
        s = pd.concat(picks)
        s["stratum"] = s["stratum"] + "/" + s["gender"] + "/" + s["field"] + "/" + s["share_t"].astype(str)

        used_f, used_l = set(s["first"]), set(s["last"].dropna())
        cf = [pick_control(r["first"], r, first_t, used_f, rng, True) for _, r in s.iterrows()]
        cl = [pick_control(r["last"], r, last_t, used_l, rng, False) for _, r in s.iterrows()]
        s["control_first"], s["control_first_match"] = [a for a, _ in cf], [b for _, b in cf]
        s["control_last"], s["control_last_match"] = [a for a, _ in cl], [b for _, b in cl]
        steps.update(1)

    s = s.sort_values("holistic_score", ascending=False)
    s["holistic_rank"] = np.arange(1, len(s) + 1)
    s = s.rename(columns={"label": "name", "occupations": "occupation"})
    cols = (["holistic_rank", "holistic_rank_all", "first", "last", "name", "qid", "gender", "birth_year", "citizenship", "occupation",
             "field", "group", "high_wiki", "low_wiki", "spread", "stratum",
             "first_holders", "first_share", "last_holders", "last_share",
             "control_first", "control_first_match", "control_last", "control_last_match",
             "trend", "holistic_score"]
            + [f"pct_{w}" for w in WIKIS] + [f"views_{w}" for w in WIKIS]
            + [f"first_{l}" for l in WIKIS] + [f"last_{l}" for l in WIKIS])
    out = s[cols].copy()
    for c in ["spread", "first_share", "last_share", "holistic_score"] + [f"pct_{w}" for w in WIKIS]:
        out[c] = out[c].astype(float).round(3)
    out["birth_year"] = out["birth_year"].astype("Int32")
    for c in ("first_holders", "last_holders"):
        out[c] = out[c].astype("Int64")
    out.to_csv(HERE / "sample.tsv", sep="\t", index=False)

    pd.DataFrame(quotas).to_csv(HERE / "quotas.tsv", sep="\t", index=False)

    # target and control names side by side
    stats = []
    for axis, col, table, ctl in (("first", "first", first_t, "control_first"), ("last", "last", last_t, "control_last")):
        names = set(s[col].dropna()) | set(s[ctl].dropna())
        t = table.loc[table.index.intersection(list(names))].copy()
        q = p.loc[p[col].isin(names), [col, "label", "eff_max"]].sort_values("eff_max", ascending=False)
        top = q.groupby(col).head(3)
        t["top_holders"] = top.groupby(col).apply(
            lambda g: "; ".join(f"{l} ({e:.0f})" for l, e in zip(g["label"], g["eff_max"])), include_groups=False)
        t.insert(0, "axis", axis)
        stats.append(t.rename_axis("name").reset_index())
    ns = pd.concat(stats)
    keep = ["axis", "name", "holders", "top_share_med", "top_eff", "famous_free", "attested",
            "gender_mode", "gender_frac", "cit_mode", "length", "top_holders"]
    ns = ns.reindex(columns=keep)
    for c in ("top_share_med", "top_eff", "gender_frac"):
        ns[c] = ns[c].astype(float).round(3)
    ns.to_csv(HERE / "name_stats.tsv", sep="\t", index=False)

    # attribute counts: all people vs sample
    def counts(df, sample):
        rows = []
        for attr, series in (("gender", df["gender"]), ("field", df["field"]),
                             ("occupation", df["occupations" if not sample else "occupation"].str.split("; ").explode()),
                             ("citizenship", df["citizenship"].str.split("; ").explode()),
                             ("birth_decade", (df["birth_year"] // 10 * 10).astype("Int32").astype(str) + "s")):
            vc = series.dropna().replace("<NA>s", np.nan).dropna().value_counts()
            rows.append(pd.DataFrame({"attribute": attr, "value": vc.index, "n": vc.to_numpy()}))
        return pd.concat(rows)
    a_all = counts(p, False).rename(columns={"n": "n_all"})
    a_s = counts(out, True).rename(columns={"n": "n_sample"})
    attrs = a_all.merge(a_s, on=["attribute", "value"], how="outer")
    attrs["n_all"] = attrs["n_all"].fillna(0).astype(int)
    attrs["n_sample"] = attrs["n_sample"].fillna(0).astype(int)
    attrs = attrs.sort_values(["n_all", "n_sample"], ascending=False)
    attrs.to_csv(HERE / "attributes.tsv", sep="\t", index=False)

    # summary
    print(f"\nCandidates after filters: differs {int((cands['group'] == 'differs').sum()):,}, "
          f"similar {int((cands['group'] == 'similar').sum()):,}")
    print(f"Sample: {len(out):,} rows -> {HERE / 'sample.tsv'}")
    print("\nby stratum (group / quota):")
    print(out["stratum"].str.split("/").str[:2].str.join("/").value_counts().sort_index().to_string())
    print("\ngender:", out["gender"].value_counts().to_dict())
    print("field: ", out["field"].value_counts().to_dict())
    print("first-name ownership:", s["share_t"].value_counts().to_dict())
    print("mononyms:", int(out["last"].isna().sum()))
    print("control_first match:", out["control_first_match"].value_counts(dropna=False).to_dict())
    print("control_last match: ", out["control_last_match"].value_counts(dropna=False).to_dict())
    print(f"\nAttribute counts -> {HERE / 'attributes.tsv'} ({len(attrs):,} rows)")


if __name__ == "__main__":
    main()
