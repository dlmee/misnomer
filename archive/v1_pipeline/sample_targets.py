#!/usr/bin/env python3
"""
Sample English B1 targets evenly over roles instead of uniformly.

Pool      English B1 (>= 99.9th percentile of English views), eligible as in 04_graph.py at B1: two-part
          known name, usable first name, not spiky, rising or a bot suspect (at B1 the clear-name rule
          always holds).
Clean     English Wikidata short description minus parentheses, dates, centuries, "born ...", and leading
          nationality words (found from the data). Empty after cleaning -> first 3 occupation labels.
Cluster   bge-base embeddings of the cleaned role, k-means, k clusters.
Draw      clusters in random order; from each, one person for test then one for dev, at random among its
          members. No two people drawn share a first or last name.

Writes to --out-dir: pool.tsv, clusters.tsv, draw.tsv, report.txt (each with --tag appended).
English descriptions are cached in generated_data/sample_targets/descriptions_en.tsv whatever --out-dir is.

Usage:
    .venv/bin/python pipeline/sample_targets.py --out-dir generated_data/sample_targets --k 75 --seed 7 [--neutral]
"""
from __future__ import annotations

import argparse, importlib.util, io, json, re, sys, time, urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from common import USER_AGENT

OUT = ROOT / "generated_data" / "sample_targets"
QLEVER = "https://qlever.dev/api/wikidata"
EMBED_URL = "http://172.17.96.1:1234/v1/embeddings"
EMBED_MODEL = "text-embedding-bge-base-en-v1.5"

spec = importlib.util.spec_from_file_location("graph04", ROOT / "pipeline" / "04_graph.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def pool():
    p = g.load_people()
    g.add_trends(p)
    wk = g.Wiki(p, "en")
    keep = (p["bucket_en"] == 1) & p["first_ok"] & ~p["mononym"] & p["lk"].notna() & ~wk.excluded
    q = p.loc[keep, ["qid", "label", "first", "last", "fk", "lk", "gender", "birth_year", "occupations", "field",
                     "views_en", "pct_en"]].copy()
    return q.reset_index(drop=True), int((p["bucket_en"] == 1).sum())


def descriptions(qids):
    cache = OUT / "descriptions_en.tsv"
    have = pd.read_csv(cache, sep="\t", dtype=str, keep_default_na=False) if cache.exists() else \
        pd.DataFrame(columns=["qid", "description"])
    todo = sorted(set(qids) - set(have.qid))
    rows = []
    for i in range(0, len(todo), 200):
        vals = " ".join(f"wd:{q}" for q in todo[i:i + 200])
        query = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX schema: <http://schema.org/> "
                 f'SELECT ?item ?d WHERE {{ VALUES ?item {{ {vals} }} ?item schema:description ?d FILTER(LANG(?d)="en") }}')
        for attempt in range(8):
            r = requests.post(QLEVER, data={"query": query},
                              headers={"Accept": "text/tab-separated-values", "User-Agent": USER_AGENT}, timeout=120)
            if r.status_code != 429:
                break
            time.sleep(int(r.headers.get("Retry-After", 0) or 0) or 10 * 2 ** min(attempt, 4))
        r.raise_for_status()
        t = pd.read_csv(io.StringIO(r.content.decode("utf-8")), sep="\t", dtype=str, keep_default_na=False)
        for item, d in zip(t.iloc[:, 0], t.iloc[:, 1]):
            rows.append((item.strip("<>").rsplit("/", 1)[-1], re.sub(r'^"|"?@en$', "", d)))
        time.sleep(3)
    # qids with no English description are cached as "" so they are not asked for again
    got = {q for q, _ in rows}
    rows += [(q, "") for q in todo if q not in got]
    d = pd.concat([have, pd.DataFrame(rows, columns=["qid", "description"])]).drop_duplicates("qid")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(cache, sep="\t", index=False)
    return dict(zip(d.qid, d.description))


DATES = re.compile(r"\([^)]*\)|\b(born|died|b\.|d\.)\b.*$|\b\d{1,4}(st|nd|rd|th)?(s|–\d{2,4}|-\d{2,4})?\b|"
                   r"\b(\d+(st|nd|rd|th)|twenty-first|twentieth|nineteenth)[- ]century\b|\b(BC|BCE|AD|CE)\b", re.I)
KEEP_CAPS = {"Pope", "King", "Queen", "Prince", "Princess", "Emperor", "Empress", "President", "Prime", "Roman",
             "Catholic", "Christian", "Islamic", "Jewish", "Buddhist", "Hindu", "Muslim", "Orthodox", "Protestant",
             "YouTuber", "Twitch", "TikTok", "Instagram", "Internet", "NBA", "NFL", "WWE", "UFC", "MMA", "Formula", "One",
             "First", "Lady", "Saint", "Holy", "Sultan", "Shah", "Pharaoh", "Tsar", "Caliph", "Supreme", "Leader",
             "US", "U.S.", "Minister", "Secretary", "Vice", "Nazi", "SS", "Founding", "Father", "Fathers", "Chief",
             "CEO", "General", "Marshal", "Monarch", "Business"}


def demonyms(descs, min_count=3):
    """Capitalised words opening descriptions before a lowercase word: nationality candidates."""
    c = Counter()
    for d in descs:
        m = re.match(r"((?:[A-Z][\w'’]*(?:-[A-Z]?[\w'’]*)*\s+)+)[a-z]", d)
        if m:
            for w in re.split(r"[\s-]+", m[1].strip()):
                c[w] += 1
    suffix = re.compile(r"[A-Z][a-z]+(an|ian|ese|ish|ic|ch|i|ss)")   # Lebanese, Ukrainian, Thai, Swiss
    return {w for w, n in c.items() if (n >= min_count or suffix.fullmatch(w)) and w not in KEEP_CAPS}


def clean(d, dem):
    s = DATES.sub(" ", d or "")
    toks = s.replace(",", " , ").split()
    while toks and all(w in dem or w.lower() in {"born", "and", "of", "descent", "origin"}
                       for w in toks[0].split("-") if w):
        toks = toks[1:]
    s = " ".join(toks).replace(" , ", ", ")
    s = re.sub(r"\b(from|since|in|between)(\s+(to|and))?\s*$|\bfrom\s+to\b|\b(from|between)\s+(and|to)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip(" ,;-–")


NEUTRAL = [(r"\bactress(es)?\b", "actor"), (r"\bcomedienne\b", "comedian"), (r"\bsongstress\b", "singer"),
           (r"\bwaitress\b", "waiter"), (r"\bheiress\b", "heir"), (r"\bhostess\b", "host"),
           (r"\b(business|sports|chair|spokes|congress|council|anchor|camera|police|fire)(wo)?m[ae]n\b", r"\1person"),
           (r"\bstunt(wo)?man\b", "stunt performer")]


def neutralise(s):
    for pat, rep in NEUTRAL:
        s = re.sub(pat, rep, s, flags=re.I)
    return s


def embed(texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        body = json.dumps({"model": EMBED_MODEL, "input": texts[i:i + batch]}).encode()
        req = urllib.request.Request(EMBED_URL, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out += [e["embedding"] for e in sorted(json.load(r)["data"], key=lambda e: e["index"])]
    E = np.array(out, dtype=np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=75, help="clusters (one test + one dev drawn from each)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--neutral", action="store_true", help="map gendered role words to neutral ones before embedding")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)

    P, n_b1 = pool()
    P["description"] = P.qid.map(descriptions(P.qid.tolist())).fillna("")
    dem = demonyms(P.description)
    P["role"] = [clean(d, dem) for d in P.description]
    P["role_source"] = np.where(P.role != "", "description", "occupations")
    P["role"] = P.role.where(P.role != "", P.occupations.fillna("").str.split("; ").str[:3].str.join(", "))
    P = P[P.role != ""].reset_index(drop=True)

    P["role_embedded"] = [neutralise(r) for r in P.role] if a.neutral else P.role
    P["cluster"] = KMeans(a.k, n_init=10, random_state=a.seed).fit(embed(P.role_embedded.tolist())).labels_

    used_f, used_l, taken, draw = set(), set(), set(), []
    for c in rng.permutation(a.k):
        for split in ("test", "dev"):
            m = P[(P.cluster == c) & ~P.fk.isin(used_f) & ~P.lk.isin(used_l) & ~P.qid.isin(taken)]
            if len(m):
                r = m.iloc[rng.integers(len(m))]
                draw.append((r.qid, split)); taken.add(r.qid); used_f.add(r.fk); used_l.add(r.lk)
    D = pd.DataFrame(draw, columns=["qid", "split"]).merge(P, on="qid")

    C = []
    for c, grp in P.groupby("cluster"):
        C.append({"cluster": c, "size": len(grp),
                  "top_roles": "; ".join(f"{r} ({n})" for r, n in Counter(grp.role_embedded).most_common(4)),
                  "fields": ", ".join(f"{f} {n}" for f, n in grp.field.value_counts().head(3).items()),
                  "test": "; ".join(D[(D.cluster == c) & (D.split == "test")].label),
                  "dev": "; ".join(D[(D.cluster == c) & (D.split == "dev")].label)})
    C = pd.DataFrame(C).sort_values("size", ascending=False)

    mix = lambda x: (x.field.value_counts(normalize=True) * 100).round(1)
    M = pd.DataFrame({"pool=uniform %": mix(P), "drawn %": mix(D), "test %": mix(D[D.split == "test"]),
                      "dev %": mix(D[D.split == "dev"])}).fillna(0).sort_values("pool=uniform %", ascending=False)
    gmix = lambda x: (x.gender.value_counts(normalize=True) * 100).round(1)

    P.drop(columns=["fk", "lk"]).to_csv(out / f"pool{a.tag}.tsv", sep="\t", index=False)
    C.to_csv(out / f"clusters{a.tag}.tsv", sep="\t", index=False)
    D[["split", "cluster", "qid", "label", "gender", "birth_year", "field", "role", "description", "views_en"]].to_csv(
        out / f"draw{a.tag}.tsv", sep="\t", index=False)
    rep = [f"English B1 {n_b1}; eligible {len(P)}; k = {a.k}; drawn {len(D)} "
           f"(test {(D.split == 'test').sum()}, dev {(D.split == 'dev').sum()}); seed {a.seed}; neutral roles {a.neutral}",
           f"role from description {(P.role_source == 'description').mean():.1%}, else from occupations",
           f"nationality words stripped ({len(dem)}): {' '.join(sorted(dem))}", "",
           "Field mix (%): pool = what uniform sampling gives on average", M.to_string(), "",
           "Gender (%):", pd.DataFrame({"pool": gmix(P), "drawn": gmix(D)}).fillna(0).to_string(), "",
           "Clusters, largest first:"]
    for r in C.itertuples():
        rep.append(f"{r.cluster:3} n={r.size:<4} {r.top_roles[:110]}\n      fields: {r.fields} | test: {r.test} | dev: {r.dev}")
    (out / f"report{a.tag}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep[:3] + rep[4:6 + len(M)]))


if __name__ == "__main__":
    main()
