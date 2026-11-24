#!/usr/bin/env python3
"""
Step 4: sample targets by fame bucket on a home Wikipedia, then give each target an entourage
of real namesakes in its own and every lower bucket. Implements true_methodology.md sections 3-5;
that file is the specification, this script is the only place the rules run.

Writes (in generated_data/graph/)
  nodes.tsv, edges.tsv, slots.tsv, targets.tsv                     two-part-name targets
  mononym_nodes.tsv, mononym_edges.tsv, mononym_slots.tsv, mononym_targets.tsv
  run_manifest.json                                                arguments, seed, hashes, counts

Free, no GPU, no network. A few minutes (most of it reading the 12 months of pageviews).

    python pipeline/04_graph.py
    python pipeline/04_graph.py --n 200 --m 40 --min-per-wiki 6 --alloc articles --seed 7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import (BIG, BUCKET_NAMES, FIRST_OK, WIKIS, add_names, bucket_of, field_of,
                    title_key)
from paths import DOCS_DIR, GRAPH_DIR, PAGEVIEWS_DIR, PEOPLE_DIR, PIPELINE_DIR

BOTTOM = 6  # lowest real bucket; below it are hypothetical names (methodology section 6, later)


# ---------------------------------------------------------------- inputs

def load_people():
    cols = (["qid", "label", "label_mul", "family_en", "citizenship", "gender", "occupations", "birth_year"]
            + [f"label_{w}" for w in WIKIS]
            + [f"{a}_{w}" for w in WIKIS for a in ("title", "views", "pct", "has")])
    p = pd.read_parquet(PEOPLE_DIR / "people.parquet", columns=cols).reset_index(drop=True)
    eff = p[[f"pct_{w}" for w in BIG]].fillna(0.0)
    p["holistic_score"] = eff.mean(axis=1)
    p["holistic_rank_all"] = p["holistic_score"].rank(ascending=False, method="min").astype(int)
    for w in WIKIS:
        p[f"bucket_{w}"] = bucket_of(p[f"pct_{w}"], p[f"has_{w}"])
    p = add_names(p)
    p["field"] = p["occupations"].map(field_of)
    p["fk"] = p["first"].str.casefold()
    p["lk"] = p["last"].str.casefold()
    p["mononym"] = p["first"].notna() & p["last"].isna()
    p["first_ok"] = p["first"].str.fullmatch(FIRST_OK, na=False)
    # automated-traffic suspects: English far above the other Wikipedias where the article is read
    others = p[[f"views_{w}" for w in BIG if w != "en"]]
    others = others.where(others > 0)
    p["bot_suspect"] = ((p["views_en"] >= 50_000) & (others.notna().sum(axis=1) >= 3)
                        & (p["views_en"] > 500 * others.median(axis=1)))
    return p


def add_trends(p):
    """trend_<w> from the 12 monthly counts on each BIG Wikipedia: spiky, rising, falling, steady."""
    months = sorted(PAGEVIEWS_DIR.glob("[0-9]" * 6 + ".parquet"))
    pos, mats, rows_of = {}, {}, {}
    for w in BIG:
        t = p.loc[p[f"has_{w}"], f"title_{w}"].map(title_key)
        t = t[~t.duplicated(keep=False)]
        pos[w] = pd.Series(np.arange(len(t)), index=t.to_numpy())   # title -> row in this wiki's matrix
        rows_of[w] = t.index.to_numpy()                              # matrix row -> person
        mats[w] = np.zeros((len(t), len(months)), dtype=np.float32)
    for m, path in enumerate(tqdm(months, desc="monthly views", unit="month")):
        pv = pd.read_parquet(path)
        for w in BIG:
            sub = pv[pv["wiki"] == w]
            s = sub.groupby("title")["views"].sum()
            rows = pos[w].reindex(s.index)
            ok = rows.notna().to_numpy()
            mats[w][rows[ok].astype(int).to_numpy(), m] = s.to_numpy()[ok]
    for w in BIG:
        v = mats[w]
        med = np.median(v, axis=1)
        first3, last3 = v[:, :3].mean(axis=1), v[:, -3:].mean(axis=1)
        tr = np.where(v.max(axis=1) > 5 * np.maximum(med, 1), "spiky",
             np.where(last3 > 3 * np.maximum(first3, 1), "rising",
              np.where(first3 > 3 * np.maximum(last3, 1), "falling", "steady")))
        col = np.full(len(p), "", dtype=object)
        col[rows_of[w]] = tr
        p[f"trend_{w}"] = col
    return len(months)


# ---------------------------------------------------------------- allocation

def allocate(p, n, min_per, measure, flag="--n"):
    """Targets per BIG Wikipedia: min_per each, the rest in proportion to size (largest remainder)."""
    if n == 0:
        min_per = 0
    elif min_per * len(BIG) > n:
        raise SystemExit(f"{flag} {n} is smaller than --min-per-wiki {min_per} x {len(BIG)} Wikipedias")
    size = pd.Series({w: float(p[f"has_{w}"].sum() if measure == "articles" else p[f"views_{w}"].sum())
                      for w in BIG})
    share = size / size.sum()
    rest = n - min_per * len(BIG)
    raw = share * rest
    alloc = np.floor(raw).astype(int)
    for w in (raw - alloc).sort_values(ascending=False).index[: rest - alloc.sum()]:
        alloc[w] += 1
    alloc += min_per
    return pd.DataFrame({"size": size.astype(int), "share": share.round(4), "targets": alloc})


# ---------------------------------------------------------------- one Wikipedia's view of the names

class Wiki:
    """People with an article on w, name groups, and each name's best (highest) bucket on w."""

    def __init__(self, p, w):
        self.w = w
        q = p[p[f"has_{w}"] & p["fk"].notna()]
        self.bucket = p[f"bucket_{w}"]
        self.best_first = q.groupby("fk")[f"bucket_{w}"].min()
        self.best_last = q[q["lk"].notna()].groupby("lk")[f"bucket_{w}"].min()
        self.by_first = q.groupby("fk").indices
        self.by_last = q[q["lk"].notna()].groupby("lk").indices
        self.idx_first = q.index.to_numpy()
        self.idx_last = q[q["lk"].notna()].index.to_numpy()
        # the two most-viewed holders of each name on w (two, so a member is never its own blocker)
        srt = q.sort_values(f"views_{w}", ascending=False)   # views, not pct: many tie at 100
        self.top_first, self.top_last = defaultdict(list), defaultdict(list)
        h = srt.groupby("fk").head(2)
        for k, i in zip(h["fk"], h.index):
            self.top_first[k].append(i)
        h = srt[srt["lk"].notna()].groupby("lk").head(2)
        for k, i in zip(h["lk"], h.index):
            self.top_last[k].append(i)
        trend = p[f"trend_{w}"]
        self.recent = trend.isin(["spiky", "rising"])
        self.excluded = self.recent | (p["bot_suspect"] if w == "en" else False)

    def holders(self, axis, key):
        if axis == "first":
            ix = self.by_first.get(key)
            return self.idx_first[ix] if ix is not None else np.array([], dtype=int)
        ix = self.by_last.get(key)
        return self.idx_last[ix] if ix is not None else np.array([], dtype=int)

    def clear(self, axis, key, k):
        """No holder of this name sits in a bucket above k on w."""
        best = (self.best_first if axis == "first" else self.best_last).get(key)
        return best is None or best >= k

    def top_other(self, axis, key, me):
        """Most famous holder of this name on w other than `me`, or None."""
        top = (self.top_first if axis == "first" else self.top_last).get(key, [])
        return next((i for i in top if i != me), None)


def draw_target(p, wk, k, taken, rng, mono):
    """A target in bucket k on wk.w who is the most famous holder of both names; else last name only.
    Two-part names and mononyms are drawn from separate pools (mono picks which); mononyms have no fallback."""
    w = wk.w
    pool = p.index[(p[f"bucket_{w}"] == k) & p["first_ok"] & (p["mononym"] == mono) & ~wk.excluded
                   & ~p.index.isin(taken)]
    sub = p.loc[pool, ["fk", "lk"]]
    first_clear = sub["fk"].map(wk.best_first) >= k
    if mono:
        full = sub.index[first_clear]
        return (int(rng.choice(full)), "", len(full)) if len(full) else (None, "none", 0)
    last_clear = sub["lk"].map(wk.best_last) >= k
    full = sub.index[first_clear & last_clear]
    if len(full):
        return int(rng.choice(full)), "", len(full)
    relaxed = sub.index[last_clear & sub["lk"].notna()]
    if len(relaxed):
        return int(rng.choice(relaxed)), "last_only", len(relaxed)
    return None, "none", 0


def fill_slot(p, wk, t, axis, j, rng):
    """One entourage slot: a holder of t's name on `axis` in bucket j, drawn uniformly.
    The member's other name is not filtered on; who else holds it, and how far above, is recorded."""
    key = p.at[t, "fk" if axis == "first" else "lk"]
    other = "last" if axis == "first" else "first"
    h = wk.holders(axis, key)
    h = h[(wk.bucket.to_numpy()[h] == j) & (h != t)]
    n_bucket = len(h)
    stages = []
    h = h[~((p["fk"].to_numpy()[h] == p.at[t, "fk"]) & (p["lk"].to_numpy()[h] == p.at[t, "lk"]))]
    stages.append(("only_full_name_twins", len(h)))
    h = h[p["lk"].notna().to_numpy()[h] & p["first_ok"].to_numpy()[h]]
    stages.append(("only_mononyms_or_unusable_names", len(h)))
    h = h[~wk.excluded.to_numpy()[h]]
    stages.append(("recent_or_bot", len(h)))
    blank = {"other_name": "", "other_top_qid": "", "other_top_name": "", "other_top_bucket": None,
             "other_blocked": None, "other_gap": None}
    if n_bucket == 0:
        return None, "no_holder_in_bucket", 0, 0, 0, blank
    for reason, left in stages:
        if left == 0:
            return None, reason, n_bucket, 0, 0, blank
    okeys = p["lk" if other == "last" else "fk"].to_numpy()[h]
    n_clear = int(sum(wk.clear(other, o, j) for o in okeys))
    m = int(rng.choice(h))
    okey = p.at[m, "lk" if other == "last" else "fk"]
    top = wk.top_other(other, okey, m)
    tb = int(wk.bucket.at[top]) if top is not None else None
    info = {"other_name": p.at[m, other],
            "other_top_qid": p.at[top, "qid"] if top is not None else "",
            "other_top_name": p.at[top, "label"] if top is not None else "",
            "other_top_bucket": tb,
            "other_blocked": bool(tb is not None and tb < j),     # someone more famous holds the other name
            "other_gap": (j - tb) if tb is not None else None}    # buckets between them; > 0 means above
    return m, "", n_bucket, len(h), n_clear, info


# ---------------------------------------------------------------- outputs

def node_table(p, idx, roles):
    cols = (["qid", "first", "last", "label", "gender", "birth_year", "citizenship", "occupations", "field",
             "holistic_score", "holistic_rank_all"]
            + [f"{a}_{w}" for w in WIKIS for a in ("bucket", "pct", "views")]
            + [f"trend_{w}" for w in BIG]
            + [f"first_{l}" for l in WIKIS] + [f"last_{l}" for l in WIKIS])
    n = p.loc[sorted(idx), cols].rename(columns={"label": "name", "occupations": "occupation"}).copy()
    n.insert(1, "roles", ["; ".join(roles[i]) for i in n.index])
    n["birth_year"] = n["birth_year"].astype("Int32")
    for c in ["holistic_score"] + [f"pct_{w}" for w in WIKIS]:
        n[c] = n[c].astype(float).round(3)
    return n.sort_values("holistic_rank_all")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="targets with two-part names (default 200)")
    ap.add_argument("--m", type=int, default=40, help="mononym targets, drawn separately (default 40; 0 = none)")
    ap.add_argument("--min-per-wiki", type=int, default=6, help="floor of targets per BIG Wikipedia (default 6)")
    ap.add_argument("--alloc", choices=["articles", "views"], default="articles",
                    help="size measure for sharing targets out: person articles, or total person views")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    with tqdm(total=3, desc="loading", unit="step") as bar:
        p = load_people(); bar.update(1)
        n_months = add_trends(p); bar.update(1)
        wikis = {w: Wiki(p, w) for w in BIG}; bar.update(1)

    alloc = allocate(p, args.n, args.min_per_wiki, args.alloc, "--n")
    alloc_m = allocate(p, args.m, args.min_per_wiki, args.alloc, "--m")
    alloc["mononym_targets"] = alloc_m["targets"]
    print("\nAllocation:\n" + alloc.to_string())

    taken, targets, edges, slots = set(), [], [], []
    roles = defaultdict(list)
    unfilled_draws = []
    total = int(alloc["targets"].sum() + alloc["mononym_targets"].sum())
    draws = [(w, mono_draw, d) for mono_draw, col in ((False, "targets"), (True, "mononym_targets"))
             for w in BIG for d in range(int(alloc.at[w, col]))]
    with tqdm(total=total, desc="targets + entourages", unit="target") as bar:
        for w, mono_draw, d in draws:
                wk = wikis[w]
                k = d % BOTTOM + 1                      # cycle B1..B6 from the top
                t, fallback, n_elig = draw_target(p, wk, k, taken, rng, mono_draw)
                bar.update(1)
                if t is None:
                    unfilled_draws.append({"wiki": w, "bucket": k, "mononym": mono_draw})
                    continue
                taken.add(t)
                mono = mono_draw
                targets.append({"qid": p.at[t, "qid"], "name": p.at[t, "label"], "first": p.at[t, "first"],
                                "last": p.at[t, "last"], "home_wiki": w, "bucket": k,
                                "bucket_name": BUCKET_NAMES[k], "fallback": fallback,
                                "eligible_candidates": n_elig, "mononym": mono, "_i": t})
                roles[t].append(f"target:{w}:B{k}" + (":last_only" if fallback else ""))
                for axis in (["first"] if mono else ["first", "last"]):
                    shared = p.at[t, axis]
                    for j in range(k, BOTTOM + 1):
                        m, reason, n_bucket, n_ok, n_clear, info = fill_slot(p, wk, t, axis, j, rng)
                        slots.append({"target_qid": p.at[t, "qid"], "target_name": p.at[t, "label"],
                                      "home_wiki": w, "target_bucket": k, "axis": axis, "shared_name": shared,
                                      "bucket": j, "filled": m is not None,
                                      "member_qid": p.at[m, "qid"] if m is not None else "",
                                      "member_name": p.at[m, "label"] if m is not None else "",
                                      "reason": reason, "holders_in_bucket": n_bucket, "eligible": n_ok,
                                      "eligible_other_clear": n_clear, **info, "mononym": mono})
                        if m is None:
                            continue
                        edges.append({"target_qid": p.at[t, "qid"], "target_name": p.at[t, "label"],
                                      "member_qid": p.at[m, "qid"], "member_name": p.at[m, "label"],
                                      "axis": axis, "shared_name": shared, "home_wiki": w,
                                      "target_bucket": k, "member_bucket": j, "gap": j - k, **info, "mononym": mono,
                                      "_t": t, "_m": m})
                        roles[m].append(f"member:{w}:B{j}:{axis}<-{p.at[t, 'qid']}")

    # write: two-part names and mononyms separately
    T, E, S = pd.DataFrame(targets), pd.DataFrame(edges), pd.DataFrame(slots)
    out = {}
    for prefix, mono in (("", False), ("mononym_", True)):
        t_ = T[T["mononym"] == mono]
        e_ = E[E["mononym"] == mono] if len(E) else E
        s_ = S[S["mononym"] == mono]
        idx = set(t_["_i"]) | (set(e_["_m"]) if len(e_) else set())
        node_table(p, idx, roles).to_csv(GRAPH_DIR / f"{prefix}nodes.tsv", sep="\t", index=False)
        t_.drop(columns=["_i", "mononym"]).to_csv(GRAPH_DIR / f"{prefix}targets.tsv", sep="\t", index=False)
        (e_.drop(columns=["_t", "_m", "mononym"]) if len(e_) else e_).to_csv(
            GRAPH_DIR / f"{prefix}edges.tsv", sep="\t", index=False)
        s_.drop(columns=["mononym"]).to_csv(GRAPH_DIR / f"{prefix}slots.tsv", sep="\t", index=False)
        out[prefix or "main"] = {"targets": len(t_), "nodes": len(idx), "edges": len(e_), "slots": len(s_),
                                 "slots_filled": int(s_["filled"].sum()) if len(s_) else 0}

    reasons = S.loc[~S["filled"], "reason"].value_counts().to_dict() if len(S) else {}
    by_bucket = (S.groupby(["target_bucket", "bucket"])["filled"].agg(["sum", "count"])
                 .rename(columns={"sum": "filled", "count": "slots"}).reset_index().to_dict("records")) if len(S) else []
    manifest = {
        "script": "04_graph.py", "script_sha256": sha256(__file__),
        "common_sha256": sha256(PIPELINE_DIR / "common.py"), "methodology_sha256": sha256(DOCS_DIR / "true_methodology.md"),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "args": vars(args), "python": platform.python_version(), "pandas": pd.__version__,
        "inputs": {f: {"bytes": (PEOPLE_DIR / f).stat().st_size,
                       "modified": datetime.fromtimestamp((PEOPLE_DIR / f).stat().st_mtime, timezone.utc).isoformat(timespec="seconds")}
                   for f in ("people.parquet",)},
        "months_of_pageviews": n_months,
        "allocation": alloc.reset_index(names="wiki").to_dict("records"),
        "unfilled_target_draws": unfilled_draws,
        "members_other_name_blocked": int(E["other_blocked"].fillna(False).astype(bool).sum()) if len(E) else 0,
        "fallback_last_only": int((T["fallback"] == "last_only").sum()) if len(T) else 0,
        "outputs": out, "empty_slot_reasons": reasons, "slots_by_bucket": by_bucket,
        "seconds": round(time.time() - t0, 1),
    }
    (GRAPH_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=int))

    print(f"\nTargets: {len(T)} drawn ({out['main']['targets']} two-part, {out['mononym_']['targets']} mononym); "
          f"{len(unfilled_draws)} draws found nobody; {manifest['fallback_last_only']} used the last-name-only fallback")
    print(f"Slots: {len(S)}, filled {int(S['filled'].sum()) if len(S) else 0}")
    print("Empty-slot reasons:", reasons)
    for k, v in out.items():
        print(f"  {k:<9} {v}")
    print(f"Wrote nodes/edges/slots/targets (+ mononym_*) and run_manifest.json in {GRAPH_DIR}  ({manifest['seconds']} s)")


if __name__ == "__main__":
    main()
