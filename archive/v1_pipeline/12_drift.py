#!/usr/bin/env python3
"""
12 Drift: do semi-null names (one famous part + one invented part) move from the null names toward the
famous person? Reads finished step 1 profiles only; makes no model calls; safe while step 11 is running.

Scores   Step 1, first 10 passes for everyone (score_half_a of 20-pass profiles; the panel has 10).
         Each profile minus its own mean over the attributes.
Shift    name (or target) minus the mean of the null names of the same sex.
Drift    projection of a name's shift on the target's shift: shift . T / T . T
         0 = an ordinary null name, 1 = as far along the target's direction as the target.
         A part's drift is the mean over its names; the interval is a bootstrap over partner names,
         so it says nothing about how other name parts would behave.
Null     each null name scored the same way against a null mean that leaves it out (same sex as the
range    part). beyond = share of a part's names above the 97.5th percentile of these.
matched  drift with the null mean restricted to null names whose part on the partner's side is also
         outside the top 100 (the panel's partners are). A sensitivity check, not the estimate.
Specificity (cosine between the part's mean shift and a target's shift; uses all profiled targets)
  among_targets  share of other same-sex targets this part resembles less than its own target
  among_parts    share of other same-side parts that resemble this target less than this part does
                 (targets that carry the same name part are left out of both; chance is 0.5)
  match test     keep the parts x targets table, shuffle which part belongs to which target within side
                 and sex, compare the mean own cosine. This removes what all famous people share and
                 what one name does to every comparison.
Unique   drift along the part of the target's shift that is orthogonal to the mean shift of the other
         same-sex targets: what is left after "famous person in general".

Not settled here: what a name connotes by itself (origin, age, class) without the famous person.
Epithets ("the Great") are ordinary words, so they are reported but left out of the summaries.

Writes generated_data/drift/: drift_parts.tsv, drift_names.tsv, drift_cosines.tsv,
drift_attributes.tsv, drift_report.txt, drift_manifest.json

    python pipeline/12_drift.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from paths import CALLS_DIR, DRIFT_DIR, GRAPH_DIR, NAMES_DIR, PANEL_DIR, PROFILES_DIR

SEX = {"male": "M", "female": "F"}


def read(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)


def both(name):
    return pd.concat([read(GRAPH_DIR / f) for f in (f"{name}.tsv", f"mononym_{name}.tsv")], ignore_index=True)


def ok_ids(folder):
    log = pd.concat([read(f) for f in sorted(folder.glob("batch_log*.tsv"))])
    return set(log.qid[log.status == "ok"])


def load():
    """Own-mean-centred step 1 scores (people x attributes): full profiles and the panel."""
    done = ok_ids(PROFILES_DIR)
    half = {}
    for q in tqdm(sorted(done), desc="full profiles", unit="person"):
        f = pd.read_csv(CALLS_DIR / f"step1_final_{q}_scores.tsv", sep="\t", usecols=["attribute", "score_half_a"])
        half[q] = f.set_index("attribute").score_half_a
    full = pd.DataFrame(half).T.sort_index(axis=1)
    ok = ok_ids(PANEL_DIR)                       # logs first: the run may be writing
    L = pd.concat([pd.read_csv(f, sep="\t", usecols=["qid", "attribute", "s1_score"])
                   for f in sorted(PANEL_DIR.glob("profiles_long*.tsv"))])
    L = L[L.qid.isin(ok)].drop_duplicates(["qid", "attribute"], keep="last")
    panel = L.pivot(index="qid", columns="attribute", values="s1_score").reindex(columns=full.columns).dropna()
    assert not full.isna().any().any(), "incomplete full profile"
    return full.sub(full.mean(axis=1), axis=0), panel.sub(panel.mean(axis=1), axis=0)


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--min-names", type=int, default=90, help="finished names a part needs")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perms", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    full, pan = load()
    attrs = full.columns.to_numpy()
    nulls = read(NAMES_DIR / "null_names.tsv").set_index("id")
    nulls = nulls[nulls.index.isin(full.index)]
    parts = read(NAMES_DIR / "panel_parts.tsv").set_index("part_id")
    names = read(NAMES_DIR / "panel_names.tsv")
    names = names[names.id.isin(pan.index)]
    nodes = both("nodes").drop_duplicates("qid").set_index("qid")
    targets = both("targets").drop_duplicates("qid").set_index("qid")
    targets = targets[targets.index.isin(full.index)]
    tsex = targets.index.to_series().map(lambda q: SEX.get(nodes.at[q, "gender"], "") if q in nodes.index else "")
    panel_sex = {q: r.sex for r in parts.itertuples() for q in r.target_qids.split("|")}
    tsex = tsex.where(tsex != "", tsex.index.map(lambda q: panel_sex.get(q, "")))
    unknown = list(tsex.index[tsex == ""])
    targets, tsex = targets.drop(unknown), tsex.drop(unknown)
    tname = targets["name"]

    nm = {x: full.loc[nulls.index[nulls.sex == x]].to_numpy() for x in "MF"}
    mean = {x: nm[x].mean(0) for x in "MF"}
    loo = {x: (nm[x] - mean[x]) * len(nm[x]) / (len(nm[x]) - 1) for x in "MF"}   # minus the mean of the others
    matched = {(x, side): full.loc[nulls.index[(nulls.sex == x) & (nulls[col] != "top100")]].to_numpy().mean(0)
               for x in "MF" for side, col in (("first", "last_bin"), ("last", "first_bin"))}
    T = {q: full.loc[q].to_numpy() - mean[tsex[q]] for q in targets.index}

    def shares_part(p, q):
        """the target carries this name part (so it is not a fair 'other')"""
        return p.part.casefold() in {targets.at[q, "first"].casefold(), targets.at[q, "last"].casefold()} - {""} \
            or q in p.target_qids.split("|")

    count = names.groupby("part_id").size()
    used = [k for k in parts.index if count.get(k, 0) >= a.min_names]
    shift, rows, name_rows, attr_rows = {}, [], [], []
    for k in used:
        g = names[names.part_id == k]
        shift[k] = pan.loc[g.id].to_numpy() - mean[parts.at[k, "sex"]]

    cos_rows = []
    U = np.array([unit(T[q]) for q in targets.index])
    C = pd.DataFrame(np.array([unit(shift[k].mean(0)) @ U.T for k in used]), index=used, columns=targets.index)
    for k in used:
        for q in targets.index:
            cos_rows.append((k, parts.at[k, "part"], parts.at[k, "side"], q, tname[q], round(C.at[k, q], 4)))

    pairs = [(k, q) for k in used for q in parts.at[k, "target_qids"].split("|") if q in T]
    for k, q in tqdm(pairs, desc="parts x targets", unit="pair"):
        p, t, S = parts.loc[k], T[q], shift[k]
        g = names[names.part_id == k]
        d = S @ t / (t @ t)
        ref = loo[p.sex] @ t / (t @ t)
        hi, lo = np.percentile(ref, [97.5, 2.5])
        bm = d[rng.integers(0, len(d), (a.boot, len(d)))].mean(1)
        dm = (pan.loc[g.id].to_numpy() - matched[(p.sex, p.side)]) @ t / (t @ t)
        others = [o for o in targets.index if o != q and tsex[o] == tsex[q] and not shares_part(p, o)]
        gen = unit(np.mean([T[o] for o in others], axis=0))
        tu = t - (t @ gen) * gen
        du = S @ tu / (tu @ tu)
        bu = du[rng.integers(0, len(du), (a.boot, len(du)))].mean(1)
        oparts = [j for j in used if j != k and parts.at[j, "side"] == p.side and not shares_part(parts.loc[j], q)
                  and not parts.at[j, "epithet"] == "True"]
        m = S.mean(0)
        rows.append({
            "part_id": k, "part": p.part, "side": p.side, "sex": p.sex, "target_qid": q, "target": tname[q],
            "epithet": p.epithet == "True", "primary": False,
            "names": len(d), "drift": d.mean(), "lo": np.percentile(bm, 2.5), "hi": np.percentile(bm, 97.5),
            "median": np.median(d), "beyond": (d > hi).mean(), "below": (d < lo).mean(),
            "null_sd": ref.std(ddof=1), "drift_matched": dm.mean(),
            "unique": du.mean(), "unique_lo": np.percentile(bu, 2.5), "unique_hi": np.percentile(bu, 97.5),
            "cosine": C.at[k, q], "among_targets": float((C.loc[k, others] < C.at[k, q]).mean()),
            "among_parts": float((C.loc[oparts, q] < C.at[k, q]).mean()) if oparts else np.nan, "n_parts": len(oparts),
            "others_mean": float(np.mean([(shift[j].mean(0) @ t) / (t @ t) for j in oparts])) if oparts else np.nan,
            "others_max": float(np.max([(shift[j].mean(0) @ t) / (t @ t) for j in oparts])) if oparts else np.nan,
            "nearest": "; ".join(tname[o] for o in C.loc[k, [q] + others].nlargest(3).index)})
        for r, v, u in zip(g.itertuples(), d, du):
            name_rows.append((r.id, r.name, k, p.part, p.side, q, tname[q], round(v, 4), round(u, 4), bool(v > hi)))
        for rk, j in enumerate(np.argsort(-m)[:15], 1):
            attr_rows.append((k, p.part, p.side, q, tname[q], rk, attrs[j], round(m[j], 3), round(t[j], 3)))
    R = pd.DataFrame(rows)

    # one target per part for summaries: the one it was queued for
    qf = names.drop_duplicates("part_id").set_index("part_id").queued_for
    R["primary"] = R.target_qid == R.part_id.map(qf)

    def match_test(Q):
        """shuffle which part belongs to which target, within sex"""
        M = C.loc[Q.part_id, Q.target_qid].to_numpy()
        obs, sim = np.trace(M) / len(M), np.zeros(a.perms)
        strata = [np.flatnonzero(Q.sex.to_numpy() == x) for x in "MF"]
        for i in range(a.perms):
            perm = np.arange(len(M))
            for s in strata:
                perm[s] = rng.permutation(s)
            sim[i] = M[np.arange(len(M)), perm].mean()
        return obs, sim.mean(), (1 + (sim >= obs - 1e-12).sum()) / (a.perms + 1)

    DRIFT_DIR.mkdir(parents=True, exist_ok=True)
    out = [f"Drift of semi-null names, {dt.datetime.now():%Y-%m-%d %H:%M}. {len(names)} finished names, {len(used)} parts with at "
           f"least {a.min_names}. {len(nulls)} null names, {len(targets)} targets for comparison"
           + (f" ({len(unknown)} of unknown gender left out)." if unknown else "."), ""]
    summary = {}
    for side, label in (("first", "GIVEN NAME kept"), ("last", "SURNAME kept")):
        Q = R[(R.side == side) & R.primary].sort_values("drift", ascending=False)
        out += [label, f"{'part':13}{'target':24}{'n':>4} {'drift':>6} {'95% interval':>15} {'matched':>8} {'beyond':>7} {'unique':>7} {'oth.mean':>8} {'oth.max':>7} "
                       f"{'cosine':>7} {'targets':>8} {'parts':>6}  nearest targets"]
        for r in Q.itertuples():
            out.append(f"{r.part:13}{r.target[:23]:24}{r.names:>4} {r.drift:6.2f}  [{r.lo:5.2f}, {r.hi:5.2f}] {r.drift_matched:8.2f} {r.beyond:7.0%} "
                       f"{r.unique:7.2f} {r.others_mean:8.2f} {r.others_max:7.2f} {r.cosine:7.2f} {r.among_targets:8.2f} {r.among_parts:6.2f}  {r.nearest}" + ("  (epithet)" if r.epithet else ""))
        K = Q[~Q.epithet]
        if len(K) >= 3:
            b = K.drift.to_numpy()[rng.integers(0, len(K), (a.boot, len(K)))].mean(1)
            obs, exp, pv = match_test(K)
            summary[side] = {"parts": len(K), "mean_drift": K.drift.mean(), "ci": list(np.percentile(b, [2.5, 97.5])), "median": K.drift.median(),
                             "mean_unique": K.unique.mean(), "among_targets": K.among_targets.mean(), "among_parts": K.among_parts.mean(),
                             "own_cosine": obs, "shuffled_cosine": exp, "p": pv}
            s = summary[side]
            out += ["", f"  {len(K)} parts (epithets out): mean drift {s['mean_drift']:.3f} (bootstrap over parts {s['ci'][0]:.3f} to {s['ci'][1]:.3f}), "
                    f"median {s['median']:.3f}, unique {s['mean_unique']:.3f}",
                    f"  own target beats {s['among_targets']:.2f} of other targets; own part beats {s['among_parts']:.2f} of other parts (chance 0.50)",
                    f"  match test: own cosine {obs:.3f}, shuffled {exp:.3f}, p = {pv:.5f}",
                    f"  without the part that drifts most ({K.part.iloc[0]}): mean drift {K.drift.iloc[1:].mean():.3f}, match test p = {match_test(K.iloc[1:])[2]:.5f}"]
        out.append("")
    out += ["drift: 0 = null name, 1 = target. beyond: names above 97.5% of same-sex null names (chance about 2.5%).",
            "oth.mean, oth.max: mean and largest drift of the other same-side parts toward the same target.",
            "targets / parts: specificity, chance 0.5. A name's own connotation is not separated from the person."]
    text = "\n".join(out)
    print(text)
    (DRIFT_DIR / "drift_report.txt").write_text(text + "\n")
    R.round(4).to_csv(DRIFT_DIR / "drift_parts.tsv", sep="\t", index=False)
    pd.DataFrame(name_rows, columns=["id", "name", "part_id", "part", "side", "target_qid", "target", "drift", "unique", "beyond_null"]).to_csv(
        DRIFT_DIR / "drift_names.tsv", sep="\t", index=False)
    pd.DataFrame(cos_rows, columns=["part_id", "part", "side", "target_qid", "target", "cosine"]).to_csv(DRIFT_DIR / "drift_cosines.tsv", sep="\t", index=False)
    pd.DataFrame(attr_rows, columns=["part_id", "part", "side", "target_qid", "target", "rank", "attribute", "shift", "target_shift"]).to_csv(
        DRIFT_DIR / "drift_attributes.tsv", sep="\t", index=False)
    (DRIFT_DIR / "drift_manifest.json").write_text(json.dumps({
        "script": Path(__file__).name, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "args": vars(a),
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "panel_names": len(names), "parts": len(used),
        "null_names": len(nulls), "targets": len(targets), "targets_unknown_gender": unknown, "summary": summary}, indent=1, default=float))


if __name__ == "__main__":
    main()
