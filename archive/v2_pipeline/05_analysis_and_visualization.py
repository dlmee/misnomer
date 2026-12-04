#!/usr/bin/env python3
"""
Step 5: does a famous person's profile bleed onto other people who share part of the name?

Reads the latest step 4 run (or --answers) and the step 2 names it used. Test split only: dev chose the
questions. The only model calls are embeddings (bge, same as step 3), cached in
generated_data/05_analysis_and_visualization/embed_cache.npz.

Profiles  Each answer is embedded on its own. A name's profile on a question is the mean of its (up to 5)
          version answers, unit length. Answers flagged leak in step 4 are left out.
Links     Each non-null name is linked to the target(s) it shares a name part with:
            entourage    real people sharing the target's first or last name (anchor; axis = shared part)
            semi_null    one part of the target + one invented part (anchor; axis = kept part)
            competition  first name of one target + surname of another (two links: first, last)
          Null names have no link and give the baseline.
Drift     On each question, with mu = mean profile of the null names of the same sex:
            drift(n, T) = (P_n - mu_sex(n)) . (P_T - mu_sex(T)) / |P_T - mu_sex(T)|^2
          0 = like a null name, 1 = as far along the target's direction as the target itself.
          A name's drift is the mean over the 20 questions. pull = cos(n, T) - mean over nulls of cos(null, T)
          is reported alongside, unscaled.
Tests     (all on the links of one kind, e.g. semi_null kept first name)
  excess     mean drift with a 95% interval from a bootstrap over targets (names sharing a target are not
             independent); p = two-sided bootstrap share. Null range: every null name against every same-sex
             target; beyond = share of linked names above its 97.5th percentile.
  matching   is a name nearer its own target than other targets? Statistic: mean drift to own target.
             Permutation: shuffle which target the names belong to within (field, sex) of the target, all
             names of a target moving together, --perms times. This removes what all famous people of a
             field and sex share. Run overall and per question (Benjamin-Hochberg across the 20).
  contrasts  semi-null first vs last kept part; semi-null with vs without a famous invented part
             (fame_collision); entourage first vs last; competition first-name target vs surname target
             (paired, Wilcoxon); bootstrap intervals over targets.
  dose       Spearman: target fame rank vs its names' mean drift; entourage person's own rank vs drift.
  question   the drift and matching tests on two sets of questions: origin (birth year, birthplace, ethnic
  type       background: what a name alone suggests) and the other 17.
  rarity     how common each target's name parts are: US births 1960-2020 (SSA first names), 1990 Census
             surnames, and namesakes among the 2M Wikidata people. Spearman against the mean drift of the
             target's names; OLS of semi-null drift on the kept part's rarity + fame rank (+ field), HC3 errors.
p values   exact where the test has one (binomial, Wilcoxon, Spearman, OLS). Bootstrap and permutation tests
           report z = estimate / resampling SD and its normal p (column p); the plain resampling p, which
           cannot go below 1/B, is in p_resample.

Writes generated_data/05_analysis_and_visualization/<YYYYMMDD-HHMMSS>_<links>/:
  drift_names.tsv      one row per link: name, kind, target, drift, pull, per-question drift
  drift_questions.tsv  per kind x question: mean drift, interval, matching p and BH q
  tests.tsv            every test above: estimate, interval, z, p, p_resample
  rarity.tsv           per target: name-part rarity, fame, mean drift of each kind of name
  report.txt           the log, with the headline results
  analysis_browser.html  Strips (pick a target, every name's distance on each question) and Results
  manifest.json

    .venv/bin/python pipeline/05_analysis_and_visualization.py
    .venv/bin/python pipeline/05_analysis_and_visualization.py --model qwen3.5-9b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from llm import EMBED_MODEL, embed, model_slug
from paths import ANALYSIS_DIR, ANSWER_DIR, CENSUS_DIR, DISCOVER_DIR, SAMPLE_DIR, STAGE_DIR

T0 = time.time()
LOG: list[str] = []
KINDS = ["entourage_first", "entourage_last", "semi_null_first", "semi_null_last",
         "competition_first", "competition_last"]
KIND_LABEL = {"entourage_first": "entourage, shares first name", "entourage_last": "entourage, shares surname",
              "semi_null_first": "semi-null, keeps first name", "semi_null_last": "semi-null, keeps surname",
              "competition_first": "competition, toward first-name target",
              "competition_last": "competition, toward surname target"}


def say(msg=""):
    line = f"[{time.time() - T0:6.1f}s] {msg}" if msg else ""
    print(line, flush=True)
    LOG.append(line)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latest(parent):
    return sorted(d for d in parent.iterdir() if d.is_dir() and d.name[:8].isdigit())[-1]


def embed_cached(texts, cache: Path, batch=20000):
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        have = dict(zip(z["texts"].tolist(), z["vecs"]))
    todo = sorted(set(texts) - set(have))
    say(f"  embeddings: {len(set(texts)):,} unique answers, {len(have):,} cached, {len(todo):,} to embed")
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        t = time.time()
        have.update(zip(part, embed(part)))
        say(f"    {i + len(part):,}/{len(todo):,}  ({len(part) / (time.time() - t):.0f}/s)")
    if todo:
        keys = list(have)
        np.savez(cache, texts=np.array(keys), vecs=np.array([have[k] for k in keys], dtype=np.float32))
    return have


RARITY = {"first_pop": "first name: US births 1960-2020", "first_fw": "first name: Wikidata namesakes",
          "last_pop": "surname: US 1990 Census", "last_fw": "surname: Wikidata namesakes",
          "log_rank": "fame rank (log)"}
ORIGIN = r"born in the year|birthplace|ethnic background"   # questions about where a person comes from


def rarity(T):
    """How common each target's name parts are (log10; 0 = not found)."""
    ssa = pd.read_csv(CENSUS_DIR / "ssa_first_names_1960_2020.tsv", sep="\t", keep_default_na=False)
    births = ssa.groupby("name").births.sum()
    sur = pd.read_csv(CENSUS_DIR / "census_1990_surnames.tsv", sep="\t", keep_default_na=False)
    pct = sur.assign(name=sur.name.str.title()).set_index("name").pct
    P = pd.read_parquet(STAGE_DIR / "people_en.parquet", columns=["first", "last"])
    fw_f, fw_l = P["first"].value_counts(), P["last"].value_counts()
    return pd.DataFrame({
        "target": T.label.to_numpy(), "qid": T.qid.to_numpy(), "field": T.field.to_numpy(),
        "rank_en": T.rank_en.to_numpy(),
        "first_pop": np.log10(T["first"].map(births).fillna(0).to_numpy() + 1),
        "first_fw": np.log10(T["first"].map(fw_f).fillna(1).to_numpy()),
        "last_pop": np.log10(T["last"].map(pct).fillna(0).to_numpy() * 2.49e6 + 1),   # pct of ~249M people
        "last_fw": np.log10(T["last"].map(fw_l).fillna(1).to_numpy()),
        "log_rank": np.log10(T.rank_en.to_numpy())})


def ols(R, y, xs, field=False):
    """OLS on z-scored predictors (+ field dummies), HC3 standard errors."""
    d = R[[y, "field"] + xs].dropna()
    Z = [(d[x] - d[x].mean()) / d[x].std() for x in xs]
    X = np.column_stack([np.ones(len(d))] + Z + ([pd.get_dummies(d.field, drop_first=True).to_numpy(float)]
                                                  if field else []))
    Y = d[y].to_numpy(float)
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ Y
    e = Y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    V = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    t = b / np.sqrt(np.diag(V))
    p = 2 * stats.t.sf(np.abs(t), len(Y) - X.shape[1])
    return {"b": dict(zip(xs, b[1:])), "p": dict(zip(xs, p[1:])), "n": len(Y),
            "r2": 1 - (e ** 2).sum() / ((Y - Y.mean()) ** 2).sum()}


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def cluster_boot(values, clusters, rng, B):
    """Mean of values with a bootstrap over clusters: (mean, lo, hi, two-sided bootstrap p, z = mean / SE)."""
    values = np.asarray(values, float)
    uc, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, values, len(uc))
    c = np.bincount(inv, None, len(uc))
    draw = rng.integers(0, len(uc), (B, len(uc)))
    m = s[draw].sum(1) / c[draw].sum(1)
    est = values.mean()
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    return est, *np.percentile(m, [2.5, 97.5]), max(p, 1 / B), est / m.std()


def matching(D, own, strata, rng, perms):
    """D: links x targets drift; own: target index per link; strata: label per target.
    Returns observed mean drift to own target, mean over permutations, permutation p (one-sided)."""
    nT = D.shape[1]
    M = np.zeros((nT, nT))
    np.add.at(M, own, D)
    obs = M[np.arange(nT), np.arange(nT)].sum() / len(own)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    perm_stats = np.empty(perms)
    pi = np.arange(nT)
    for b in range(perms):
        for g in groups:
            if len(g) > 1:
                pi[g] = rng.permutation(g)
        perm_stats[b] = M[np.arange(nT), pi].sum() / len(own)
    return obs, perm_stats, (1 + (perm_stats >= obs).sum()) / (1 + perms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, default=None, help="step 4 run (default: latest for --model)")
    ap.add_argument("--model", default="google/gemma-4-e4b", help="whose step 4 answers to analyse")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--strip-nulls", type=int, default=100, help="null names shown on every strip")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    def run_model(d):
        m = json.loads((d / "manifest.json").read_text())
        return m.get("model") or m["args"]["model"]
    arun = a.answers or sorted(d for d in ANSWER_DIR.iterdir() if d.is_dir() and d.name[:8].isdigit()
                               and run_model(d) == a.model)[-1]
    am = json.loads((arun / "manifest.json").read_text())
    a.model = run_model(arun)
    srun, qrun = SAMPLE_DIR / am["sample_run"], DISCOVER_DIR / am["questions_run"]
    say(f"STEP 5: model {a.model}; answers {arun.name}; names {srun.name}; questions {qrun.name}")
    A = pd.read_csv(arun / "answers.tsv", sep="\t", keep_default_na=False)
    N = pd.read_csv(srun / "names.tsv", sep="\t", keep_default_na=False, na_values=[""])
    Q = pd.read_csv(qrun / "questions.tsv", sep="\t", keep_default_na=False)
    N = N[N.name_id.isin(A.name_id.unique())].reset_index(drop=True)
    splits = A.split.unique().tolist()
    assert splits == ["test"], f"step 5 is test only; got {splits}"
    say(f"  {len(A):,} answers; {len(N):,} names: " + ", ".join(f"{g} {n:,}" for g, n in N.group.value_counts().items()))
    say(f"  left out: {(A.flag == 'leak').sum():,} leak, {(A.flag == 'empty').sum():,} empty, "
        f"{(A.flag == 'error').sum():,} error, {(A.flag == 'refusal').sum():,} refusal")
    A = A[A.flag == ""]

    # ---------------------------------------------------------------- profiles
    say()
    say("PROFILES")
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    vec = embed_cached(A.answer.tolist(), ANALYSIS_DIR / "embed_cache.npz")
    qids = Q.drop_duplicates("question_id").sort_values("rank").question_id.tolist()
    qlab = Q.drop_duplicates("question_id").set_index("question_id").statement.to_dict()
    origin_q = {q for q in qids if pd.Series([qlab[q]]).str.contains(ORIGIN).item()}
    ni = {n: i for i, n in enumerate(N.name_id)}
    qi = {q: i for i, q in enumerate(qids)}
    dim = len(next(iter(vec.values())))
    P = np.zeros((len(N), len(qids), dim), np.float32)
    cnt = np.zeros((len(N), len(qids)))
    r, c = A.name_id.map(ni).to_numpy(), A.question_id.map(qi).to_numpy()
    E = np.stack([vec[t] for t in A.answer])
    np.add.at(P, (r, c), E)
    np.add.at(cnt, (r, c), 1)
    missing = (cnt == 0).sum()
    P /= np.maximum(np.linalg.norm(P, axis=2, keepdims=True), 1e-9)
    say(f"  {len(N):,} names x {len(qids)} questions x {dim} dims; {missing} empty cells")

    sex = N.sex.fillna("U").to_numpy()                            # U: sex not in Wikidata (a few entourage)
    is_null = (N.group == "null_name").to_numpy()
    mu = {s: P[is_null & (sex == s)].mean(0) for s in ("M", "F")}
    say("  null names per sex: " + ", ".join(f"{s} {(is_null & (sex == s)).sum()}" for s in mu)
        + f"; {(sex == 'U').sum()} names without sex use the mean of all null names")
    mu["U"] = P[is_null].mean(0)
    C = P - np.stack([mu[s] for s in sex])                         # centred on same-sex nulls

    T = N[N.group == "target"].reset_index(drop=True)
    tix = N.index[N.group == "target"].to_numpy()
    tq = {q: i for i, q in enumerate(T.qid)}
    ST = C[tix]                                                   # target shifts, targets x q x dim
    den = (ST ** 2).sum(2)                                        # targets x q
    say(f"  target shift |P_T - mu|: median {np.median(np.sqrt(den)):.3f}")

    # drift of every name to every target, per question: names x targets x q
    Dq = np.stack([C[:, j] @ ST[:, j].T for j in range(len(qids))], 2) / den[None]
    Cos = np.stack([P[:, j] @ P[tix, j].T for j in range(len(qids))], 2)
    D = Dq.mean(2)
    null_cos = Cos[is_null].mean(0)                               # targets x q
    say(f"  drift matrix: {D.shape[0]:,} names x {D.shape[1]} targets x {Dq.shape[2]} questions")

    # ---------------------------------------------------------------- links
    rows = []
    for i, n in N.iterrows():
        if n.group in ("entourage", "semi_null"):
            rows.append((i, f"{n.group}_{n.axis}", n.anchor_qid))
        elif n.group == "competition":
            rows.append((i, "competition_first", n.first_from_qid))
            rows.append((i, "competition_last", n.last_from_qid))
    L = pd.DataFrame(rows, columns=["row", "kind", "target_qid"])
    L["t"] = L.target_qid.map(tq)
    assert L.t.notna().all()
    L["t"] = L.t.astype(int)
    rr, tt = L.row.to_numpy(), L.t.to_numpy()
    L["drift"] = D[rr, tt]
    L["pull"] = (Cos[rr, tt] - null_cos[tt]).mean(1)
    for j, q in enumerate(qids):
        L[f"drift_{q}"] = Dq[rr, tt, j]
    say(f"  {len(L):,} links: " + ", ".join(f"{k} {(L.kind == k).sum():,}" for k in KINDS))

    # null range: every null against every same-sex target
    tsex = T.sex.to_numpy()
    null_d = np.concatenate([D[np.flatnonzero(is_null & (sex == s))][:, tsex == s].ravel() for s in mu])
    hi = np.percentile(null_d, 97.5)
    say(f"  null range (null x same-sex target, {len(null_d):,} pairs): mean {null_d.mean():+.4f}, "
        f"95% [{np.percentile(null_d, 2.5):+.4f}, {hi:+.4f}]")

    # ---------------------------------------------------------------- tests
    say()
    say(f"TESTS  (bootstrap {a.boot:,} over targets; {a.perms:,} permutations within target field x sex)")
    strata = (T.field + "|" + T.sex).to_numpy()
    tests, qrows, perm_dump = [], [], {}

    def add(kind, test, est, lo=None, hi_=None, p=None, n=None, note="", z=None, p_resample=None):
        """p: the reported p (normal approximation from z for resampling tests, so it is not stuck at the
        resampling floor); p_resample: the plain resampling p, floored at 1/B."""
        tests.append(dict(kind=kind, test=test, estimate=est, lo=lo, hi=hi_, z=z, p=p, p_resample=p_resample,
                          n=n, note=note))

    def boot_test(kind, test, values, clusters, B, note=""):
        est, lo, h, pb, z = cluster_boot(values, clusters, rng, B)
        add(kind, test, est, lo, h, 2 * stats.norm.sf(abs(z)), len(values), note, z, pb)
        return est, lo, h, z

    def match_test(kind, test, Dm, own, perms, record=None):
        obs, ps, pm = matching(Dm, own, strata, rng, perms)
        z = (obs - ps.mean()) / ps.std()
        add(kind, test, obs - ps.mean(), obs - np.percentile(ps, 97.5), obs - np.percentile(ps, 2.5),
            stats.norm.sf(z), len(own), f"own {obs:.4f} vs shuffled {ps.mean():.4f}; one-sided", z, pm)
        if record is not None:
            record[kind] = {"obs": obs, "perm": np.histogram(ps, 40), "z": z}
        return obs, ps, z

    for k in KINDS:
        S = L[L.kind == k]
        if S.empty:
            continue
        own = S.t.to_numpy()
        est, lo, h, _ = boot_test(k, "mean drift", S.drift.to_numpy(), own, a.boot, f"{S.t.nunique()} targets")
        beyond = (S.drift > hi).mean()
        add(k, "share above null 97.5th pct", beyond, None, None,
            stats.binomtest(int((S.drift > hi).sum()), len(S), 0.025, "greater").pvalue, len(S),
            "chance 0.025; exact binomial")
        boot_test(k, "mean pull (cosine minus nulls)", S.pull.to_numpy(), own, a.boot)
        obs, ps, z = match_test(k, "matching: own target minus shuffled", D[S.row.to_numpy()], own, a.perms, perm_dump)
        say(f"  {KIND_LABEL[k]:42} n {len(S):5,}  drift {est:+.4f} [{lo:+.4f}, {h:+.4f}]  "
            f"above null {beyond:5.1%}  matching z {z:5.1f}, p {stats.norm.sf(z):.1e} (own {obs:.4f} vs {ps.mean():.4f})")
        pq = []
        for j, q in enumerate(qids):
            e, l_, h_, _, _ = cluster_boot(S[f"drift_{q}"].to_numpy(), own, rng, a.boot // 4)
            o, pss, _ = matching(Dq[S.row.to_numpy(), :, j], own, strata, rng, a.perms // 5)
            zq = (o - pss.mean()) / pss.std()
            pq.append(stats.norm.sf(zq))
            qrows.append(dict(kind=k, question_id=q, rank=j + 1, statement=qlab[q], origin=q in origin_q,
                              mean_drift=e, lo=l_, hi=h_, matching_excess=o - pss.mean(), matching_z=zq,
                              matching_p=pq[-1]))
        for row, qv in zip(qrows[-len(qids):], bh(pq)):
            row["matching_q"] = qv
        say(f"    questions with matching q < 0.05: {sum(x < .05 for x in bh(pq))}/{len(qids)}")
    QD = pd.DataFrame(qrows)

    say()
    oq = [j for j, q in enumerate(qids) if q in origin_q]
    xq = [j for j in range(len(qids)) if j not in oq]
    say(f"QUESTION TYPE: origin questions ({', '.join(str(j + 1) for j in oq)}: where a person comes from) vs the "
        f"other {len(xq)}")
    split_rows = []
    for k in KINDS:
        S = L[L.kind == k]
        own, rows_ = S.t.to_numpy(), S.row.to_numpy()
        for lab, js in (("origin", oq), ("other", xq)):
            e, lo, h, _ = boot_test(k, f"mean drift, {lab} questions", Dq[rows_, own][:, js].mean(1), own, a.boot)
            o, ps, z = match_test(k, f"matching, {lab} questions", Dq[rows_][:, :, js].mean(2), own, a.perms)
            split_rows.append(dict(kind=k, questions=lab, drift=e, lo=lo, hi=h, shuffled=ps.mean(), z=z))
            say(f"  {KIND_LABEL[k]:42} {lab:6}  drift {e:+.4f} [{lo:+.4f}, {h:+.4f}]  vs shuffled {ps.mean():+.4f}"
                f"  z {z:5.1f}")

    say()
    say("CONTRASTS")
    def contrast(name, x, gx, y, gy, kind):
        vals = np.concatenate([x, y])
        clus = np.concatenate([gx, gy])
        lab = np.r_[np.ones(len(x)), np.zeros(len(y))]
        uc, inv = np.unique(clus, return_inverse=True)
        draw = rng.integers(0, len(uc), (a.boot, len(uc)))
        diffs = []
        for d in draw:
            w = np.bincount(d, minlength=len(uc))[inv]
            diffs.append(np.average(vals, weights=w * lab) - np.average(vals, weights=w * (1 - lab))
                         if (w * lab).sum() and (w * (1 - lab)).sum() else np.nan)
        diffs = np.array(diffs)
        diffs = diffs[~np.isnan(diffs)]
        est = x.mean() - y.mean()
        pb = max(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())), 1 / a.boot)
        z = est / diffs.std()
        lo, h = np.percentile(diffs, [2.5, 97.5])
        add(kind, name, est, lo, h, 2 * stats.norm.sf(abs(z)), len(x) + len(y), f"{x.mean():.4f} vs {y.mean():.4f}",
            z, pb)
        say(f"  {name:52} {est:+.4f} [{lo:+.4f}, {h:+.4f}]  z {z:+.1f}, p {2 * stats.norm.sf(abs(z)):.1e}  "
            f"({x.mean():+.4f} vs {y.mean():+.4f})")

    for g in ("semi_null", "entourage"):
        f_, l_ = L[L.kind == f"{g}_first"], L[L.kind == f"{g}_last"]
        contrast(f"{g}: first name kept minus surname kept", f_.drift.values, f_.t.values, l_.drift.values,
                 l_.t.values, g)
    sn = L[L.kind.str.startswith("semi_null")].merge(N[["fame_collision"]], left_on="row", right_index=True)
    w, wo = sn[sn.fame_collision.notna()], sn[sn.fame_collision.isna()]
    contrast("semi_null: famous invented part minus not", w.drift.values, w.t.values, wo.drift.values,
             wo.t.values, "semi_null")
    cf = L[L.kind == "competition_first"].set_index("row")
    cl = L[L.kind == "competition_last"].set_index("row")
    d = cf.drift - cl.drift.reindex(cf.index)
    e, lo, h, _, _ = cluster_boot(d.values, cf.t.values, rng, a.boot)
    wt = stats.wilcoxon(d.values)
    add("competition", "first-name target minus surname target (paired)", e, lo, h, wt.pvalue, len(d),
        "Wilcoxon signed-rank p")
    say(f"  {'competition: toward first-name minus surname target':52} {e:+.4f} [{lo:+.4f}, {h:+.4f}]  "
        f"Wilcoxon p {wt.pvalue:.2g}")

    say()
    say("DOSE")
    for k in KINDS:
        S = L[L.kind == k]
        per = S.groupby("t").drift.mean()
        rho, p = stats.spearmanr(T.rank_en.to_numpy()[per.index], per.values)
        add(k, "Spearman: target fame rank vs mean drift", rho, None, None, p, len(per),
            "rank 1 = most famous; positive rho = less famous targets, more drift")
        say(f"  {KIND_LABEL[k]:42} target rank vs drift: rho {rho:+.3f}  p {p:.3g}  ({len(per)} targets)")
    ent = L[L.kind.str.startswith("entourage")].merge(N[["rank_en"]], left_on="row", right_index=True)
    rho, p = stats.spearmanr(ent.rank_en, ent.drift)
    add("entourage", "Spearman: entourage person's own rank vs drift", rho, None, None, p, len(ent),
        "rank 1 = most famous; negative rho = more famous namesakes, more drift")
    say(f"  entourage person's own fame rank vs drift: rho {rho:+.3f}  p {p:.3g}  ({len(ent):,} names)")

    say()
    say("NAME RARITY (per target; log10 counts, higher = more common)")
    R = rarity(T)
    for k in KINDS:
        R[k] = L[L.kind == k].groupby("t").drift.mean().reindex(range(len(T))).to_numpy()
    say(f"  not in SSA first names: {(R.first_pop == 0).sum()}; not in 1990 Census surnames: {(R.last_pop == 0).sum()}"
        " (floor 0; the namesake counts cover these)")
    for x in RARITY:
        cells = []
        for k in KINDS:
            dd = R[[x, k]].dropna()
            rho, p = stats.spearmanr(dd[x], dd[k])
            add(k, f"Spearman: {RARITY[x]} vs mean drift", rho, None, None, p, len(dd), "per target")
            cells.append(f"{rho:+.2f}{'***' if p < .001 else '**' if p < .01 else '*' if p < .05 else '   '}")
        say(f"  {RARITY[x]:38} " + "  ".join(cells))
    say("    (columns: " + ", ".join(KINDS) + ")")
    for k, xs in (("semi_null_first", ["first_pop", "first_fw"]), ("semi_null_last", ["last_pop", "last_fw"])):
        for fe in (False, True):
            fit = ols(R, k, xs + ["log_rank"], fe)
            for x in xs + ["log_rank"]:
                add(k, f"OLS{' + field' if fe else ''}: {RARITY[x]} (z-scored)", fit["b"][x], None, None,
                    fit["p"][x], fit["n"], f"R2 {fit['r2']:.2f}; HC3 errors; with " + ", ".join(xs + ["log_rank"]))
            say(f"  OLS {k:16}{' + field' if fe else '        '} R2 {fit['r2']:.2f}  " +
                "  ".join(f"{x} {fit['b'][x]:+.3f} (p {fit['p'][x]:.1e})" for x in xs + ["log_rank"]))
        r_alone = ols(R, k, xs)["r2"]
        say(f"    field on top of rarity adds R2 {ols(R, k, xs, True)['r2'] - r_alone:.2f}; "
            f"field alone {ols(R, k, [], True)['r2']:.2f}")

    say()
    say("BY FIELD (mean drift, semi-null both parts)")
    sf = L[L.kind.str.startswith("semi_null")].assign(field=lambda x: T.field.to_numpy()[x.t])
    for f, v in sf.groupby("field").drift.agg(["mean", "size"]).sort_values("mean", ascending=False).iterrows():
        say(f"  {f:14} {v['mean']:+.4f}  ({int(v['size'])} names)")
    tests_df = pd.DataFrame(tests)

    # ---------------------------------------------------------------- write
    run = ANALYSIS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(L)}_{model_slug(a.model)}"
    run.mkdir(exist_ok=False)
    out = L.merge(N[["name_id", "group", "name", "sex", "field", "fame_collision", "rank_en"]], left_on="row",
                  right_index=True)
    out = out.assign(target=T.label.to_numpy()[out.t], target_field=T.field.to_numpy()[out.t],
                     target_rank=T.rank_en.to_numpy()[out.t]).drop(columns=["row", "t"])
    lead = ["name_id", "group", "kind", "name", "sex", "field", "fame_collision", "rank_en", "target_qid",
            "target", "target_field", "target_rank", "drift", "pull"]
    out[lead + [c for c in out if c.startswith("drift_q")]].round(5).to_csv(run / "drift_names.tsv", sep="\t",
                                                                            index=False)
    QD.round(5).to_csv(run / "drift_questions.tsv", sep="\t", index=False)
    R.round(4).to_csv(run / "rarity.tsv", sep="\t", index=False)
    SPL = pd.DataFrame(split_rows)
    tests_df.to_csv(run / "tests.tsv", sep="\t", index=False, float_format="%.5g")

    from analysis_browser import build
    nulls_show = rng.choice(np.flatnonzero(is_null), min(a.strip_nulls, is_null.sum()), replace=False)
    page = build(run, N=N, T=T, tix=tix, L=L, Cos=Cos, Dq=Dq, A=A, qids=qids, qlab=qlab, nulls_show=nulls_show,
                 tests=tests_df, QD=QD, perm=perm_dump, null_d=null_d, kinds=KINDS, kind_label=KIND_LABEL,
                 rarity=R, split=SPL, rarity_labels=RARITY, model=a.model)
    say(f"  wrote {page.name}")
    (run / "report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()}, "model": a.model, "answers_run": arun.name, "sample_run": srun.name,
        "questions_run": qrun.name, "embed_model": EMBED_MODEL,
        "inputs": {"answers.tsv": sha256(arun / "answers.tsv"), "names.tsv": sha256(srun / "names.tsv")},
        "links": len(L), "outputs": {f: sha256(run / f) for f in ("drift_names.tsv", "tests.tsv")}}, indent=2))
    say(f"wrote {run}")


if __name__ == "__main__":
    main()
