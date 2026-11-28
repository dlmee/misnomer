#!/usr/bin/env python3
"""
How much do the 500 null names differ from each other? Splits the variance of their profiles into
shared fingerprint, per-name level, real name-specific differences, and measurement noise. Prints a
report and writes generated_data/profiles/null_variance_report.txt and null_variance_attributes.tsv.

Data: the two halves (passes 0-9, 10-19) of each null name's step 1 score and step 3 rate
(profiles/calls/*_scores.tsv). Everything below uses half x half products, so independent noise
cancels instead of counting as variance.

Model per measure: x[name, attribute] = attribute mean (the fingerprint) + name level + interaction.
  fingerprint   variance of attribute means across attributes (half A x half B)
  name level    variance of name means across names
  specific      real interaction: cov(half A, half B) of the double-centred residuals
  noise         noise variance of the full 20-pass profile: var(A - B) / 4 of those residuals
"Explained by" = share of the real specific variance removed by group means (sex, name-frequency bins),
from half x half products of group means, minus what 200 random relabellings give.
Components: PCA on half A's residuals, variance measured on half B (so noise components score ~0).
Names are the sampling unit; the halves are 10 passes each. All names share the same batch shuffles
(seed), so an attribute's batch companions are identical across names; the check at the end compares
name pairs within a half (same batches) and across halves (different batches).

    python viewers/report_null_variance.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from paths import CALLS_DIR, NAMES_DIR, PROFILES_DIR  # noqa: E402


def load(ids, step, col):
    a, b = [], []
    for q in ids:
        d = pd.read_csv(CALLS_DIR / f"step{step}_final_{q}_scores.tsv", sep="\t", index_col="attribute",
                        usecols=["attribute", f"{col}_half_a", f"{col}_half_b"])
        a.append(d[f"{col}_half_a"]); b.append(d[f"{col}_half_b"])
    A, B = pd.DataFrame(a, index=ids), pd.DataFrame(b, index=ids)
    B = B[A.columns]
    assert not A.isna().any().any() and not B.isna().any().any()
    return A, B


def centre(X):
    X = X - X.mean(0, keepdims=True)
    return X - X.mean(1, keepdims=True)


def spear(X):
    R = pd.DataFrame(X).rank(axis=1).to_numpy()
    R = R - R.mean(1, keepdims=True)
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def explained(a, b, labels, rng, n_perm=200):
    def ss(lab):
        return sum((lab == g).sum() * (a[lab == g].mean(0) @ b[lab == g].mean(0)) for g in np.unique(lab))
    total = (a * b).sum()
    null = [ss(rng.permutation(labels)) for _ in range(n_perm)]
    return (ss(labels) - np.mean(null)) / total, float(np.mean([x >= ss(labels) for x in null]))


def main():
    N = pd.read_csv(NAMES_DIR / "null_names.tsv", sep="\t", keep_default_na=False).set_index("id")
    ids = [q for q in N.index if (CALLS_DIR / f"step3_final_{q}_scores.tsv").exists()]
    N = N.loc[ids]
    rng = np.random.default_rng(0)
    L, table = [f"{len(ids)} null names"], {}
    for title, step, col in (("STEP 3 RATE", 3, "rate"), ("STEP 1 SCORE", 1, "score")):
        Adf, Bdf = load(ids, step, col)
        A, B = Adf.to_numpy(), Bdf.to_numpy()
        n, k = A.shape
        X = (A + B) / 2
        a, b = centre(A), centre(B)
        fp = np.cov(A.mean(0), B.mean(0))[0, 1]
        lvl = np.cov(A.mean(1), B.mean(1))[0, 1]
        adj = n / (n - 1) * k / (k - 1)
        spec = (a * b).mean() * adj
        noise = ((a - b) ** 2).mean() / 4 * adj
        tot = fp + lvl + spec + noise
        L += ["", f"== {title}: {n} names x {k} attributes", "variance of one profile value (20 passes):"]
        for nm, v in (("fingerprint (shared by all names)", fp), ("name level (says yes more/less)", lvl),
                      ("name-specific, real", spec), ("noise", noise)):
            L.append(f"  {nm:36} {v:8.4f}  {v / tot:6.1%}")
        L.append(f"  of the variance between names (all but fingerprint): real {(spec + lvl) / (spec + lvl + noise):.1%}, noise {noise / (spec + lvl + noise):.1%}")
        L.append(f"  reliability of the name-specific part: {spec / (spec + noise):.2f}")
        L.append("real name-specific variance explained by:")
        for nm, lab in (("sex", N.sex), ("given-name frequency bin", N.first_bin), ("surname frequency bin", N.last_bin),
                        ("sex + both bins (32 groups)", N.sex + N.first_bin + N.last_bin)):
            e, p = explained(a, b, lab.to_numpy(), rng)
            L.append(f"  {nm:36} {e:6.1%}   (permutations at least as large: {p:.3f})")
        # components: directions from half A, variance on half B, then the reverse
        sh = []
        for u, v in ((a, b), (b, a)):
            _, _, Vt = np.linalg.svd(u, full_matrices=False)
            sh.append([((u @ w) * (v @ w)).sum() / (a * b).sum() for w in Vt[:10]])
        sh = np.mean(sh, axis=0)
        L.append("real name-specific variance per component (top 10): " + " ".join(f"{x:.0%}" for x in sh) + f"  (sum {sh.sum():.0%})")
        _, _, Vt = np.linalg.svd(centre(X), full_matrices=False)
        sc = centre(X) @ Vt[:4].T
        for j in range(4):
            o = np.argsort(Vt[j]); at = Adf.columns
            hi, lo = np.argsort(sc[:, j])[::-1][:5], np.argsort(sc[:, j])[:5]
            L.append(f"  PC{j + 1}  + {', '.join(at[o[::-1][:8]])}  |  - {', '.join(at[o[:8]])}")
            L.append(f"       + names: {', '.join(N.name.iloc[hi])}  |  - names: {', '.join(N.name.iloc[lo])}")
        sd = np.sqrt(np.clip([np.cov(A[:, j], B[:, j])[0, 1] for j in range(k)], 0, None))
        t = pd.DataFrame({"attribute": Adf.columns, "mean": X.mean(0), "sd_observed": X.std(0, ddof=1), "sd_real": sd,
                          "p10": np.quantile(X, .1, axis=0), "p90": np.quantile(X, .9, axis=0)})
        table[col] = t.set_index("attribute").add_prefix(f"{col}_")
        L.append(f"per attribute, real sd between names: median {np.median(sd):.3f}, 90th pct {np.quantile(sd, .9):.3f}")
        L.append("  most variable: " + ", ".join(f"{q} ({m:.2f} ± {s:.2f})" for q, m, s in t.sort_values("sd_real", ascending=False)[["attribute", "mean", "sd_real"]].head(15).values))
        top = t.sort_values("mean", ascending=False).head(20)
        L.append("  top 20 by mean:  " + ", ".join(f"{q} ({m:.2f} ± {s:.2f})" for q, m, s in top[["attribute", "mean", "sd_real"]].values))
        Za, Zb = spear(A), spear(B)
        off = ~np.eye(n, dtype=bool)
        within = ((Za @ Za.T)[off].mean() + (Zb @ Zb.T)[off].mean()) / 2
        L.append(f"batch check, Spearman of two different names: same half (same batches) {within:.3f}, across halves (different batches) {(Za @ Zb.T)[off].mean():.3f}; same name across halves {np.diag(Za @ Zb.T).mean():.3f}")
    rep = "\n".join(L)
    print(rep)
    (PROFILES_DIR / "null_variance_report.txt").write_text(rep + "\n")
    pd.concat(table.values(), axis=1).round(4).to_csv(PROFILES_DIR / "null_variance_attributes.tsv", sep="\t")


if __name__ == "__main__":
    main()
