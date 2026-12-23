#!/usr/bin/env python
"""
Human pairwise evaluation of Objective Extraction (Section 5.1.1.1 and Table 4 of the paper;
Supplementary Material B, Sections B5 and B7).

Inputs (relative to ponte_experiments/), read with pairs.load_comparisons():
  annotations/objective_extraction/Selected_Comparisons.csv, A1.jsonl, A2.jsonl
      19 tenders, both tasks (285 comparisons per task)
  annotations/objective_extraction/r2/Selected_Comparisons_r2.csv, A1.xlsx, A2.xlsx
      11 added tenders, generative task only (165 comparisons)
  The extractive task is evaluated on 19 tenders and the generative task on 30.

Conventions:
  * labels: "A es mejor" (A is better), "B es mejor" (B is better), "Ambos son malos" (both are inadequate);
  * scoring: 3 points to the preferred output, 0 to the other; 1 point each for "both are inadequate";
    each model is scored by its average points per comparison (ppc);
  * annotator rankings: models sorted by ppc (ties broken by model name); Kendall's tau between positions;
  * model selection: ppc pooled over both annotators; bootstrap over the tenders of each task (10,000
    resamples, seed 42; one random stream, generative task first).

Outputs: printed summary and CSV files in human_evaluation/objective/results/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score

from pairs import LABELS, SHORT, load_comparisons

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
TASKS = ["extractive", "generative"]
B, SEED = 10_000, 42

d = load_comparisons()
M = sorted(set(d.a) | set(d.b))


def points(sub, labs):
    """Total points and number of comparisons per model."""
    p, n = pd.Series(0.0, index=M), pd.Series(0.0, index=M)
    for a, b, *ls in sub[["a", "b"] + labs].itertuples(index=False):
        for l in ls:
            n[a] += 1; n[b] += 1
            if l == "A es mejor": p[a] += 3
            elif l == "B es mejor": p[b] += 3
            else: p[a] += 1; p[b] += 1
    return p, n


def ppc(sub, labs):
    p, n = points(sub, labs)
    return p / n


def positions(s):
    order = sorted(M, key=lambda m: (-s[m], m))
    return [order.index(m) for m in M]


star = lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""

# ------------------------------------------------------------------ Table 4
print("== Table 4: annotation reliability")
rows = []
for name, g in [("overall", d)] + [(t, d[d.task_type == t]) for t in TASKS]:
    rows.append(dict(setting=name, n=len(g), agreement=100 * (g.l1 == g.l2).mean(),
                     kappa=cohen_kappa_score(g.l1, g.l2, labels=LABELS)))
dec = d[d.l1.isin(LABELS[:2]) & d.l2.isin(LABELS[:2])]
w1 = np.where(dec.l1 == "A es mejor", dec.a, dec.b); w2 = np.where(dec.l2 == "A es mejor", dec.a, dec.b)
rows.append(dict(setting="pairwise winner", n=len(dec), agreement=100 * (w1 == w2).mean(), kappa=np.nan))
for t in TASKS:
    s1, s2 = ppc(d[d.task_type == t], ["l1"]), ppc(d[d.task_type == t], ["l2"])
    k = kendalltau(positions(s1), positions(s2)); r = spearmanr(positions(s1), positions(s2))
    rows.append(dict(setting=f"ranking {t}", top1_A1=SHORT.get(s1.idxmax(), s1.idxmax()),
                     top1_A2=SHORT.get(s2.idxmax(), s2.idxmax()), tau=k.statistic, p_tau=k.pvalue,
                     rho=r.statistic, p_rho=r.pvalue))
T4 = pd.DataFrame(rows)
T4.to_csv(OUT / "table4_reliability.csv", index=False)
print(T4.round(3).to_string(index=False))

print("\n== The 11 added tenders (generative task)")
ad = d[d.batch == "added"]
print(f"kappa = {cohen_kappa_score(ad.l1, ad.l2, labels=LABELS):.3f}; 'both are inadequate': "
      f"A1 {100 * (ad.l1 == LABELS[2]).mean():.1f}%, A2 {100 * (ad.l2 == LABELS[2]).mean():.1f}%; "
      f"pooled ppc from {ppc(ad, ['l1', 'l2']).min():.2f} to {ppc(ad, ['l1', 'l2']).max():.2f}")

# ------------------------------------------------------------------ pooled ranking and bootstrap
print("\n== Pooled points per comparison and bootstrap over tenders (10,000 resamples, seed 42)")


def per_tender(sub, docs=None):
    docs = list(sub.place_id.unique()) if docs is None else docs
    per = {p: points(g, ["l1", "l2"]) for p, g in sub.groupby("place_id")}
    return docs, np.array([per[p][0][M].values for p in docs]), np.array([per[p][1][M].values for p in docs])


def bootstrap(Pm, Nm, draw):
    ranks = np.zeros((B, len(M))); top = np.zeros(len(M))
    for b in range(B):
        idx = draw()
        s, n = Pm[idx].sum(0), Nm[idx].sum(0)
        x = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        top[int(np.nanargmax(x))] += 1
        ranks[b] = pd.Series(x, index=M).rank(ascending=False, method="min").values
    return top, ranks


res, rank_rows = {}, []
rng = np.random.default_rng(SEED)
for t in ["generative", "extractive"]:
    docs, Pm, Nm = per_tender(d[d.task_type == t])
    res[t] = bootstrap(Pm, Nm, lambda: rng.integers(0, len(docs), len(docs)))
for t in ["generative", "extractive"]:
    full = ppc(d[d.task_type == t], ["l1", "l2"])
    top, ranks = res[t]
    for j, m in enumerate(M):
        rank_rows.append(dict(task=t, model=SHORT.get(m, m), ppc=full[m], top1_pct=100 * top[j] / B,
                              rank_lo=np.percentile(ranks[:, j], 2.5), rank_hi=np.percentile(ranks[:, j], 97.5)))
R = pd.DataFrame(rank_rows).sort_values(["task", "ppc"], ascending=[True, False])
R.to_csv(OUT / "pooled_ranking_bootstrap.csv", index=False)
print(R.round(2).to_string(index=False))

# ------------------------------------------------------------------ other figures quoted in the paper
print("\n== 'Both are inadequate' share and range of pooled points per comparison")
for t in TASKS:
    sub = d[d.task_type == t]
    share = 100 * pd.concat([sub.l1, sub.l2]).eq("Ambos son malos").mean()
    s = ppc(sub, ["l1", "l2"])
    print(f"{t:10s}: both inadequate {share:.1f}% of judgments; ppc from {s.min():.2f} to {s.max():.2f}")

print("\n== Pairwise binomial tests on decisive judgments, per annotator (Holm correction, pairs with >= 5 decisive judgments)")
test_rows = []
for lab, name in [("l1", "A1"), ("l2", "A2")]:
    for t in TASKS:
        sub = d[(d.task_type == t) & d[lab].isin(LABELS[:2])]
        cnt = {}
        for a, b, l in sub[["a", "b", lab]].itertuples(index=False):
            m1, m2 = sorted([a, b]); w = a if l == "A es mejor" else b
            c = cnt.setdefault((m1, m2), [0, 0]); c[0 if w == m1 else 1] += 1
        res = [dict(annotator=name, task=t, model_i=SHORT.get(m1, m1), model_j=SHORT.get(m2, m2), wins_i=w1_, wins_j=w2_,
                    n=w1_ + w2_, p_raw=binomtest(w1_, w1_ + w2_, 0.5).pvalue)
               for (m1, m2), (w1_, w2_) in cnt.items() if w1_ + w2_ >= 5]
        res = pd.DataFrame(res).sort_values("p_raw").reset_index(drop=True)
        k = len(res)
        res["p_holm"] = np.maximum.accumulate([min((k - i) * p, 1.0) for i, p in enumerate(res.p_raw)])
        test_rows.append(res)
        print(f"{name} {t:10s}: {k} pairs tested, {int((res.p_holm < 0.05).sum())} significant after Holm correction")
pd.concat(test_rows).to_csv(OUT / "pairwise_tests.csv", index=False)
