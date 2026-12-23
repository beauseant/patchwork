#!/usr/bin/env python
"""
Alignment between automatic metrics and human judgments on Objective Extraction (Table 5 of the paper;
Supplementary Material B, Table B3).

Human-evaluated tenders: 19 in the extractive task and 30 in the generative task (29 of them have a
reference objective). Reference objectives: 39 tenders (blocks 1-2) for the extractive task and 49
(blocks 1-3) for the generative task.

Model level: Kendall's tau_b between the pooled human points per comparison (both annotators) and the
per-model median metric, on
  * the human-evaluated tenders, with the title and with the reference objective as reference (main);
  * the 1,000 tenders of the evaluation sample, with the title as reference (robustness);
  * all the tenders with a reference objective (robustness).
Medians are taken over the tenders in which all ten models return an output.
Instance level: consensus comparisons (both annotators prefer the same output) in the human-evaluated
tenders with a reference objective; share in which the metric scores the preferred output higher (ties
of the metric excluded).

95% intervals: bootstrap over tenders (2,000 resamples, seed 42 for each cell). Human points are
recomputed from the resampled human-evaluated tenders; medians are recomputed from the same resample
in the main columns, and from an independent resample of the 1,000 tenders or of the tenders with a
reference objective in the robustness columns. Significance: model level, two-sided Kendall test with
p < 0.05 and interval excluding 0; instance level, interval excluding 50%.

Inputs (relative to ponte_experiments/):
  annotations/objective_extraction/ (via human_evaluation/objective/pairs.py)
  automatic_metrics/results/metrics_title_gold_49docs.csv   (metrics_vs_references.py)
  automatic_metrics/results/title_metrics_1000.csv          (title_metrics_1000.py)
Outputs: automatic_metrics/results/table5_model_level.csv, table5_instance_level.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parent / "human_evaluation" / "objective"))
from pairs import load_comparisons  # noqa: E402

TASKS = ["generative", "extractive"]
METRICS = ["rougeL_f1", "bert_f1", "token_f1", "len_words"]
LAB = {"A es mejor": 1, "B es mejor": -1, "Ambos son malos": 0}
B, SEED = 2000, 42

d = load_comparisons()
M = sorted(set(d.a) | set(d.b)); IX = {m: i for i, m in enumerate(M)}
G = pd.read_csv(RES / "metrics_title_gold_49docs.csv")
T = pd.read_csv(RES / "title_metrics_1000.csv").set_index("place_id")
REF_DOCS = {"extractive": sorted(G[G.block < 3].place_id.unique()), "generative": sorted(G.place_id.unique())}


def points(sub):
    """Total points and comparisons per model (arrays indexed like M)."""
    p, n = np.zeros(len(M)), np.zeros(len(M))
    for a, b, l1, l2 in sub[["a", "b", "l1", "l2"]].itertuples(index=False):
        for l in (l1, l2):
            n[IX[a]] += 1; n[IX[b]] += 1
            if l == "A es mejor": p[IX[a]] += 3
            elif l == "B es mejor": p[IX[b]] += 3
            else: p[IX[a]] += 1; p[IX[b]] += 1
    return p, n


def title_matrix(t, met, docs):
    return T.loc[list(docs), [f"{m}_{t}_{met}" for m in M]].to_numpy(float)


def ref_matrix(t, met, docs):
    W = G[G.task == t].pivot(index="place_id", columns="model", values=f"{met}|gold")
    return W.reindex(list(docs))[M].to_numpy(float)


def tau(h, X):
    X = X[~np.isnan(X).any(axis=1)]
    return kendalltau(h, np.median(X, axis=0))


star = lambda p, lo, hi: "*" if p < 0.05 and (lo > 0 or hi < 0) else ""
rows, irows = [], []
for t in TASKS:
    sub = d[d.task_type == t]
    hdocs = list(d[d.batch == "original"].place_id.unique()) + \
        ([p for p in sub.place_id.unique() if p not in set(d[d.batch == "original"].place_id)])
    hdocs = [p for p in hdocs if p in set(sub.place_id)]
    per = {p: points(g) for p, g in sub.groupby("place_id")}
    P = np.array([per[p][0] for p in hdocs]); N = np.array([per[p][1] for p in hdocs])

    def draw_h(rng):
        return rng.integers(0, len(hdocs), len(hdocs))

    H = P.sum(0) / N.sum(0)
    for met in METRICS:
        cells = {"title_human": (title_matrix(t, met, hdocs), None),
                 "title_1000": (title_matrix(t, met, T.index), "independent")}
        if met != "len_words":
            cells["reference_human"] = (ref_matrix(t, met, hdocs), None)
            cells["reference_all"] = (ref_matrix(t, met, REF_DOCS[t]), "independent")
        for col, (X, mode) in cells.items():
            k = tau(H, X)
            rng = np.random.default_rng(SEED); v = []
            for _ in range(B):
                i = draw_h(rng)
                j = i if mode is None else rng.integers(0, len(X), len(X))
                v.append(tau(P[i].sum(0) / N[i].sum(0), X[j]).statistic)
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            n_docs = int((~np.isnan(X).any(axis=1)).sum())
            rows.append(dict(metric=met, task=t, column=col, n_tenders=n_docs, tau_b=k.statistic, p=k.pvalue,
                             ci_lo=lo, ci_hi=hi, significant=bool(star(k.pvalue, lo, hi))))

    # instance level: metric values from metrics_title_gold_49docs.csv (human-evaluated tenders with a
    # reference objective: 19 in the extractive task, 29 in the generative task)
    cons = sub[(sub.l1 == sub.l2) & sub.l1.isin(["A es mejor", "B es mejor"])]
    for met in METRICS:
        for ref in (["title", "reference"] if met != "len_words" else ["-"]):
            col = met if met == "len_words" else f"{met}|{'gold' if ref == 'reference' else 'title'}"
            V = G[G.task == t].set_index(["place_id", "model"])[col]
            val = lambda p, m: V.get((p, m), np.nan)
            sign = np.array([np.sign(val(p, a) - val(p, b)) for p, a, b in zip(cons.place_id, cons.a, cons.b)])
            hit = np.where(np.isnan(sign) | (sign == 0), np.nan, (sign == cons.l1.map(LAB).values).astype(float))
            pos = {p: np.where(cons.place_id.values == p)[0] for p in hdocs}
            share = lambda idx: np.nanmean(np.concatenate([hit[pos[hdocs[i]]] for i in idx]))
            pt = 100 * np.nanmean(hit)
            rng = np.random.default_rng(SEED)
            v = [100 * share(draw_h(rng)) for _ in range(B)]
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            irows.append(dict(metric=met, reference=ref, task=t, n_consensus=len(cons),
                              n_compared=int((~np.isnan(hit)).sum()), agreement_pct=pt, ci_lo=lo, ci_hi=hi,
                              significant=bool(lo > 50 or hi < 50)))

R = pd.DataFrame(rows); R.to_csv(RES / "table5_model_level.csv", index=False)
R["v"] = R.apply(lambda r: f"{r.tau_b:+.3f}{'*' if r.significant else ''} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]", axis=1)
print("== Table 5, model level (Kendall's tau_b [95% bootstrap interval])")
print(R.pivot_table(index=["metric", "task"], columns="column", values="v", aggfunc="first")
      [["title_human", "reference_human", "title_1000", "reference_all"]].to_string())
I = pd.DataFrame(irows); I.to_csv(RES / "table5_instance_level.csv", index=False)
I["v"] = I.apply(lambda r: f"{r.agreement_pct:.1f}{'*' if r.significant else ''} [{r.ci_lo:.1f}, {r.ci_hi:.1f}] "
                           f"(n={r.n_compared})", axis=1)
print("\n== Table 5, instance level (agreement with the consensus human winner, %)")
print(I.pivot_table(index=["metric", "reference"], columns="task", values="v", aggfunc="first").to_string())
