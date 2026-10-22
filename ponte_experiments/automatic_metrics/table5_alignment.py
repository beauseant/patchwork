#!/usr/bin/env python
"""
Alignment between automatic metrics and human judgments on Objective Extraction (Table 5 of the paper;
Supplementary Material B, Table B3).

Model level: Kendall's tau_b between the pooled human points per comparison (both annotators) and the
per-model median metric, on
  * the 19 human-evaluated tenders, with the title and with the reference objective as reference (main);
  * the 1,000 tenders of the evaluation sample, with the title as reference (robustness);
  * the 39 tenders with reference objectives (robustness).
Medians are taken over the tenders in which all ten models return an output.
Instance level: comparisons in which both annotators prefer the same output; share in which the metric
scores the preferred output higher (ties of the metric excluded); two-sided binomial test against 50%.

Inputs (relative to ponte_experiments/):
  annotations/objective_extraction/{Selected_Comparisons.csv, A1.jsonl, A2.jsonl}
  automatic_metrics/results/metrics_title_gold_39docs.csv   (metrics_vs_references.py)
  automatic_metrics/results/title_metrics_1000.csv          (title_metrics_1000.py)
Outputs: automatic_metrics/results/table5_model_level.csv, table5_instance_level.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kendalltau

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ANN = ROOT / "annotations" / "objective_extraction"
RES = HERE / "results"
ALIAS = {"falcon": "falcon3-10b-instruct-fp16", "gpt-4o-mini": "gpt-4o-mini-2024-07-18"}
TASKS = ["generative", "extractive"]
METRICS = ["rougeL_f1", "bert_f1", "token_f1", "len_words"]
LAB = {"A es mejor": 1, "B es mejor": -1, "Ambos son malos": 0}


def load_labels(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        recs = json.loads(text); recs = recs if isinstance(recs, list) else [recs]
    except json.JSONDecodeError:
        recs = [json.loads(l) for l in text.splitlines() if l.strip()]
    out = {}
    for r in recs:
        sel = r.get("label_annotations", {}).get("selected_model", {})
        lab = next(iter(sel)) if isinstance(sel, dict) and sel else sel if isinstance(sel, str) else None
        if lab in LAB:
            out[str(r.get("id") or r.get("place_id"))] = lab
    return out


d = pd.read_csv(ANN / "Selected_Comparisons.csv"); d["id"] = d.id.astype(str)
d["a"] = d.item_a_model.map(lambda m: ALIAS.get(m, m)); d["b"] = d.item_b_model.map(lambda m: ALIAS.get(m, m))
d["l1"] = d.id.map(load_labels(ANN / "A1.jsonl")); d["l2"] = d.id.map(load_labels(ANN / "A2.jsonl"))
M = sorted(set(d.a) | set(d.b))


def ppc(sub):
    p, n = pd.Series(0.0, index=M), pd.Series(0.0, index=M)
    for a, b, l1, l2 in sub[["a", "b", "l1", "l2"]].itertuples(index=False):
        for l in (l1, l2):
            n[a] += 1; n[b] += 1
            if l == "A es mejor": p[a] += 3
            elif l == "B es mejor": p[b] += 3
            else: p[a] += 1; p[b] += 1
    return p / n


H = {t: ppc(d[d.task_type == t]) for t in TASKS}
G = pd.read_csv(RES / "metrics_title_gold_39docs.csv")
T = pd.read_csv(RES / "title_metrics_1000.csv")
s19, s39 = set(G[G.block == 1].place_id), set(G.place_id)


def med_39(t, met, ref, docs):
    col = met if met == "len_words" else f"{met}|{ref}"
    return G[(G.task == t) & G.place_id.isin(docs)].pivot(index="place_id", columns="model", values=col)[M].dropna().median()


def med_1000(t, met):
    W = T[[f"{m}_{t}_{met}" for m in M]].dropna(); W.columns = M
    return W.median()


star = lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
rows = []
for met in METRICS:
    for t in TASKS:
        cols = {"title_19": med_39(t, met, "title", s19), "title_1000": med_1000(t, met)}
        if met != "len_words":
            cols.update({"reference_19": med_39(t, met, "gold", s19), "reference_39": med_39(t, met, "gold", s39)})
        for c, mm in cols.items():
            k = kendalltau(H[t][M], mm[M])
            rows.append(dict(metric=met, task=t, column=c, tau_b=k.statistic, p=k.pvalue))
R = pd.DataFrame(rows); R.to_csv(RES / "table5_model_level.csv", index=False)
R["v"] = R.apply(lambda r: f"{r.tau_b:+.3f}{star(r.p)}", axis=1)
print("== Table 5, model level (Kendall's tau_b)")
print(R.pivot_table(index=["metric", "task"], columns="column", values="v", aggfunc="first")
      [["title_19", "reference_19", "title_1000", "reference_39"]].to_string())

# instance level
V = G.set_index(["place_id", "model", "task"])
d["cons"] = np.where(d.l1 == d.l2, d.l1.map(LAB), np.nan)
rows = []
for met in METRICS:
    for ref in (["title", "gold"] if met != "len_words" else ["-"]):
        col = met if met == "len_words" else f"{met}|{ref}"
        va = np.array([V.at[(p, a, t), col] for p, a, t in zip(d.place_id, d.a, d.task_type)])
        vb = np.array([V.at[(p, b, t), col] for p, b, t in zip(d.place_id, d.b, d.task_type)])
        sign = np.sign(va - vb)
        for t in TASKS:
            m = (d.task_type == t).values & d.cons.isin([1, -1]).values & ~np.isnan(sign)
            n = int(m.sum()); ties = int(((sign == 0) & m).sum()); k = int(((sign == d.cons.values) & m).sum())
            rows.append(dict(metric=met, reference=ref.replace("gold", "reference"), task=t, n_consensus=n, ties=ties,
                             agreement_pct=100 * k / (n - ties), p=binomtest(k, n - ties, 0.5).pvalue))
I = pd.DataFrame(rows); I.to_csv(RES / "table5_instance_level.csv", index=False)
I["v"] = I.apply(lambda r: f"{r.agreement_pct:.1f}{star(r.p)} (n={r.n_consensus - r.ties})", axis=1)
print("\n== Table 5, instance level (agreement with the consensus human winner, %)")
print(I.pivot_table(index=["metric", "reference"], columns="task", values="v", aggfunc="first").to_string())
