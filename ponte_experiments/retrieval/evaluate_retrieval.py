#!/usr/bin/env python
"""
Corpus-level evaluation of the three retrieval strategies (Appendix D and Table 13 of the paper).

1. Query selection (fixed rule, applied before running any retrieval): for each of the 17 topics of the
   CPV 79 topic model, the candidate query with the largest number of matching tender titles in the corpus
   (column pliegos_titulo_estimados of queries/consultas_candidatas.xlsx), plus the next candidate of the
   three topics with the most candidates: 20 queries.
2. Judgments (judgments/A1.xlsx, A2.xlsx, sheet "Anotación"): the top-10 lists of the three strategies were
   pooled per query, deduplicated, and shuffled; each pair (need, tender) is graded 2 (relevant),
   1 (partially relevant), or 0 (not relevant). Each annotator judged a different subset of queries and four
   queries were judged by both; for those pairs the mean grade is used.
3. Metrics per query and strategy: P@10 (share of the top 10 with grade >= 1), P@10_2 (grade 2), nDCG@10
   (gain 2^g - 1, ideal ranking built from all judged tenders of the query), and MRR (first result with
   grade >= 1). Means over the 20 queries with 95% percentile bootstrap intervals over queries
   (2,000 resamples, seed 42 for each cell). Values are rounded half up to two decimals.

Inputs: queries/consultas_candidatas.xlsx, results/results.csv, judgments/A1.xlsx, judgments/A2.xlsx
Outputs: results/selected_queries.csv, results/per_query_metrics.csv, results/table13_retrieval.csv
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MODES = ["keyword", "semantic", "thematic"]
METRICS = {"p10": "P@10", "p10_2": "P@10_2", "ndcg10": "nDCG@10", "mrr": "MRR"}

# ------------------------------------------------------------------ 1. query selection
Q = pd.read_excel(HERE / "queries" / "consultas_candidatas.xlsx", sheet_name="Consultas")
g = Q.sort_values(["topico_tematico", "pliegos_titulo_estimados", "qid"], ascending=[True, False, True])
first = g.groupby("topico_tematico").head(1)
largest = Q.topico_tematico.value_counts().sort_values(ascending=False, kind="stable").head(3).index
second = g.groupby("topico_tematico").nth(1)
SEL = pd.concat([first, second[second.topico_tematico.isin(largest)]]).sort_values("qid")
assert len(SEL) == 20
SEL[["qid", "necesidad", "topico_tematico", "pliegos_titulo_estimados"]].to_csv(RES / "selected_queries.csv", index=False)
need = SEL.set_index("qid").necesidad

# ------------------------------------------------------------------ 2. judgments
def read(path, ann):
    ws = openpyxl.load_workbook(path)["Anotación"]
    rows = [(r[2].value, r[6].hyperlink.target, r[7].value) for r in ws.iter_rows(min_row=2)]
    return pd.DataFrame(rows, columns=["necesidad", "place_id", "grade"]).assign(annotator=ann)


J = pd.concat([read(HERE / "judgments" / "A1.xlsx", "A1"), read(HERE / "judgments" / "A2.xlsx", "A2")])
assert set(J.necesidad) == set(need.values), "the judged queries must be the 20 selected queries"
J["grade"] = J.grade.astype(float)
both = J.pivot_table(index=["necesidad", "place_id"], columns="annotator", values="grade").dropna()
print(f"pairs: {J.groupby(['necesidad', 'place_id']).ngroups}; judged by both: {len(both)} "
      f"({both.index.get_level_values(0).nunique()} queries); same grade: {100 * (both.A1 == both.A2).mean():.0f}%; "
      f"kappa relevant (>=1) vs not: {cohen_kappa_score(both.A1 >= 1, both.A2 >= 1):.2f}")
GRADE = J.groupby(["necesidad", "place_id"]).grade.mean()

# ------------------------------------------------------------------ 3. metrics
R = pd.read_csv(RES / "results.csv")
rows = []
for qid, n in need.items():
    allg = GRADE.loc[n].to_numpy()
    ideal = np.sort(2 ** allg - 1)[::-1][:10]
    idcg = (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
    for mode in MODES:
        top = R[(R.qid == qid) & (R.modo == mode)].sort_values("posicion")
        gr = np.array([GRADE[(n, p)] for p in top.place_id])
        dcg = ((2 ** gr - 1) / np.log2(np.arange(2, len(gr) + 2))).sum()
        rr = next((1 / (i + 1) for i, x in enumerate(gr) if x >= 1), 0.0)
        rows.append(dict(qid=qid, mode=mode, p10=(gr >= 1).mean(), p10_2=(gr == 2).mean(), ndcg10=dcg / idcg, mrr=rr))
P = pd.DataFrame(rows); P.to_csv(RES / "per_query_metrics.csv", index=False)

r2 = lambda v: float(Decimal(str(round(v, 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
out = []
for mode in MODES:
    row = dict(strategy=mode)
    for m, name in METRICS.items():
        x = P[P["mode"] == mode][m].to_numpy()
        rng = np.random.default_rng(42)
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        row[name] = f"{r2(x.mean()):.2f} [{r2(np.percentile(bs, 2.5)):.2f}, {r2(np.percentile(bs, 97.5)):.2f}]"
    out.append(row)
T = pd.DataFrame(out); T.to_csv(RES / "table13_retrieval.csv", index=False)
print(T.to_string(index=False))
first_rel = P[P.p10 > 0].groupby("mode").apply(lambda g: int((g.mrr == 1).sum()), include_groups=False)
print("queries whose first result is relevant:", first_rel.to_dict())
