#!/usr/bin/env python
"""
Evaluation of the selected models against the source documents (Section 5.1.3 and Table 8 of the paper;
Supplementary Material B, Section B12 and Table B11).

Samples (source_validation/samples.csv, built by make_samples.py):
  * objectives: generative objectives of Qwen-3-32B for the 30 tenders of the pairwise evaluation;
  * requirements: outputs of Mixtral-8x22B for the three categories on 30 tenders drawn at random from the
    1,000 insider tenders of the requirements set (90 cases).
Annotations (annotations/source_validation/{objectives,requirements}/A1.xlsx, A2.xlsx; sheet "Anotación";
row keys in key.csv). Each case is labeled independently by two annotators:
  evidencia_en_documento  the document contains the requested information (Sí / No)
  se_abstiene             the model abstains (Sí / No)
  soporte                 Soportado / Parcialmente soportado / No soportado (No aplica if it abstains)
  omision_material        essential information is omitted (Sí / No; No aplica if it abstains)
Two consistency rules are applied before the analysis:
  1. support and omission "No aplica" with se_abstiene = No  ->  se_abstiene = Sí (the output is an abstention);
  2. no evidence, a returned output, and omission "No aplica"  ->  omission = No (nothing to omit).
Shares (supported, partially supported, not supported, omission) are percentages of the returned outputs of
each annotator. Table 8 reports the mean of the two annotators with a 95% percentile bootstrap interval over
tenders (2,000 resamples, seed 42; all the cases of a tender are resampled together). Agreement: Cohen's kappa
over all cases.

Outputs: source_validation/results/table8_source_validation.csv, tableB11_per_annotator.csv, kappa.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ANN = HERE.parent / "annotations" / "source_validation"
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
COLS = {"evidencia_en_documento": "evidence", "se_abstiene": "abstains", "soporte": "support",
        "omision_material": "omission"}
SHARES = [("supported", "support", "Soportado"), ("partially_supported", "support", "Parcialmente soportado"),
          ("not_supported", "support", "No soportado"), ("omission", "omission", "Sí")]
CATS = {"Adjudicación": "Award criteria", "Solvencia": "Solvency", "Condiciones especiales": "Special conditions"}
B, SEED = 2000, 42


def load(module):
    key = pd.read_csv(ANN / module / "key.csv")
    out, changed = {}, {}
    for a in ("A1", "A2"):
        d = pd.read_excel(ANN / module / f"{a}.xlsx", sheet_name="Anotación")[list(COLS)].rename(columns=COLS)
        d = d.astype(str).apply(lambda c: c.str.strip())
        r1 = (d.support == "No aplica") & (d.omission == "No aplica") & (d.abstains == "No")
        d.loc[r1, "abstains"] = "Sí"
        r2 = (d.evidence == "No") & (d.abstains == "No") & (d.omission == "No aplica")
        d.loc[r2, "omission"] = "No"
        changed[a] = int(r1.sum() + r2.sum())
        out[a] = pd.concat([key, d], axis=1)
    return out, changed


def share(d, col, val):
    r = d[d.abstains == "No"]
    return 100 * (r[col] == val).mean() if len(r) else np.nan


rows8, rows11, rowsk = [], [], []
for module in ("objectives", "requirements"):
    A, changed = load(module)
    print(f"{module}: labels changed by the consistency rules: {changed}")
    unit = "id" if module == "objectives" else "tender"
    tenders = list(dict.fromkeys(A["A1"][unit]))
    groups = [np.where(A["A1"][unit].values == t)[0] for t in tenders]
    # Table 8: mean of the two annotators, bootstrap over tenders
    for name, col, val in SHARES:
        point = np.mean([share(A[a], col, val) for a in A])
        rng = np.random.default_rng(SEED)
        v = []
        for _ in range(B):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            v.append(np.mean([share(A[a].iloc[idx], col, val) for a in A]))
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        rows8.append(dict(module=module, measure=name, mean_pct=point, ci_lo=lo, ci_hi=hi))
    rows8.append(dict(module=module, measure="returned",
                      mean_pct=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                      note=" / ".join(f"{a}: {(A[a].abstains == 'No').sum()}/{len(A[a])}" for a in A)))
    # Table B11: per annotator (and per category for requirements)
    subsets = [("all", slice(None))] if module == "objectives" else \
        [(CATS[c], A["A1"].category.values == c) for c in CATS] + [("all", slice(None))]
    for label, sel in subsets:
        for a in A:
            d = A[a][sel]
            row = dict(module=module, subset=label, annotator=a, returned=f"{(d.abstains == 'No').sum()}/{len(d)}")
            row.update({name: share(d, col, val) for name, col, val in SHARES})
            row["no_evidence"] = int((d.evidence == "No").sum())
            row["abstains_without_evidence"] = int(((d.evidence == "No") & (d.abstains == "Sí")).sum())
            rows11.append(row)
    for c in COLS.values():
        rowsk.append(dict(module=module, label=c, kappa=cohen_kappa_score(A["A1"][c], A["A2"][c])))

T8 = pd.DataFrame(rows8); T8.to_csv(OUT / "table8_source_validation.csv", index=False)
T11 = pd.DataFrame(rows11); T11.to_csv(OUT / "tableB11_per_annotator.csv", index=False)
TK = pd.DataFrame(rowsk); TK.to_csv(OUT / "kappa.csv", index=False)
pd.set_option("display.width", 200)
print("\n== Table 8 (mean of the two annotators, % of returned outputs, 95% bootstrap interval)")
print(T8.round(1).to_string(index=False))
print("\n== Table B11 (per annotator)")
print(T11.round(0).to_string(index=False))
print("\n== Cohen's kappa")
print(TK.pivot(index="module", columns="label", values="kappa").round(2).to_string())
