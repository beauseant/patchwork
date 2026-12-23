#!/usr/bin/env python
"""
Extractive abstention of each model in Objective Extraction (Supplementary Material B, Table B2).

The extractor answers "/" when the selected context does not contain the objective. Shares are computed over
the 984 tenders of the evaluation sample whose technical specification could be downloaded
(resultado_tecnico == "Descargado correctamente"); the other 16 are discarded by the deployed system before
processing. No model abstains in the generative task.

Inputs: data/evaluation_sample/insiders_outsiders_500_500.parquet, data/model_outputs/objective/*.parquet
Output: automatic_metrics/results/tableB2_extractive_abstention.csv
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ev = pd.read_parquet(ROOT / "data" / "evaluation_sample" / "insiders_outsiders_500_500.parquet",
                     columns=["place_id", "resultado_tecnico"])
ok = set(ev[ev.resultado_tecnico == "Descargado correctamente"].place_id)
rows, any_abst, gen_abst = [], set(), 0
for f in sorted((ROOT / "data" / "model_outputs" / "objective").glob("*.parquet")):
    model = re.sub(r".*parquet_(.*)\.parquet", r"\1", f.name)
    o = pd.read_parquet(f, columns=["place_id", "extractive_objective", "generative_objective"])
    o = o[o.place_id.isin(ok)]
    abst = o.extractive_objective.fillna("").str.strip().eq("/")
    any_abst |= set(o.place_id[abst])
    gen_abst += int(o.generative_objective.fillna("").str.strip().eq("/").sum())
    rows.append(dict(model=model, tenders=len(o), extractive_abstentions=int(abst.sum()),
                     extractive_abstention_pct=100 * abst.mean()))
T = pd.DataFrame(rows)
T.to_csv(ROOT / "automatic_metrics" / "results" / "tableB2_extractive_abstention.csv", index=False)
print(T.round(1).to_string(index=False))
print(f"tenders with at least one extractive abstention: {len(any_abst)}; generative abstentions: {gen_abst}")
