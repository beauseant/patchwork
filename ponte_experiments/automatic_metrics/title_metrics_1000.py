#!/usr/bin/env python
"""
Automatic metrics of every model output against the tender TITLE on the 1,000 tenders of the
evaluation sample (robustness column "Title (1,000)" of Table 5), computed with the original analysis
code of the paper (experiments/objective_extractor/parse2.py: load_and_merge_parquets). BERTScore and
Token F1 are the values stored by the extractor at commit 0c6a827; ROUGE-L and output length are
computed by parse2.

Usage (from ponte_experiments/):
    python automatic_metrics/title_metrics_1000.py --results data/model_outputs/objective
Output: automatic_metrics/results/title_metrics_1000.csv
"""
import argparse, sys
from pathlib import Path

import matplotlib; matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "objective_extractor"))
import parse2  # noqa: E402  (original analysis code)

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(HERE.parent / "data" / "model_outputs" / "objective"),
                help="folder with one extractor results parquet per model")
ap.add_argument("--out", default=str(HERE / "results" / "title_metrics_1000.csv"))
args = ap.parse_args()
df = parse2.load_and_merge_parquets(args.results)
df.to_csv(args.out, index=False)
print("written", args.out, df.shape)
