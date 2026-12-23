#!/usr/bin/env python
"""
Sensitivity of the comparison between RAG (P) and full-document prompting (F) to truncation and translation
(Supplementary Material B, Section B11 and Table B10).

The full document was truncated to the context window (32,768 tokens) for some tenders (full_truncated in
llm_outputs_*.csv), and the context of P was translated into Spanish for the tenders in Catalan (translated in
contexts.jsonl), whereas the full document is never translated. The difference F - P of each metric against
the reference objectives is recomputed on all 39 tenders and excluding truncated, translated, or both;
mean over tenders and 95% paired bootstrap interval (10,000 resamples, seed 42 for each subset).

Inputs: ablation/results/ablation_metrics_{generative,extractive}.csv, llm_outputs_{generative,extractive}.csv,
        contexts.jsonl
Output: ablation/results/tableB10_rag_vs_full_sensitivity.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
C = pd.DataFrame([json.loads(l) for l in open(RES / "contexts.jsonl")])
translated = set(C[(C.variant == "P") & (C.translated == True)].place_id)  # noqa: E712
rows = []
for name, task in [("qwen-3-32b generative", "generative"), ("mistral-7b extractive", "extractive")]:
    M = pd.read_csv(RES / f"ablation_metrics_{task}.csv"); L = pd.read_csv(RES / f"llm_outputs_{task}.csv")
    truncated = set(L[(L.variant == "F") & (L.full_truncated == True)].place_id)  # noqa: E712
    for subset, excl in [("all", set()), ("without truncated", truncated), ("without translated", translated),
                         ("without both", truncated | translated)]:
        r = dict(setting=name, tenders=subset)
        for m in ["rougeL_f1", "bert_f1", "token_f1"]:
            W = M[M.variant.isin(["P", "F"])].pivot(index="place_id", columns="variant", values=m)
            W = W[~W.index.isin(excl)]
            dd = (W["F"] - W["P"]).values; n = len(dd)
            idx = np.random.default_rng(42).integers(0, n, (10000, n)); b = dd[idx].mean(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            r["n"] = n
            r[m] = f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else "")
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(RES / "tableB10_rag_vs_full_sensitivity.csv", index=False)
pd.set_option("display.width", 220)
print(f"translated tenders: {len(translated)}")
print(T.to_string(index=False))
