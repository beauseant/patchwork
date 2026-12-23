#!/usr/bin/env python
"""
RAG (context of the pipeline, P) versus full-document prompting (F) (Appendix C.2, Table 12 of the paper).

Mean F1 of ROUGE-L, BERTScore and Token F1 of the objectives against the reference objectives (39 tenders),
paired bootstrap of the difference F - P over tenders (10,000 resamples, seed 42), and median prompt tokens
and latency per tender. Generative task with qwen3:32b and extractive task with mistral:7b.

Inputs: ablation/results/ablation_metrics_{generative,extractive}.csv (ablation_metrics.py) and
        ablation/results/llm_outputs_{generative,extractive}.csv (ablation_run.py)
Output: ablation/results/table12_rag_vs_full.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

RES = Path(__file__).resolve().parent / "results"
rows = []
for name, task in [("qwen-3-32b generative", "generative"), ("mistral-7b extractive", "extractive")]:
    M = pd.read_csv(RES / f"ablation_metrics_{task}.csv"); L = pd.read_csv(RES / f"llm_outputs_{task}.csv")
    M = M[M.variant.isin(["P", "F"])]; L = L[L.variant.isin(["P", "F"])]
    rng = np.random.default_rng(42); n = M.place_id.nunique(); idx = rng.integers(0, n, (10000, n))
    for v in ["P", "F"]:
        r = dict(setting=name, variant=v, n=int((M.variant == v).sum()), abstentions=int(M[M.variant == v].abstention_or_error.sum()))
        for m in ["rougeL_f1", "bert_f1", "token_f1"]:
            W = M.pivot(index="place_id", columns="variant", values=m); r[m] = W[v].mean()
            if v != "P":
                dd = (W[v] - W["P"]).values; b = dd[idx].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
                r[m + "_diff"] = f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else "")
        Lv = L[L.variant == v]
        r["prompt_tokens_median"] = Lv.prompt_tokens.median(); r["latency_s_median"] = Lv.wall_s.median()
        r["hit_length_limit"] = int((Lv.done_reason == "length").sum())
        if v == "F": r["truncated_full_documents"] = int(Lv.full_truncated.sum())
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(RES / "table12_rag_vs_full.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 30)
print(T.round(3).to_string(index=False))
