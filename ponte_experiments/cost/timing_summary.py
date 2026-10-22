#!/usr/bin/env python
"""
Inference cost per tender (Supplementary Material B, Section B8 and Table B4).

Merges the two timing runs of cost/timing_run.py (timing_full_v2: small models; timing_full_v2b: large
models and gpt-4o-mini; same 100 tenders, same machine) and summarizes, per model and task, latency,
prompt and generated tokens, decoding speed, outputs that reached the generation cap, and abstentions.
It also summarizes the model-independent context preparation time.

Usage (from ponte_experiments/):  python cost/timing_summary.py
Outputs: cost/results/timing_merged_llm.csv, cost/results/tableB4_cost.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

RES = Path(__file__).resolve().parent / "results"
d = pd.concat([pd.read_csv(RES / "timing_full_v2/llm_times.csv"), pd.read_csv(RES / "timing_full_v2b/llm_times.csv")], ignore_index=True)
d.to_csv(RES / "timing_merged_llm.csv", index=False)
d["tps"] = d.gen_tokens / d.decode_s
q = lambda p: (lambda s: s.quantile(p))
S = d.groupby(["model", "task"]).agg(
    median_s=("wall_s", "median"), p90_s=("wall_s", q(.9)), max_s=("wall_s", "max"),
    prompt_tokens_median=("prompt_tokens", "median"), prompt_tokens_max=("prompt_tokens", "max"),
    gen_tokens_median=("gen_tokens", "median"), gen_tokens_p90=("gen_tokens", q(.9)),
    tokens_per_s_median=("tps", "median"), prefill_s_median=("prefill_s", "median"), load_s_max=("load_s", "max"),
    capped=("done_reason", lambda s: (s == "length").sum()), abstentions=("abstention", "sum")).round(2)
S.to_csv(RES / "tableB4_cost.csv")
pd.set_option("display.width", 250)
print(S.to_string())
print("\nmax prompt tokens:", d.prompt_tokens.max(), d.loc[d.prompt_tokens.idxmax(), ["model", "task"]].tolist())
p = pd.read_csv(RES / "timing_full_v2b/prep_times.csv")
print("context preparation: median %.2f s, p90 %.2f s, max %.1f s; document length median %d, max %d characters"
      % (p.prep_s.median(), p.prep_s.quantile(.9), p.prep_s.max(), p.doc_chars.median(), p.doc_chars.max()))
