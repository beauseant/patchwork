"""
Check that the context selection of the Objective Extraction module at commit 0c6a827 is deterministic
(Supplementary Material B, Section B1): for the 19 tenders of the human evaluation, the number of selected
chunks, the number of nodes, and the anchor flags of a new run (prep_times.csv written by
cost/timing_run.py) are compared with those stored in the results of the paper run.

Usage (from ponte_experiments/):
    python verification/check_telemetry.py
Output: verification/paper_vs_new_telemetry_19.csv
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
df = pd.read_parquet(ROOT / "data/model_outputs/objective/insiders_outsiders_500_500.parquet_mistral-7b.parquet")
if "place_id" not in df.columns:
    df = df.reset_index()
new = pd.read_csv(HERE / "prep_times_19.csv")
cols = ["place_id", "context_length", "total_nodes", "regex_anchor_found", "retriever_anchor_found", "bm25_used"]
old = df[df["place_id"].astype(str).isin(new["place_id"])][cols]
print("tenders found in the results of the paper run:", len(old))
m = old.merge(new[["place_id", "n_chunks", "total_nodes", "regex_anchor_found", "retriever_anchor_found"]],
              on="place_id", suffixes=("_paper", "_new"))
m["same_chunks"] = m["context_length"] == m["n_chunks"]
m["same_nodes"] = m["total_nodes_paper"] == m["total_nodes_new"]
m["same_regex"] = m["regex_anchor_found_paper"] == m["regex_anchor_found_new"]
m["same_retr"] = m["retriever_anchor_found_paper"] == m["retriever_anchor_found_new"]
pd.set_option("display.width", 250)
print(m.drop(columns="place_id").to_string())
print("\nmatches:", m[["same_chunks", "same_nodes", "same_regex", "same_retr"]].sum().to_dict(), "of", len(m))
m.to_csv(HERE / "paper_vs_new_telemetry_19.csv", index=False)
