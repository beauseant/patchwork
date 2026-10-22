#!/usr/bin/env python
"""
Fig. 4 of the paper: human preference (pooled points per comparison) versus median latency per tender,
for extractive and generative objectives. Bars span the interquartile range of the latency.

Inputs: annotations/objective_extraction/, cost/results/timing_merged_llm.csv (timing_summary.py)
Outputs: cost/results/fig4_cost_quality.{pdf,png}, cost/results/cost_quality.csv
"""
import json
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ANN = HERE.parent / "annotations" / "objective_extraction"
RES = HERE / "results"
LABELS = ["A es mejor", "B es mejor", "Ambos son malos"]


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
        if lab in LABELS:
            out[str(r.get("id") or r.get("place_id"))] = lab
    return out


d = pd.read_csv(ANN / "Selected_Comparisons.csv"); d["id"] = d.id.astype(str)
d["l1"] = d.id.map(load_labels(ANN / "A1.jsonl")); d["l2"] = d.id.map(load_labels(ANN / "A2.jsonl"))
H = {}
for t, g in d.groupby("task_type"):
    p, n = {}, {}
    for _, r in g.iterrows():
        for l in (r.l1, r.l2):
            for m in (r.item_a_model, r.item_b_model): n[m] = n.get(m, 0) + 1; p.setdefault(m, 0)
            if l == "A es mejor": p[r.item_a_model] += 3
            elif l == "B es mejor": p[r.item_b_model] += 3
            else: p[r.item_a_model] += 1; p[r.item_b_model] += 1
    H[t] = {m: p[m] / n[m] for m in p}
T = pd.read_csv(RES / "timing_merged_llm.csv")
MAP = {"falcon3:10b-instruct-fp16": "falcon", "gemma2:9b": "gemma2-9b", "gemma3:4b": "gemma3-4b", "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
       "llama3.1:8b": "llama3.1-8b", "llama4:16x17b": "llama4-16x17b", "mistral:7b": "mistral-7b", "mixtral:8x22b": "mixtral-8x22b",
       "qwen3:32b": "qwen3-32b", "qwen3:8b": "qwen3-8b"}
SIZE = {"falcon": 20, "gemma2-9b": 5.4, "gemma3-4b": 3.4, "gpt-4o-mini": np.nan, "llama3.1-8b": 4.9, "llama4-16x17b": 67,
        "mistral-7b": 4.4, "mixtral-8x22b": 79, "qwen3-32b": 20, "qwen3-8b": 5.2}   # GB, from `ollama list`
T["m"] = T.model.map(MAP)
assert set(T.m) == set(H["generative"])
S = T.groupby(["m", "task"]).wall_s.describe(percentiles=[.25, .5, .75, .9]).reset_index()
S["ppc"] = [H[t][m] for m, t in zip(S.m, S.task)]; S["size_gb"] = S.m.map(SIZE)
S.to_csv(RES / "cost_quality.csv", index=False)
print(S[["m", "task", "50%", "25%", "75%", "ppc", "size_gb"]].round(2).to_string(index=False))
C = {"extractive": "#2a78b5", "generative": "#d1683c"}; MK = {"extractive": "o", "generative": "s"}
mpl.rcParams.update({"font.size": 13, "pdf.fonttype": 42})
R, L, U, D = (8, 0, "left"), (-8, 0, "right"), (0, 12, "center"), (0, -12, "center")
OFF = {("extractive", "mistral-7b"): R, ("extractive", "gemma2-9b"): R, ("extractive", "llama3.1-8b"): (-14, 12, "center"),
       ("extractive", "gpt-4o-mini"): D, ("extractive", "mixtral-8x22b"): R, ("extractive", "falcon"): R,
       ("extractive", "llama4-16x17b"): D, ("extractive", "gemma3-4b"): (10, -12, "center"), ("extractive", "qwen3-8b"): D,
       ("extractive", "qwen3-32b"): D, ("generative", "qwen3-32b"): L, ("generative", "mixtral-8x22b"): U,
       ("generative", "gpt-4o-mini"): R, ("generative", "qwen3-8b"): R, ("generative", "mistral-7b"): L,
       ("generative", "llama4-16x17b"): R, ("generative", "gemma2-9b"): R, ("generative", "llama3.1-8b"): R,
       ("generative", "gemma3-4b"): U, ("generative", "falcon"): R}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, t in zip(axes, ["extractive", "generative"]):
    s = S[S.task == t]
    ax.errorbar(s["50%"], s.ppc, xerr=[s["50%"] - s["25%"], s["75%"] - s["50%"]], fmt="none", ecolor=C[t], alpha=.5, lw=1.5)
    ax.scatter(s["50%"], s.ppc, s=55, c=C[t], marker=MK[t], edgecolor="white", linewidth=1, zorder=3)
    for _, r in s.iterrows():
        lab = f"{r.m} ({'API' if np.isnan(r['size_gb']) else f'{r.size_gb:g} GB'})"
        dx, dy, ha = OFF[(t, r.m)]
        x = r["75%"] if ha == "left" else r["25%"] if ha == "right" else r["50%"]
        ax.annotate(lab, (x, r.ppc), xytext=(dx * 0.6, dy), textcoords="offset points", fontsize=10.5, color="#333", ha=ha, va="center")
    ax.set_xscale("log"); ax.set_title(t.capitalize()); ax.set_xlabel("Median latency per tender (s, log scale)")
    ax.grid(alpha=.25, which="both"); ax.set_xlim(0.4, 150); ax.set_ylim(0.2, 2.4)
axes[0].set_ylabel("Human points per comparison")
fig.tight_layout()
fig.savefig(RES / "fig4_cost_quality.png", dpi=200); fig.savefig(RES / "fig4_cost_quality.pdf")
print("written to", RES)
