#!/usr/bin/env python
"""
Fig. 4 of the paper: human preference (pooled points per comparison) versus median latency per tender,
for extractive and generative objectives. Bars span the interquartile range of the latency.

Inputs: annotations/objective_extraction/ (19 tenders in the extractive task, 30 in the generative task),
        cost/results/timing_merged_llm.csv (timing_summary.py)
Outputs: cost/results/fig4_cost_quality.{pdf,png}, cost/results/cost_quality.csv
"""
import re, sys
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parent / "human_evaluation" / "objective"))
from pairs import SHORT, load_comparisons  # noqa: E402

d = load_comparisons()   # 19 tenders in the extractive task, 30 in the generative task
H = {}
for t, g in d.groupby("task_type"):
    p, n = {}, {}
    for a, b, l1, l2 in g[["a", "b", "l1", "l2"]].itertuples(index=False):
        a, b = SHORT.get(a, a), SHORT.get(b, b)
        for l in (l1, l2):
            for m in (a, b): n[m] = n.get(m, 0) + 1; p.setdefault(m, 0)
            if l == "A es mejor": p[a] += 3
            elif l == "B es mejor": p[b] += 3
            else: p[a] += 1; p[b] += 1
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
       ("extractive", "qwen3-32b"): D, ("generative", "qwen3-32b"): L, ("generative", "mixtral-8x22b"): D,
       ("generative", "gpt-4o-mini"): U, ("generative", "qwen3-8b"): R, ("generative", "mistral-7b"): D,
       ("generative", "llama4-16x17b"): (10, 14, "left"), ("generative", "gemma2-9b"): R, ("generative", "llama3.1-8b"): R,
       ("generative", "gemma3-4b"): D, ("generative", "falcon"): R}
LEADER = {("generative", "llama4-16x17b")}   # label moved away from the cluster, joined by a line
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, t in zip(axes, ["extractive", "generative"]):
    s = S[S.task == t]
    ax.errorbar(s["50%"], s.ppc, xerr=[s["50%"] - s["25%"], s["75%"] - s["50%"]], fmt="none", ecolor=C[t], alpha=.5, lw=1.5)
    ax.scatter(s["50%"], s.ppc, s=55, c=C[t], marker=MK[t], edgecolor="white", linewidth=1, zorder=3)
    for _, r in s.iterrows():
        name = re.sub(r"(\d)x(\d)", "\\1\u00d7\\2", r.m)
        lab = f"{name} ({'API' if np.isnan(r['size_gb']) else f'{r.size_gb:g} GB'})"
        dx, dy, ha = OFF[(t, r.m)]
        if (t, r.m) in LEADER:
            ax.annotate(lab, (r["50%"], r.ppc), xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color="#333",
                        ha=ha, va="center", arrowprops=dict(arrowstyle="-", color="#777", lw=0.8, shrinkA=2, shrinkB=3))
            continue
        x = r["75%"] if ha == "left" else r["25%"] if ha == "right" else r["50%"]
        ax.annotate(lab, (x, r.ppc), xytext=(dx * 0.6, dy), textcoords="offset points", fontsize=10.5, color="#333", ha=ha, va="center")
    ax.set_xscale("log"); ax.set_title(t.capitalize()); ax.set_xlabel("Median latency per tender (s, log scale)")
    ax.grid(alpha=.25, which="both"); ax.set_xlim(0.4, 150); ax.set_ylim(0.2, 2.4)
axes[0].set_ylabel("Human points per comparison")
fig.tight_layout()
fig.savefig(RES / "fig4_cost_quality.png", dpi=200); fig.savefig(RES / "fig4_cost_quality.pdf")
print("written to", RES)
