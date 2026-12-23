#!/usr/bin/env python
"""
Retrieval quality of the context-selection step against the annotated evidence passages (Appendix C.1,
Table 11 of the paper).

Units: retrieved = chunks of the context (before translation); relevant = annotated evidence spans.
  span retrieved : >= 50% of the span's word trigrams occur in the context (unigrams if the span has < 3 words)
  chunk relevant : >= 50% of the trigrams of at least one relevant span occur in that chunk
  recall    = retrieved spans / relevant spans      (per tender)
  precision = relevant chunks / chunks of the context (per tender)
  F1        = harmonic mean (per tender); all three are then averaged over tenders.
Two relevance sets: object spans only, and all spans (object, description, justification, other).
Differences with P: paired bootstrap over tenders (10,000 resamples, seed 42); * = 95% interval excludes zero.

Inputs: ablation/results/contexts.jsonl (ablation_run.py), data/reference_objectives/block{1,2}.xlsx (sheet "spans")
Outputs: ablation/results/retrieval_per_tender.csv, ablation/results/table11_retrieval.csv
"""
from pathlib import Path
import re
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "data" / "reference_objectives"
RES = HERE / "results"
VARS = ["P", "P-anchor", "P-rerank", "P-half", "P-double", "D", "B"]

C = pd.read_json(RES / "contexts.jsonl", lines=True); C["place_id"] = C.place_id.astype(str)
books = [REF / "block1.xlsx", REF / "block2.xlsx"]
o = pd.concat([pd.read_excel(f, sheet_name="objetivos")[["doc_id", "place_id"]] for f in books]); o["place_id"] = o.place_id.astype(str)
S = pd.concat([pd.read_excel(f, sheet_name="spans").dropna(subset=["span_text"]) for f in books]).merge(o, on="doc_id")
tok = lambda t: re.findall(r"\w+", str(t).lower())


def grams(t):
    w = tok(t)
    return set(zip(w, w[1:], w[2:])) if len(w) >= 3 else set((x,) for x in w)


def frac(g, text_g3, text_g1):
    if not g: return 0.0
    ref = text_g3 if len(next(iter(g))) == 3 else text_g1
    return len(g & ref) / len(g)


rows = []
for rel_name, types in [("object", ["objeto"]), ("all", ["objeto", "descripcion", "justificacion", "otro"])]:
    for v in VARS:
        X = C[C.variant == v].set_index("place_id")
        for pid in X.index:
            spans = [g for g in (grams(t) for t in S[(S.place_id == pid) & S.tipo.isin(types)].span_text) if g]
            if not spans: continue
            chunks = list(X.raw_context[pid]); ctx = " \n ".join(chunks)
            cg3, cg1 = grams(ctx), set((x,) for x in tok(ctx))
            rec = np.mean([frac(g, cg3, cg1) >= 0.5 for g in spans])
            relc = [any(frac(g, grams(c), set((x,) for x in tok(c))) >= 0.5 for g in spans) for c in chunks]
            prec = np.mean(relc) if chunks else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
            rows.append(dict(relevance=rel_name, variant=v, place_id=pid, precision=prec, recall=rec, f1=f1,
                             n_chunks=len(chunks), ctx_chars=X.ctx_chars[pid]))   # characters of the context as given to the LLM (chunks joined by the pipeline separator)
R = pd.DataFrame(rows); R.to_csv(RES / "retrieval_per_tender.csv", index=False)
rng = np.random.default_rng(42); out = []
for rel, g in R.groupby("relevance", sort=False):
    n = g.place_id.nunique(); idx = rng.integers(0, n, (10000, n))
    for v in VARS:
        r = dict(relevance=rel, variant=v, n_tenders=n)
        for m in ["precision", "recall", "f1"]:
            W = g.pivot(index="place_id", columns="variant", values=m)
            r[m] = W[v].mean()
            if v != "P":
                dd = (W[v] - W["P"]).values; b = dd[idx].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
                r[m + "_diff"] = f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else "")
        r["chunks_mean"] = g[g.variant == v].n_chunks.mean(); r["ctx_chars_median"] = g[g.variant == v].ctx_chars.median()
        out.append(r)
T = pd.DataFrame(out); T.to_csv(RES / "table11_retrieval.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
for rel, g in T.groupby("relevance", sort=False):
    print("\n== relevance:", rel); print(g.drop(columns="relevance").round(3).to_string(index=False))
