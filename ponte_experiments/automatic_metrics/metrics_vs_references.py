#!/usr/bin/env python
"""
Automatic metrics of every model output against TWO references (title and human gold),
computed with the SAME code that produced the paper's numbers:

  * BERT P/R/F1 : bert_score, model_type="xlm-roberta-large", library defaults
                  (default layer, no idf, no baseline rescale). Same as
                  ObjectiveExtractor.get_bert_score in extract.py @ 0c6a827 (Oct 2025).
                  Computed only when the output is non-empty and not "/" (else NaN), as in extract().
  * Token P/R/F1: verbatim copy of ObjectiveExtractor.get_token_overlap_metrics (Oct 2025).
  * ROUGE-L     : rouge_score, use_stemmer=True, scorer.score(reference, candidate),
                  empty output -> "" (score 0), as in parse2.add_rouge_and_lengths.
  * len_words   : str.split() word count, as in parse2.

GATE: before trusting the gold numbers, the script recomputes BERT/Token against the TITLE
and compares them with the values stored in the results/final parquets (written by the
extractor in Oct 2025). Max |diff| is printed; it must be ~0.

Docs: the 49 tenders with reference objectives (block 1 = the 19 tenders of the first-round human evaluation,
block 2 = 20 more, block 3 = 10 of the 11 tenders added to the generative evaluation; the eleventh has no
description of the contract object).
Models: the 10 models of the paper (deepseek-r1-8b is skipped).

Used for Table 5 and Fig. 5 of the paper (reference objectives) and for the title-reference values on
the 39 tenders. Usage (from ponte_experiments/):
  python automatic_metrics/metrics_vs_references.py \
     --results data/model_outputs/objective \
     --gold1   data/reference_objectives/block1.xlsx \
     --gold2   data/reference_objectives/block2.xlsx \
     --gold3   data/reference_objectives/block3.xlsx \
     --out     automatic_metrics/results
"""
import argparse, re
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--gold1", required=True)
ap.add_argument("--gold2", required=True)
ap.add_argument("--gold3", default=None, help="block 3 (second revision): the 11 tenders added to the generative evaluation; rows with annotatable=no are skipped")
ap.add_argument("--out", default="gold_metrics_out")
ap.add_argument("--device", default=None, help="e.g. cuda or cpu (default: bert_score's choice)")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

PAPER_MODELS = ["falcon3-10b-instruct-fp16", "gemma2-9b", "gemma3-4b", "gpt-4o-mini-2024-07-18",
                "llama3.1-8b", "llama4-16x17b", "mistral-7b", "mixtral-8x22b", "qwen3-32b", "qwen3-8b"]
TASKS = ["generative", "extractive"]


# ---------------------------------------------------------------------------
# VERBATIM copy of ObjectiveExtractor.get_token_overlap_metrics (extract.py @ 0c6a827)
# ---------------------------------------------------------------------------
def get_token_overlap_metrics(predicted: str, ground_truth: str):
    import re

    def tokenize_spanish(text):
        """Simple tokenization for Spanish text"""
        stopwords = ["objeto", "contrato", "contratación", "objetivo", "pliego", "licitación"]
        if not text or pd.isna(text):
            return []
        # Convert to lowercase and split on whitespace and punctuation
        tokens = re.findall(r'\b\w+\b', str(text).lower())
        return [token for token in tokens if len(token) > 0 and token not in stopwords]

    pred_tokens = tokenize_spanish(predicted)
    gt_tokens = tokenize_spanish(ground_truth)

    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0, 1.0, 1.0
    elif len(pred_tokens) == 0:
        return 0.0, 0.0, 0.0
    elif len(gt_tokens) == 0:
        return 0.0, 0.0, 0.0

    pred_set = set(pred_tokens)
    gt_set = set(gt_tokens)
    correct_tokens = len(pred_set.intersection(gt_set))
    precision = correct_tokens / len(pred_set) if len(pred_set) > 0 else 0.0
    recall = correct_tokens / len(gt_set) if len(gt_set) > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return precision, recall, f1


# ---------------------------------------------------------------------------
# BERTScore: one scorer, one pair per call (same semantics as score([pred],[gold]) in extract.py)
# ---------------------------------------------------------------------------
from bert_score import BERTScorer
import bert_score
scorer_kwargs = dict(model_type="xlm-roberta-large")
if args.device:
    scorer_kwargs["device"] = args.device
BS = BERTScorer(**scorer_kwargs)
print("bert_score version:", bert_score.__version__, "| layers:", BS.num_layers,
      "| idf:", BS.idf, "| rescale:", BS.rescale_with_baseline)

def bert_prf(pred, ref):
    P, R, F = BS.score([pred], [ref])
    return float(P[0]), float(R[0]), float(F[0])

# ---------------------------------------------------------------------------
# ROUGE-L exactly as parse2.add_rouge_and_lengths
# ---------------------------------------------------------------------------
from rouge_score import rouge_scorer
RS = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def rougeL(ref, cand):
    try:
        s = RS.score(ref, cand)["rougeL"]
        return s.precision, s.recall, s.fmeasure
    except Exception:
        return 0.0, 0.0, 0.0

def is_abstention(x):
    # extract() only computes metrics if result_str is non-empty and != "/"
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in ("", "/")

# ---------------------------------------------------------------------------
# Gold
# ---------------------------------------------------------------------------
g1 = pd.read_excel(args.gold1, sheet_name="objetivos").assign(block=1)
g2 = pd.read_excel(args.gold2, sheet_name="objetivos").assign(block=2)
blocks = [g1, g2]
if args.gold3:
    g3 = pd.read_excel(args.gold3, sheet_name="objetivos").assign(block=3)
    g3 = g3[g3["doc_id"].notna() & ~g3["annotatable"].astype(str).str.strip().str.lower().isin(["no", "n"])]
    blocks.append(g3)
gold = pd.concat(blocks, ignore_index=True)[["place_id", "doc_id", "block", "gold_objective", "source_lang"]]
gold["place_id"] = gold["place_id"].astype(str)
assert gold["gold_objective"].notna().all(), "empty gold objective"
print("gold docs:", len(gold), gold.groupby("block").size().to_dict())

# ---------------------------------------------------------------------------
# Model outputs (one extractor results parquet per model)
# ---------------------------------------------------------------------------
rows, gate = [], []
for m in PAPER_MODELS:
    p = Path(args.results) / f"insiders_outsiders_500_500.parquet_{m}.parquet"
    df = pd.read_parquet(p)
    if "place_id" not in df.columns:
        df = df.reset_index()
    df["place_id"] = df["place_id"].astype(str)
    df = df[df["place_id"].isin(gold["place_id"])].merge(gold, on="place_id", how="inner")
    assert len(df) == len(gold), f"{m}: found {len(df)} of {len(gold)} gold docs"

    for _, r in df.iterrows():
        title = r["title"] if isinstance(r["title"], str) else ("" if pd.isna(r["title"]) else str(r["title"]))
        for t in TASKS:
            raw = r.get(f"{t}_objective")
            cand = "" if raw is None or (isinstance(raw, float) and np.isnan(raw)) else str(raw)
            abst = is_abstention(raw)
            rec = dict(place_id=r["place_id"], doc_id=r["doc_id"], block=r["block"], lang=r["source_lang"],
                       model=m, task=t, abstention=abst, len_words=len(cand.split()))
            for ref_name, ref in [("title", title), ("gold", str(r["gold_objective"]))]:
                rp, rr, rf = rougeL(ref, cand)
                rec.update({f"rougeL_p|{ref_name}": rp, f"rougeL_r|{ref_name}": rr, f"rougeL_f1|{ref_name}": rf})
                if abst:
                    bp = br = bf = tp = tr = tf = np.nan
                else:
                    bp, br, bf = bert_prf(cand.strip(), ref)
                    tp, tr, tf = get_token_overlap_metrics(cand.strip(), ref)
                rec.update({f"bert_p|{ref_name}": bp, f"bert_r|{ref_name}": br, f"bert_f1|{ref_name}": bf,
                            f"token_p|{ref_name}": tp, f"token_r|{ref_name}": tr, f"token_f1|{ref_name}": tf})
            # gate: stored (Oct 2025, vs title) vs recomputed vs title
            for met in ["bert_f1", "token_f1"]:
                stored = r.get(f"{t}_{met}")
                gate.append(dict(model=m, task=t, place_id=r["place_id"], metric=met,
                                 stored=stored, recomputed=rec[f"{met}|title"]))
            rows.append(rec)
    print(f"done {m}")

res = pd.DataFrame(rows)
res.to_csv(out / ("metrics_title_gold_49docs.csv" if args.gold3 else "metrics_title_gold_39docs.csv"), index=False)

G = pd.DataFrame(gate)
G["both_nan"] = G["stored"].isna() & G["recomputed"].isna()
G["nan_mismatch"] = G["stored"].isna() ^ G["recomputed"].isna()
G["absdiff"] = (G["stored"] - G["recomputed"]).abs()
G.to_csv(out / "gate_title_check.csv", index=False)
print("\n=== GATE: recomputed vs stored (title reference) ===")
print(G.groupby("metric").agg(n=("absdiff", "size"), max_absdiff=("absdiff", "max"),
                               mean_absdiff=("absdiff", "mean"),
                               nan_mismatch=("nan_mismatch", "sum")).to_string())
print(f"\nDone: {out}/ (metrics_title_gold_49docs.csv, gate_title_check.csv).")
