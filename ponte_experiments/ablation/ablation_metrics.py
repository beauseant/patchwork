#!/usr/bin/env python
"""
Metrics of the RAG ablation against the human-written reference objectives (39 tenders),
with exactly the recipe of Objective Extraction (Supplementary Material B, Table B3; automatic_metrics/metrics_vs_references.py):
  BERTScore F1 : bert_score.BERTScorer(model_type="xlm-roberta-large"), defaults (layer 17, no idf, no rescale),
                 one pair per call, as in extract.py @ 0c6a827
  ROUGE-L F1   : rouge_score, use_stemmer=True, score(reference, candidate)
  Token F1     : verbatim ObjectiveExtractor.get_token_overlap_metrics (with its six stopwords)
Precision, recall and F1 are stored (the paper reports F1). Abstentions ("" or "/") and errors are scored 0 for every metric (a variant that makes the model abstain
on these tenders, all of which state their objective explicitly, is penalized) and counted separately.

Usage (from ponte_experiments/):
  python ablation/ablation_metrics.py --llm <ablation_run output>/llm_outputs.csv \
     --gold1 data/reference_objectives/block1.xlsx --gold2 data/reference_objectives/block2.xlsx \
     --out <ablation_run output>/ablation_metrics.csv --device cuda
"""
import argparse, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True); ap.add_argument("--gold1", required=True); ap.add_argument("--gold2", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--device", default=None)
args = ap.parse_args()

def get_token_overlap_metrics(predicted: str, ground_truth: str):      # verbatim (extract.py @ 0c6a827)
    def tokenize_spanish(text):
        stopwords = ["objeto", "contrato", "contratación", "objetivo", "pliego", "licitación"]
        if not text or pd.isna(text):
            return []
        tokens = re.findall(r'\b\w+\b', str(text).lower())
        return [token for token in tokens if len(token) > 0 and token not in stopwords]
    pred_tokens = tokenize_spanish(predicted); gt_tokens = tokenize_spanish(ground_truth)
    if len(pred_tokens) == 0 and len(gt_tokens) == 0: return 1.0, 1.0, 1.0
    elif len(pred_tokens) == 0: return 0.0, 0.0, 0.0
    elif len(gt_tokens) == 0: return 0.0, 0.0, 0.0
    pred_set = set(pred_tokens); gt_set = set(gt_tokens)
    correct_tokens = len(pred_set.intersection(gt_set))
    precision = correct_tokens / len(pred_set) if len(pred_set) > 0 else 0.0
    recall = correct_tokens / len(gt_set) if len(gt_set) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1

from bert_score import BERTScorer
import bert_score, transformers, torch
kw = dict(model_type="xlm-roberta-large")
if args.device: kw["device"] = args.device
BS = BERTScorer(**kw)
print("bert_score", bert_score.__version__, "| transformers", transformers.__version__, "| torch", torch.__version__,
      "| layers", BS.num_layers, "| idf", BS.idf, "| rescale", BS.rescale_with_baseline, flush=True)
from rouge_score import rouge_scorer
RS = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

gold = pd.concat([pd.read_excel(args.gold1, sheet_name="objetivos"), pd.read_excel(args.gold2, sheet_name="objetivos")])
gold = dict(zip(gold.place_id.astype(str), gold.gold_objective.astype(str)))
L = pd.read_csv(args.llm); L["place_id"] = L.place_id.astype(str)
rows = []
for r in L.itertuples():
    o = "" if pd.isna(r.output) else str(r.output).strip(); ref = gold[r.place_id]
    bad = (not o) or o == "/" or o.startswith("ERROR")
    if bad:
        bp = br = bf = rp = rr = rl = tp = tr = tf = 0.0
    else:
        Pb, Rb, Fb = BS.score([o], [ref]); bp, br, bf = float(Pb[0]), float(Rb[0]), float(Fb[0])
        s_ = RS.score(ref, o)["rougeL"]; rp, rr, rl = s_.precision, s_.recall, s_.fmeasure
        tp, tr, tf = get_token_overlap_metrics(o, ref)
    rows.append(dict(variant=r.variant, place_id=r.place_id, abstention_or_error=bad,
                     bert_p=bp, bert_r=br, bert_f1=bf, rougeL_p=rp, rougeL_r=rr, rougeL_f1=rl, token_p=tp, token_r=tr, token_f1=tf,
                     out_words=len(o.split()) if not bad else 0))
pd.DataFrame(rows).to_csv(args.out, index=False)
print(pd.DataFrame(rows).groupby("variant")[["rougeL_r", "token_r", "bert_r", "rougeL_f1", "out_words", "abstention_or_error"]].mean().round(3))
