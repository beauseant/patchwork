# Automatic metrics for Requirements Extraction (Section 5.1.2), with the same recipe as Objective Extraction
# (Supplementary Material B, Table B3; automatic_metrics/metrics_vs_references.py):
#   * BERTScore F1: bert_score.BERTScorer(model_type="xlm-roberta-large"), library defaults
#                   (default layer, no idf, no baseline rescaling).
#   * ROUGE-L F1  : rouge_score.RougeScorer(["rougeL"], use_stemmer=True), score(reference, candidate).
#   * Token F1    : set overlap of lower-cased \b\w+\b tokens (same tokenizer as Objective Extraction,
#                   without its six objective-specific stopwords).
#   * Length      : number of whitespace-separated words of the full output.
# References are the PCAP excerpts located by keyword search (reference_excerpts_keywords.json.gz; long texts), so reference and
# output are truncated to their first 256 words for ROUGE-L and BERTScore (as in the original computation).
# Empty outputs: all metrics 0 (they are excluded anyway from the model-level medians, which use only
# records where all ten models return an output).
#
# Usage (from ponte_experiments/, GPU recommended):
#   python automatic_metrics/requirements/req_metrics.py \
#          --gt automatic_metrics/requirements/reference_excerpts_keywords.json.gz \
#          --outputs requirements_extraction/outputs/sample_1000 \
#          --out automatic_metrics/requirements/req_metrics_per_record.csv
import argparse, gzip, json, re, os, time
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--gt', required=True)
ap.add_argument('--outputs', required=True, help='folder with one <model>.json per model (completo_1000)')
ap.add_argument('--out', default='req_metrics_per_record.csv')
ap.add_argument('--device', default=None, help='cuda / cpu (default: bert_score choice)')
ap.add_argument('--batch_size', type=int, default=32)
args = ap.parse_args()

FIELDS = {'criterios_adjudicacion': 'adjudicacion', 'criterios_solvencia': 'solvencia', 'condiciones_especiales': 'especiales'}
MAXW = 256

def norm(t): return re.sub(r'\s+', ' ', str(t or '')).strip()
def trunc(t, n=MAXW):
    w = norm(t).split(' ') if norm(t) else []
    return ' '.join(w[:n])
def toks(t): return re.findall(r'\b\w+\b', str(t or '').lower())
def token_f1(pred, ref):
    p, g = set(toks(pred)), set(toks(ref))
    if not p or not g: return 0.0
    c = len(p & g); P, R = c / len(p), c / len(g)
    return 2 * P * R / (P + R) if P + R else 0.0

from rouge_score import rouge_scorer
RS = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
from bert_score import BERTScorer
import bert_score, torch, transformers
kw = dict(model_type='xlm-roberta-large')
if args.device: kw['device'] = args.device
BS = BERTScorer(**kw)
print('bert_score', bert_score.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__,
      '| layers', BS.num_layers, '| idf', BS.idf, '| rescale', BS.rescale_with_baseline, '| device', BS.device, flush=True)

_open = gzip.open if args.gt.endswith('.gz') else open
gt = {str(x['id']): x for x in json.load(_open(args.gt, 'rt', encoding='utf-8'))}
rows = []
files = sorted(Path(args.outputs).glob('*.json')); T0 = time.time(); done = 0; total = len(files) * len(FIELDS)
for f in files:
    model = f.stem
    recs = {str(x['id']): x for x in json.load(open(f, encoding='utf-8'))}
    ids = [i for i in gt if i in recs]
    print(f'{model}: {len(ids)} records', flush=True); t0 = time.time()
    for field, task in FIELDS.items():
        refs = [gt[i].get(field) or '' for i in ids]
        hyps = [recs[i].get(field) or '' for i in ids]
        ne = [k for k, h in enumerate(hyps) if norm(h)]
        bert = [0.0] * len(ids)
        if ne:
            _, _, F = BS.score([trunc(hyps[k]) for k in ne], [trunc(refs[k]) for k in ne], batch_size=args.batch_size, verbose=True)
            for k, v in zip(ne, F.tolist()): bert[k] = float(v)
        for k, i in enumerate(ids):
            h, r = hyps[k], refs[k]
            empty = not norm(h)
            rows.append(dict(model=model, record_id=i, field=field, task=task,
                             rouge_l_f1=0.0 if empty else RS.score(trunc(r), trunc(h))['rougeL'].fmeasure,
                             bert_f1=bert[k],
                             token_f1=0.0 if empty else token_f1(h, r),
                             length_words=0.0 if empty else float(len(norm(h).split(' ')))))
        done += 1; el = time.time() - T0
        print(f'  [{done}/{total}] {model} {task}: {len(ne)} non-empty | elapsed {el/60:.1f} min | ETA {el/done*(total-done)/60:.1f} min', flush=True)
    print(f'  done in {time.time() - t0:.0f} s', flush=True)
pd.DataFrame(rows).to_csv(args.out, index=False)
print('written', args.out, len(rows), 'rows')
