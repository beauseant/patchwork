#!/usr/bin/env python
"""
Ablation of the retrieval step of Objective Extraction (Appendix C of the paper).

Builds, for each of the 39 tenders with reference objectives and evidence spans (blocks 1-2), the context given to the LLM under
each variant of the retrieval step, and calls the LLM on each context. It uses the extractor code at
commit 0c6a827 (paper version), so it must be run from the root of a checkout of that commit.

Variants (contexts):
  P        pipeline of the paper, unchanged (Supplementary Material B, Table B1)
  P-anchor P without anchor detection: no regex snippet (hence no query-by-example and no
           mandatory window) and no window around retrieved anchors
  P-rerank P without re-ranking (selection on retrieval scores)
  P-half   P with a context budget of 1,750 characters (identical to P for the 39 tenders)
  P-double P with a context budget of 7,000 characters
  D        dense retrieval only: same cleaning, chunking and embedding model; the 15 fixed queries
           (max fusion) rank all chunks, which are taken in rank order up to the size of P's context
  B        BM25 only: the BM25 retriever implemented in the pipeline (disabled in the paper), with its
           own query; all chunks ranked and taken as in D
  F        full document: whole cleaned text, no retrieval, no translation; truncated only if it does
           not fit the model context window (num_ctx=32768), which is recorded
D and B are matched to the number of characters of P's context for the same document and get the same
translation step as the pipeline (chunks translated to Spanish if >= 75% are ca/gl/eu). For every variant
the context BEFORE translation is stored (used by retrieval_quality.py).

Differences with the paper run: joblib cache bypassed; num_ctx 8192 (32768 for F) and num_predict 2048
(the paper code does not set them). Metrics are computed by ablation_metrics.py.

Usage (environment of environment/req_oct2025.lock, Ollama server with the model):
  cd <checkout of commit 0c6a827>
  python <repo>/ponte_experiments/ablation/ablation_run.py \
     --source_parquet <repo>/ponte_experiments/data/evaluation_sample/insiders_outsiders_500_500.parquet \
     --gold1 <repo>/ponte_experiments/data/reference_objectives/block1.xlsx \
     --gold2 <repo>/ponte_experiments/data/reference_objectives/block2.xlsx \
     --out <output folder>                       # extractive task, mistral:7b (Tables 10 and 11)
  # generative task with qwen3:32b, P and F only, reusing the same contexts (Table 12):
  python ... --task generative --model qwen3:32b --variants P F --reuse_contexts <output folder>/contexts.jsonl --tag _gen
  # documents that Ollama truncated silently in variant F were rerun with --variants F --only <ids> --tag _Ffix
"""
import argparse, json, os, platform, re, subprocess, sys, time
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--np_tools", default="backend/np-tools")
ap.add_argument("--config", default="backend/np-tools/src/core/objective_extractor/config/config_o.yaml")
ap.add_argument("--source_parquet", required=True)
ap.add_argument("--gold1", required=True); ap.add_argument("--gold2", required=True)
ap.add_argument("--model", default="mistral:7b")
ap.add_argument("--ollama_host", default="http://localhost:11434")
ap.add_argument("--out", required=True)
ap.add_argument("--num_ctx", type=int, default=8192)
ap.add_argument("--num_ctx_full", type=int, default=32768)
ap.add_argument("--num_predict", type=int, default=2048)
ap.add_argument("--variants", nargs="*", default=["P", "P-anchor", "P-rerank", "P-half", "P-double", "D", "B", "F"])
ap.add_argument("--contexts_only", action="store_true", help="build and save contexts, no LLM calls")
ap.add_argument("--only", nargs="*", default=None, help="restrict to these place_ids (suffix match)")
ap.add_argument("--tag", default="", help="suffix for output files (e.g. _Ffix)")
ap.add_argument("--task", default="extractive", choices=["extractive", "generative"])
ap.add_argument("--reuse_contexts", default=None, help="contexts.jsonl of a previous run: use exactly those contexts (no rebuild)")
args = ap.parse_args()
import pdb; pdb.set_trace = lambda *a, **k: None      # extract() calls pdb on exceptions; never block an unattended run
out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(args.np_tools).resolve()))

# ------------------------------------------------------------------ instrumentation (as timing_run.py)
CALLS = []
import ollama
_orig_generate = ollama.Client.generate
def _generate(self, *a, **k):
    t0 = time.perf_counter(); r = _orig_generate(self, *a, **k)
    g = (lambda key: getattr(r, key, None) if getattr(r, key, None) is not None else (r.get(key) if hasattr(r, "get") else None))
    ns = lambda v: None if v is None else v / 1e9
    CALLS.append(dict(http_s=time.perf_counter() - t0, prompt_tokens=g("prompt_eval_count"), gen_tokens=g("eval_count"),
                      load_s=ns(g("load_duration")), prefill_s=ns(g("prompt_eval_duration")),
                      decode_s=ns(g("eval_duration")), done_reason=g("done_reason")))
    return r
ollama.Client.generate = _generate

from src.core.objective_extractor import prompter as PR
from src.core.objective_extractor import extract as E
from src.core.objective_extractor.extract import ObjectiveExtractor
raw = PR.Prompter.__dict__["_cached_prompt_impl"]
raw_func = getattr(raw, "__func__", raw); raw_func = getattr(raw_func, "func", raw_func)
PR.Prompter._cached_prompt_impl = staticmethod(raw_func)
print("joblib cache bypassed")

# ------------------------------------------------------------------ documents
src = pd.read_parquet(Path(args.source_parquet).expanduser())
if "place_id" not in src.columns: src = src.reset_index()
src["place_id"] = src["place_id"].astype(str)
ids, block = [], {}
for b, g in [(1, args.gold1), (2, args.gold2)]:
    for pid in pd.read_excel(Path(g).expanduser(), sheet_name="objetivos")["place_id"].astype(str):
        ids.append(pid); block[pid] = b
if args.only: ids = [i for i in ids if any(i.endswith(o) for o in args.only)]
docs = src.set_index("place_id").loc[ids, ["texto_tecnico"]].reset_index()
print(f"documents: {len(docs)}")
# document lengths of the whole evaluation sample (to put the full-document baseline in context)
src.assign(doc_chars=src.texto_tecnico.fillna("").astype(str).str.len())[["place_id", "doc_chars"]].to_csv(out / "sample_doc_chars.csv", index=False)

def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"ERR {e}"
env = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), python=sys.version, git_head=sh("git rev-parse HEAD"),
           ollama_version=sh("ollama -v"), gpu=sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"), args=vars(args))
(out / "env.json").write_text(json.dumps(env, indent=2, default=str))

# ------------------------------------------------------------------ extractor and helpers
X = ObjectiveExtractor(config_path=Path(args.config), ollama_host=args.ollama_host, calculate_on="texto_tecnico",
                       evaluate_on=None, llm_model_type_ex=args.model, llm_model_type_gen=args.model)
CONF = dict(enable_rerank=X.enable_rerank, budget_chars=X.budget_chars, enable_bm25=X.enable_bm25,
            translation_threshold=X.translation_threshold, max_k=X.max_k, min_k=X.min_k, max_per_chunk=X.max_per_chunk)
print("config:", CONF)
assert CONF["enable_rerank"] and not CONF["enable_bm25"], "unexpected paper configuration"
TR_THR = X.translation_threshold
X.translation_threshold = 2.0          # selection without translation; translation applied below with the pipeline rule

def translate_like_pipeline(chunks):
    """Verbatim logic of step 9 of _prepare_context (0c6a827)."""
    def _safe_detect(t):
        try:
            if t and t.strip(): return E.detect(t)
        except E.LangDetectException: return None
        return None
    langs = [_safe_detect(c) for c in chunks]
    det = [l for l in langs if l is not None]
    non_es = sum(1 for l in det if l != "es")
    if (len(det) > 0) and (non_es / len(det) >= TR_THR):
        return [X.multi_translator.translate(c, l) if (l in ("ca", "gl", "eu") and X.multi_translator.available(l)) else c
                for c, l in zip(chunks, langs)], True
    return list(chunks), False

def clean(text):
    """Verbatim step 1 of _prepare_context."""
    t = re.sub(r'[]', '', text or '')
    t = X._strip_toc_and_equipment(t)
    t = (t or '').replace('\r\n', '\n').replace('\r', '\n')
    t = re.sub(r'[ \t\f\v]+', ' ', t)
    return re.sub(r'\n+', '\n', t).strip()

def chunk(t):
    nodes = X.node_parser.get_nodes_from_documents([E.Document(text=t)])
    for i, n in enumerate(nodes):
        n.metadata = dict(n.metadata or {}); n.metadata['idx'] = i
    return nodes

QUERIES = ["objeto del contrato", "objeto del pliego", "tiene por objeto", "descripción del objeto del contrato",
           "finalidad del contrato", "objeto del procedimiento de contratación", "objetivos del contrato",
           "objeto de la contratación", "objeto del proyecto", "definir las obras de", "proyecto de ejecución",
           "servicio de suministro", "ejecución de obras", "mejora de vías urbanas", "suministro de"]      # _default_queries
BM25_TOKENS = {"objeto", "objecte", "obxecto", "xede", "contrato", "contracte", "plec", "pliego", "prego",
               "ejecución", "execució", "execución", "exekuzio", "proyecto", "projecte", "proxecto", "proiektua",
               "servicio", "servei", "servizo", "zerbitzu", "suministro", "subministrament", "subministración", "hornidura",
               "obras", "obres", "obrak", "mejora", "millora", "mellora", "hobekuntza",
               "vías", "vies", "viais", "bideak", "viales", "urbanas", "urbanes", "urbanos", "hiritar"}   # step 6
BM25_QUERY = " ".join(sorted(BM25_TOKENS))

def fill(nodes_in_order, target):
    """Whole chunks (clipped as in the pipeline) in the given order, until the size of P's context."""
    outc, used = [], 0
    for n in nodes_in_order:
        txt = (n.get_content() or "").strip()
        if not txt: continue
        c = X._clip_to_sentence_boundaries(txt, X.max_per_chunk)
        if not c: continue
        extra = len(c) + (len(X.separator) if outc else 0)
        if outc and used + extra > target and (used + extra - target) > (target - used):
            break
        outc.append(c); used += extra
        if used >= target: break
    return outc

def dense_rank(nodes):
    retr = E.VectorStoreIndex(nodes, embed_model=X.embed_model).as_retriever(similarity_top_k=len(nodes))
    best = {}
    for q in QUERIES:
        for r in retr.retrieve(q):
            s = float(r.score or 0.0); nid = r.node.node_id
            if nid not in best or s > best[nid]: best[nid] = s
    byid = {n.node_id: n for n in nodes}
    return [byid[i] for i in sorted(best, key=lambda i: -best[i])]

def bm25_rank(nodes):
    try:
        res = E.CleanedBM25Retriever(nodes=nodes, similarity_top_k=len(nodes)).retrieve(BM25_QUERY)
    except Exception as e:
        print("  BM25 failed, lead order used:", e); return list(nodes)
    byid = {n.node_id: n for n in nodes}
    ranked = [byid[r.node.node_id] for r in res if r.node.node_id in byid]
    return ranked + [n for n in nodes if n.node_id not in {m.node_id for m in ranked}]

def p_context(text, variant):
    saved = dict(enable_rerank=X.enable_rerank, budget_chars=X.budget_chars)
    try:
        if variant == "P-rerank": X.enable_rerank = False
        if variant == "P-half": X.budget_chars = CONF["budget_chars"] / 2
        if variant == "P-double": X.budget_chars = CONF["budget_chars"] * 2
        if variant == "P-anchor":
            X._find_object_snippet = lambda *a, **k: None
            X._build_window_around_node = lambda *a, **k: []
        ctx, meta = X._prepare_context(text)
    finally:
        X.enable_rerank, X.budget_chars = saved["enable_rerank"], saved["budget_chars"]
        X.__dict__.pop("_find_object_snippet", None); X.__dict__.pop("_build_window_around_node", None)
    return ctx, meta

# ------------------------------------------------------------------ contexts
if args.reuse_contexts:
    _R = pd.read_json(Path(args.reuse_contexts).expanduser(), lines=True); _R["place_id"] = _R.place_id.astype(str)
    CTX = {(r.variant, r.place_id): list(r.llm_context) for r in _R.itertuples() if r.variant in args.variants and r.place_id in set(docs.place_id)}
    WARM = list(_R[(_R.variant == "P")].llm_context.iloc[0])
    assert len(CTX) == len(args.variants) * len(docs), "missing contexts"
    print("contexts reused from", args.reuse_contexts, len(CTX))
else:
  X._prepare_context(str(docs.texto_tecnico.iloc[0]))     # warm-up
  CTX, rows = {}, []
  for _, d in docs.iterrows():
      text = str(d.texto_tecnico); pid = d.place_id
      t0 = time.perf_counter(); ctxP, metaP = p_context(text, "P"); tP = time.perf_counter() - t0
      WARM = WARM if "WARM" in globals() else ctxP                        # short context for the model warm-up
      target = sum(len(c) for c in ctxP) + len(X.separator) * max(0, len(ctxP) - 1)
      ct = clean(text); nodes = chunk(ct)
      for v in args.variants:
          t0 = time.perf_counter(); meta = {}
          if v == "P": raw_ctx, meta = ctxP, metaP
          elif v.startswith("P-"): raw_ctx, meta = p_context(text, v)
          elif v == "D": raw_ctx = fill(dense_rank(nodes), target)
          elif v == "B": raw_ctx = fill(bm25_rank(nodes), target)
          elif v == "F": raw_ctx = [ct]
          prep = (tP if v == "P" else time.perf_counter() - t0)
          llm_ctx, translated = (raw_ctx, False) if v == "F" else translate_like_pipeline(raw_ctx)
          CTX[(v, pid)] = llm_ctx
          rows.append(dict(variant=v, place_id=pid, block=block[pid], doc_chars=len(text), clean_chars=len(ct), n_nodes=len(nodes),
                           n_chunks=len(raw_ctx), ctx_chars=len(X.separator.join(raw_ctx)), target_chars=target, translated=translated,
                           prep_s=prep, regex_anchor=meta.get("regex_anchor_found"), retr_anchor=meta.get("retriever_anchor_found"),
                           raw_context=raw_ctx, llm_context=llm_ctx))
      print(f"  contexts {pid[-10:]}: P {len(ctxP)} chunks / {target} chars; doc {len(text)} chars, {len(nodes)} nodes", flush=True)
  pd.DataFrame(rows).to_json(out / f"contexts{args.tag}.jsonl", orient="records", lines=True, force_ascii=False)
  print("contexts saved")
if args.contexts_only: sys.exit(0)

# ------------------------------------------------------------------ LLM (extractive)
res = []
def run(v, pid, ctx_list, num_ctx):
    pr = X.prompter_ex if args.task == "extractive" else X.prompter_gen
    pr.params.update({"num_ctx": num_ctx, "num_predict": args.num_predict})
    n0 = len(CALLS); t0 = time.perf_counter()
    r = X.extract("", gold_objective=None, option=args.task, precomputed_context=(ctx_list, {}))
    call = CALLS[-1] if len(CALLS) > n0 else {}
    return r[0], time.perf_counter() - t0, call
d0 = docs.place_id.iloc[0]; run("P", d0, WARM, args.num_ctx)          # warm-up (discarded)
for v in args.variants:
    for pid in docs.place_id:
        ctx = CTX[(v, pid)]; truncated = False; kept = None
        if v == "F":
            # start at ~2.4 characters per token (observed range 2.4-2.9 on these documents); Ollama silently
            # truncates prompts that exceed num_ctx (prompt_tokens drops to ~num_ctx/2, i.e. > 3.5 chars/token): detect and shrink
            full = ctx[0]; kept = min(len(full), int((args.num_ctx_full - args.num_predict - 1000) * 2.4))
            for _try in range(8):
                outp, wall, call = run(v, pid, [full[:kept]], args.num_ctx_full)
                pt = call.get("prompt_tokens") or 0
                ok = (not str(outp).startswith("ERROR")) and 0 < pt < args.num_ctx_full - args.num_predict - 64 and kept / pt < 3.5
                if ok: break
                kept = int(kept * 0.85)                                  # prompt filled the window (or failed): shrink and retry
            truncated = kept < len(full)
        else:
            outp, wall, call = run(v, pid, ctx, args.num_ctx)
        if str(outp).startswith("ERROR"): print("  ERROR", v, pid, outp[:200], flush=True)
        res.append(dict(variant=v, task=args.task, model=args.model, place_id=pid, block=block[pid], output=outp, wall_s=wall, error=str(outp).startswith("ERROR"),
                        abstention=(not str(outp).strip()) or str(outp).strip() == "/",
                        full_truncated=truncated, full_kept_chars=kept, **call))
    pd.DataFrame(res).to_csv(out / f"llm_outputs{args.tag}.csv", index=False)
    print(f"done {v}: median {pd.DataFrame(res).query('variant==@v').wall_s.median():.1f}s", flush=True)
print(f"\nDone: {out}/ (env.json, contexts.jsonl, llm_outputs.csv, sample_doc_chars.csv).")
