#!/usr/bin/env python
"""
Clean, homogeneous timing of the objective extractor (paper version, commit 0c6a827)
for the 10 LLMs of the paper, on a fixed set of documents.

What it measures, per document:
  * prep_s       : context preparation (_prepare_context: cleaning, chunking, embeddings,
                   anchor, rerank, adaptive selection, translation). Model-independent,
                   computed once per document and reused for every model (as mode "both" does).
  * per model x task (extractive / generative):
      wall_s                         : wall-clock of ObjectiveExtractor.extract(...) with the
                                       precomputed context and NO metric computation
      prompt_tokens, gen_tokens      : Ollama prompt_eval_count / eval_count (API usage for OpenAI)
      load_s, prefill_s, decode_s    : Ollama load_duration / prompt_eval_duration / eval_duration
      output, abstention

What it changes w.r.t. the paper run (only to measure):
  * the joblib response cache of Prompter is bypassed (every call reaches the LLM);
  * metrics (BERTScore/Token F1) are not computed (gold_objective=None);
  * ollama.Client.generate / OpenAI create are wrapped to record usage and durations.
Everything else (code, config, prompts, decoding params) is the paper's.

Used for Fig. 4 of the paper and Supplementary Material B, Section B8 (Table B4): 100 tenders
(the 39 with reference objectives and 61 drawn at random from the evaluation sample), single NVIDIA GB10
system, one request at a time.

Run FROM THE ROOT OF A CHECKOUT OF COMMIT 0c6a827 (templates are resolved relative to cwd),
environment of environment/req_oct2025.lock:
  cd <checkout of commit 0c6a827>
  python <repo>/ponte_experiments/cost/timing_run.py \
     --source_parquet <repo>/ponte_experiments/data/evaluation_sample/insiders_outsiders_500_500.parquet \
     --gold1 <repo>/ponte_experiments/data/reference_objectives/block1.xlsx \
     --gold2 <repo>/ponte_experiments/data/reference_objectives/block2.xlsx \
     --n_random 61 --out <output folder>
  # options: --models mistral:7b qwen3:32b ...   --n_random 0   --openai (adds gpt-4o-mini, needs .env key)
"""
import argparse, json, os, platform, subprocess, sys, time
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--np_tools", default="backend/np-tools")
ap.add_argument("--config", default="backend/np-tools/src/core/objective_extractor/config/config_o.yaml")
ap.add_argument("--source_parquet", required=True, help="parquet with place_id, title, texto_tecnico (data/evaluation_sample/insiders_outsiders_500_500.parquet)")
ap.add_argument("--gold1"); ap.add_argument("--gold2")
ap.add_argument("--n_random", type=int, default=0, help="extra random docs from the 1000 (seed 42), excluding gold docs")
ap.add_argument("--models", nargs="*", default=[
    "mistral:7b", "llama3.1:8b", "qwen3:8b", "gemma2:9b", "gemma3:4b",
    "falcon3:10b-instruct-fp16", "qwen3:32b", "llama4:16x17b", "mixtral:8x22b"])
ap.add_argument("--openai", action="store_true", help="also run gpt-4o-mini-2024-07-18 (API)")
ap.add_argument("--ollama_host", default="http://localhost:11434")
ap.add_argument("--out", required=True)
ap.add_argument("--num_ctx", type=int, default=4096, help="Ollama context window (paper code does not set it)")
ap.add_argument("--num_predict", type=int, default=2048, help="cap on generated tokens (incl. thinking); hits -> done_reason=length")
args = ap.parse_args()

out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(args.np_tools).resolve()))

# ------------------------------------------------------------------ instrumentation
CALLS = []   # filled by the wrappers, one dict per LLM call

import ollama
_orig_generate = ollama.Client.generate
def _generate(self, *a, **k):
    t0 = time.perf_counter()
    r = _orig_generate(self, *a, **k)
    g = (lambda key: getattr(r, key, None) if getattr(r, key, None) is not None
         else (r.get(key) if hasattr(r, "get") else None))
    ns = lambda v: None if v is None else v / 1e9
    CALLS.append(dict(backend="ollama", http_s=time.perf_counter() - t0,
                      prompt_tokens=g("prompt_eval_count"), gen_tokens=g("eval_count"),
                      total_s=ns(g("total_duration")), load_s=ns(g("load_duration")),
                      prefill_s=ns(g("prompt_eval_duration")), decode_s=ns(g("eval_duration")),
                      done_reason=g("done_reason")))
    return r
ollama.Client.generate = _generate

try:
    from openai.resources.chat.completions import Completions
    _orig_create = Completions.create
    def _create(self, *a, **k):
        t0 = time.perf_counter()
        r = _orig_create(self, *a, **k)
        u = getattr(r, "usage", None)
        CALLS.append(dict(backend="openai", http_s=time.perf_counter() - t0,
                          prompt_tokens=getattr(u, "prompt_tokens", None),
                          gen_tokens=getattr(u, "completion_tokens", None),
                          total_s=None, load_s=None, prefill_s=None, decode_s=None,
                          done_reason=r.choices[0].finish_reason))
        return r
    Completions.create = _create
except Exception as e:
    print("openai not instrumented:", e)

from src.core.objective_extractor import prompter as P
from src.core.objective_extractor.extract import ObjectiveExtractor

# bypass joblib cache: replace the memoized function by the raw one
raw = P.Prompter.__dict__["_cached_prompt_impl"]
raw_func = getattr(raw, "__func__", raw)
raw_func = getattr(raw_func, "func", raw_func)          # MemorizedFunc.func -> original
P.Prompter._cached_prompt_impl = staticmethod(raw_func)
print("joblib cache bypassed:", P.Prompter._cached_prompt_impl)

# ------------------------------------------------------------------ documents
src = pd.read_parquet(Path(args.source_parquet).expanduser())
if "place_id" not in src.columns:
    src = src.reset_index()
src["place_id"] = src["place_id"].astype(str)
ids, block = [], {}
for b, g in [(1, args.gold1), (2, args.gold2)]:
    if g:
        for pid in pd.read_excel(Path(g).expanduser(), sheet_name="objetivos")["place_id"].astype(str):
            ids.append(pid); block[pid] = b
if args.n_random:
    pool = src[~src.place_id.isin(ids)].sample(args.n_random, random_state=42)
    for pid in pool.place_id:
        ids.append(pid); block[pid] = 0
docs = src.set_index("place_id").loc[ids, ["title", "texto_tecnico"]].reset_index()
print(f"documents: {len(docs)}  (gold b1={sum(v==1 for v in block.values())}, "
      f"b2={sum(v==2 for v in block.values())}, random={sum(v==0 for v in block.values())})")

# ------------------------------------------------------------------ environment record
def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"ERR {e}"
env = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), python=sys.version,
           git_head=sh("git rev-parse HEAD"), ollama_version=sh("ollama -v"),
           ollama_list=sh("ollama list"), gpu=sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
           cpu=sh("lscpu | grep 'Model name'"), mem=sh("free -g | head -2"), args=vars(args))
(out / "env.json").write_text(json.dumps(env, indent=2, default=str))

# ------------------------------------------------------------------ context preparation (once)
first_model = args.models[0] if args.models else "mistral:7b"
X = ObjectiveExtractor(config_path=Path(args.config), ollama_host=args.ollama_host,
                       calculate_on="texto_tecnico", evaluate_on=None,
                       llm_model_type_ex=first_model, llm_model_type_gen=first_model)
X._prepare_context(str(docs.texto_tecnico.iloc[0]))     # warm-up (embedding/translation models)
contexts, prep_rows = {}, []
for _, d in docs.iterrows():
    t0 = time.perf_counter()
    ctx, meta = X._prepare_context(str(d.texto_tecnico))
    dt = time.perf_counter() - t0
    contexts[d.place_id] = (ctx, meta)
    prep_rows.append(dict(place_id=d.place_id, block=block[d.place_id], doc_chars=len(str(d.texto_tecnico)),
                          prep_s=dt, n_chunks=len(ctx), ctx_chars=sum(len(c) for c in ctx),
                          **{k: meta.get(k) for k in ["total_nodes", "bm25_used", "regex_anchor_found",
                                                      "retriever_anchor_found"]}))
pd.DataFrame(prep_rows).to_csv(out / "prep_times.csv", index=False)
print("context preparation done; median prep_s =", pd.DataFrame(prep_rows).prep_s.median())

# ------------------------------------------------------------------ LLM calls
models = list(args.models) + (["gpt-4o-mini-2024-07-18"] if args.openai else [])
rows = []
for m in models:
    X = ObjectiveExtractor(config_path=Path(args.config), ollama_host=args.ollama_host,
                           calculate_on="texto_tecnico", evaluate_on=None,
                           llm_model_type_ex=m, llm_model_type_gen=m)
    if m != "gpt-4o-mini-2024-07-18":
        for pr in (X.prompter_ex, X.prompter_gen):
            pr.params.update({"num_ctx": args.num_ctx, "num_predict": args.num_predict})
    print(f"[{m}] options:", X.prompter_gen.params, flush=True)
    d0 = docs.iloc[0]
    X.extract(str(d0.texto_tecnico), gold_objective=None, option="extractive",
              precomputed_context=contexts[d0.place_id])          # warm-up: load model, discard
    for _, d in docs.iterrows():
        for task in ["extractive", "generative"]:
            n0 = len(CALLS)
            t0 = time.perf_counter()
            res = X.extract(str(d.texto_tecnico), gold_objective=None, option=task,
                            precomputed_context=contexts[d.place_id])
            wall = time.perf_counter() - t0
            call = CALLS[-1] if len(CALLS) > n0 else {}
            outp = res[0]
            rows.append(dict(model=m, task=task, place_id=d.place_id, block=block[d.place_id],
                             wall_s=wall, output=outp,
                             abstention=(not str(outp).strip()) or str(outp).strip() == "/",
                             n_llm_calls=len(CALLS) - n0, **call))
            if len(rows) % 20 == 0:
                print(f"  [{m}] {len(rows)} calls, last {task} {wall:.1f}s, {call.get('gen_tokens')} tok, {call.get('done_reason')}", flush=True)
    pd.DataFrame(rows).to_csv(out / "llm_times.csv", index=False)       # checkpoint per model
    print(f"done {m}")

print(f"\nDone: {out}/ (env.json, prep_times.csv, llm_times.csv).")
