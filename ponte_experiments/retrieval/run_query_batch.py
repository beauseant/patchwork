"""
Run a batch of free-text queries against the np-solr-api in the three search
modes and export the top-k results per query and mode.

Modes:
  lexical      /queries/getDocsByYearAugmented/  (BM25 on SearcheableField, sorted by score)
  semantic     /queries/getDocsSimilarToFreeTextEmb/  (BERT embeddings, knn)
  topics_low   /queries/getDocsSimilarToFreeTextTM/  (CPV 79 model, 8 topics)
  topics_high  /queries/getDocsSimilarToFreeTextTM/  (CPV 79 model, 17 topics)

All modes are restricted to documents whose ORIGINAL (PLACE) CPV codes start
with --filter_cpv (default 79), via the API's `filter_cpv` parameter.

Input: CSV with columns query_id,text  (UTF-8)
Output (in --out_dir):
  query_results.csv / .parquet   query_id, query_text, mode, rank, place_id, title, score
  query_results_summary.csv      number of results per query and mode (should be k)

Usage:
  python ponte_experiments/retrieval/run_query_batch.py --queries queries.csv --out_dir data/exports
"""
import argparse
import pathlib
import re
import sys

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root

# Lucene special characters, stripped from the lexical query so that free text
# is not parsed as query syntax
LUCENE_SPECIAL = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')


def call(api, endpoint, params, timeout):
    r = requests.get(f"{api.rstrip('/')}/queries/{endpoint}/", params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    # The API returns error messages as plain strings
    if isinstance(data, str):
        raise RuntimeError(data)
    return data


def run_mode(mode, text, args):
    common = {"corpus_collection": args.corpus, "start": 0, "rows": args.k,
              "filter_cpv": args.filter_cpv}
    if mode == "lexical":
        keyword = LUCENE_SPECIAL.sub(" ", text).strip() or "*"
        docs = call(args.api, "getDocsByYearAugmented", {
            **common, "keyword": keyword, "searchable_field": "SearcheableField",
            "sort_by_order": "score:desc"}, args.timeout)
    elif mode == "semantic":
        docs = call(args.api, "getDocsSimilarToFreeTextEmb",
                    {**common, "free_text": text}, args.timeout)["mostSimilar"]
    elif mode.startswith("topics_"):
        docs = call(args.api, "getDocsSimilarToFreeTextTM", {
            **common, "cpv": args.filter_cpv, "granularity": mode.split("_")[1],
            "text_to_infer": text}, args.timeout)["mostSimilar"]
    else:
        raise ValueError(mode)
    return [{"rank": i + 1, "place_id": d.get("id"), "title": (d.get("title") or "").strip(),
             "score": d.get("score")} for i, d in enumerate(docs[:args.k])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True, help="CSV with columns query_id,text")
    ap.add_argument("--api", default="http://kumo01.tsc.uc3m.es:9083")
    ap.add_argument("--corpus", default="cpv_5_2024")
    ap.add_argument("--filter_cpv", default="79")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--modes", default="lexical,semantic,topics_low,topics_high")
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "exports"))
    ap.add_argument("--export", default=str(ROOT / "data" / "exports" / "corpus_export.parquet"),
                    help="Corpus export (export_corpus_topics.py), used to check CPV of results")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    queries = pd.read_csv(args.queries, dtype=str)
    assert {"query_id", "text"} <= set(queries.columns), "queries CSV needs query_id,text"
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    rows, errors = [], []
    for _, q in queries.iterrows():
        for mode in modes:
            try:
                res = run_mode(mode, q["text"], args)
            except Exception as e:
                errors.append((q["query_id"], mode, str(e)))
                print(f"[ERROR] {q['query_id']} / {mode}: {e}", file=sys.stderr)
                continue
            for r in res:
                rows.append({"query_id": q["query_id"], "query_text": q["text"], "mode": mode, **r})
            print(f"{q['query_id']} / {mode}: {len(res)} results")

    out = pd.DataFrame(rows, columns=["query_id", "query_text", "mode", "rank",
                                      "place_id", "title", "score"])

    # Sanity check: all results must have an original CPV with the requested prefix
    exp = pathlib.Path(args.export)
    if exp.exists() and len(out):
        cpvs = pd.read_parquet(exp, columns=["place_id", "cpv_place"]).set_index("place_id")["cpv_place"]
        ok = out["place_id"].map(lambda p: any(c.startswith(args.filter_cpv) for c in cpvs.get(p, [])))
        if (~ok).any():
            print(f"[WARN] {(~ok).sum()} results without CPV {args.filter_cpv}*", file=sys.stderr)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "query_results.csv", index=False)
    out.to_parquet(out_dir / "query_results.parquet", index=False)

    summary = (out.groupby(["query_id", "mode"]).size().unstack(fill_value=0)
               .reindex(index=queries["query_id"], columns=modes, fill_value=0))
    summary.to_csv(out_dir / "query_results_summary.csv")
    short = summary[(summary < args.k).any(axis=1)]
    if len(short):
        print(f"[WARN] queries with fewer than {args.k} results:\n{short}", file=sys.stderr)
    if errors:
        print(f"[WARN] {len(errors)} failed (query, mode) pairs", file=sys.stderr)
    print(f"Written {len(out)} rows to {out_dir}")


if __name__ == "__main__":
    main()
