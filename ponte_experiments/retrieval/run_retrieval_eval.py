"""
Retrieval evaluation: run the candidate queries in the three search
modes of the deployed np-solr-api and export the top-k of each.

Input: Excel with a sheet "Consultas" and columns
  qid, consulta_palabras_clave, consulta_semantica, topico_tematico

Modes:
  keyword   /queries/getDocsByYearAugmented/  keyword=consulta_palabras_clave,
            searchable_field=SearcheableField, sort_by_order=score:desc
  semantic  /queries/getDocsSimilarToFreeTextEmb/  free_text=consulta_semantica
  thematic  /queries/getTopicTopDocs/  cpv=79, granularity=high (0_79_17_topics),
            topic_id = id of the label in topico_tematico; documents sorted by the
            weight of that topic (desc), ties by number of words (desc)

keyword and semantic run on the whole index (no filters, as a user would).
With --cpv79_also they are also run restricted to documents whose original
PLACE CPV codes start with 79 (filter_cpv=79), written to a separate file.

Outputs (in --out_dir):
  results.csv              qid, modo, posicion, place_id, titulo, puntuacion
  results_cpv79.csv        same, keyword/semantic filtered to CPV 79

See README.md for the configuration of each mode.

Usage:
  python ponte_experiments/retrieval/run_retrieval_eval.py --cpv79_also
  (defaults: --queries queries/consultas_candidatas.xlsx, --out_dir results/)
"""
import argparse
import pathlib
import sys

import pandas as pd
import requests

HERE = pathlib.Path(__file__).resolve().parent
THEMATIC_MODEL = "0_79_17_topics"


def api_get(api, endpoint, params, timeout):
    r = requests.get(f"{api.rstrip('/')}/{endpoint}/", params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, str):  # the API returns errors as plain strings
        raise RuntimeError(data)
    return data


def topic_ids_by_label(solr, model):
    r = requests.get(f"{solr}/solr/{model}/select",
                     params={"q": "*:*", "fl": "id,tpc_labels", "rows": 1000, "wt": "json"}, timeout=60)
    r.raise_for_status()
    out = {}
    for d in r.json()["response"]["docs"]:
        label = d["tpc_labels"][0] if isinstance(d["tpc_labels"], list) else d["tpc_labels"]
        out[label.strip()] = int(d["id"].lstrip("t"))
    return out


def titles_from_solr(solr, corpus, ids):
    titles = {}
    ids = list(dict.fromkeys(ids))
    for i in range(0, len(ids), 100):
        q = " OR ".join(f'"{x}"' for x in ids[i:i + 100])
        r = requests.post(f"{solr}/solr/{corpus}/select",
                          data={"q": f"id:({q})", "fl": "id,title", "rows": 1000, "wt": "json"}, timeout=60)
        r.raise_for_status()
        titles.update({d["id"]: d.get("title", "") for d in r.json()["response"]["docs"]})
    return titles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(HERE / "queries" / "consultas_candidatas.xlsx"))
    ap.add_argument("--sheet", default="Consultas")
    ap.add_argument("--api", default="http://localhost:9083")
    ap.add_argument("--solr", default="http://localhost:9085")
    ap.add_argument("--corpus", default="cpv_5_2024")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cpv79_also", action="store_true")
    ap.add_argument("--out_dir", default=str(HERE / "results"))
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    qs = pd.read_excel(args.queries, sheet_name=args.sheet, dtype=str)
    labels = topic_ids_by_label(args.solr, THEMATIC_MODEL)
    missing = sorted(set(qs["topico_tematico"].str.strip()) - set(labels))
    if missing:
        sys.exit(f"Topic labels not found in {THEMATIC_MODEL}: {missing}")

    base = {"corpus_collection": args.corpus, "start": 0, "rows": args.k}
    p_keyword = {"searchable_field": "SearcheableField", "sort_by_order": "score:desc"}

    def run(mode, q, filter_cpv=None):
        extra = {"filter_cpv": filter_cpv} if filter_cpv else {}
        if mode == "keyword":
            docs = api_get(args.api, "queries/getDocsByYearAugmented",
                           {**base, **p_keyword, **extra, "keyword": q["consulta_palabras_clave"]}, args.timeout)
            return [(d["id"], d.get("title"), d.get("score")) for d in docs]
        if mode == "semantic":
            docs = api_get(args.api, "queries/getDocsSimilarToFreeTextEmb",
                           {**base, **extra, "free_text": q["consulta_semantica"]}, args.timeout)["mostSimilar"]
            return [(d["id"], d.get("title"), d.get("score")) for d in docs]
        if mode == "thematic":
            docs = api_get(args.api, "queries/getTopicTopDocs",
                           {**base, "cpv": "79", "granularity": "high",
                            "topic_id": labels[q["topico_tematico"].strip()]}, args.timeout)
            return [(d["id"], None, d.get("topic_relevance")) for d in docs]
        raise ValueError(mode)

    runs = [("results", m, None) for m in ["keyword", "semantic", "thematic"]]
    if args.cpv79_also:
        runs += [("results_cpv79", m, "79") for m in ["keyword", "semantic"]]

    rows, errors = [], []
    for _, q in qs.iterrows():
        for out_name, mode, fcpv in runs:
            try:
                res = run(mode, q, fcpv)[:args.k]
            except Exception as e:
                errors.append((q["qid"], out_name, mode, str(e)))
                print(f"[ERROR] {q['qid']} {mode} {out_name}: {e}", file=sys.stderr)
                continue
            for pos, (pid, title, score) in enumerate(res, 1):
                rows.append({"_out": out_name, "qid": q["qid"], "modo": mode, "posicion": pos,
                             "place_id": pid, "titulo": title, "puntuacion": score})
            print(f"{q['qid']} {mode}{' (cpv79)' if fcpv else ''}: {len(res)}")

    df = pd.DataFrame(rows)
    # Titles for the modes whose endpoint does not return them (thematic)
    need = df["titulo"].isna()
    if need.any():
        t = titles_from_solr(args.solr, args.corpus, df.loc[need, "place_id"].tolist())
        df.loc[need, "titulo"] = df.loc[need, "place_id"].map(t)
    df["titulo"] = df["titulo"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["qid", "modo", "posicion", "place_id", "titulo", "puntuacion"]
    for name, g in df.groupby("_out"):
        g[cols].to_csv(out_dir / f"{name}.csv", index=False)
        counts = g.groupby(["qid", "modo"]).size()
        short = counts[counts < args.k]
        print(f"{name}.csv: {len(g)} rows" + (f" | fewer than {args.k}: {short.to_dict()}" if len(short) else ""))

    print(f"Written to {out_dir}" + (f" | {len(errors)} errors (see stderr)" if errors else ""))


if __name__ == "__main__":
    main()
