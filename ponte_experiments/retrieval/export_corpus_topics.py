"""
Export the indexed PLACE corpus (cpv_5_2024) with CPV codes, generated objective
and, for CPV 79 tenders, the topics assigned by the two CPV 79 topic models.

The export is built from the same files that are indexed into Solr
(data/cpv_5_2024.parquet and data/0_79_*_topics/), so it does not need Solr
to be running. Topic weights come from thetas.npz, the same matrix that
Model.get_model_info_update turns into the `doctpc_<model>` payload field.

Outputs (in --out_dir):
  corpus_export.parquet   one row per tender; topics as list<struct>
  corpus_export.csv       same, with topics flattened to "label (weight); ..."
  topic_labels.csv        model, granularity, topic_id, label, top words

Usage:
  python ponte_experiments/retrieval/export_corpus_topics.py --out_dir data/exports
"""
import argparse
import pathlib

import pandas as pd
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root

# granularity -> model folder (as in get_model_collection_by_cpv_granularity:
# fewer topics = "low", more topics = "high")
MODELS = {"low": "0_79_8_topics", "high": "0_79_17_topics"}


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def read_corpus_ids(model_dir):
    # Same id parsing as Model.get_model_info_update
    ids = []
    for line in read_lines(model_dir / "train_data" / "corpus.txt"):
        id_ = line.rsplit("\t0\t")[0].strip().strip('"')
        ids.append(id_.split("_")[0])
    return ids


def load_model(model_dir):
    tm = model_dir / "model_data" / "TMmodel"
    labels = read_lines(tm / "tpc_labels.txt")
    descs = read_lines(tm / "tpc_descriptions.txt")
    thetas = sp.load_npz(tm / "thetas.npz").tocsr()
    ids = read_corpus_ids(model_dir)
    assert thetas.shape == (len(ids), len(labels)) == (len(ids), len(descs)), \
        f"Inconsistent model files in {model_dir}"

    doc_topics = {}
    for i, id_ in enumerate(ids):
        row = thetas.getrow(i)
        total = row.sum()
        tpcs = [
            {"topic_id": int(k), "label": labels[k],
             "weight": round(float(v / total), 4)}
            for k, v in zip(row.indices, row.data) if v > 0
        ]
        doc_topics[id_] = sorted(tpcs, key=lambda t: -t["weight"])

    topic_df = pd.DataFrame({
        "topic_id": range(len(labels)),
        "label": labels,
        "top_words": descs,
    })
    return doc_topics, topic_df


def fmt_topics(tpcs):
    if not isinstance(tpcs, list):
        return ""
    return "; ".join(f"t{t['topic_id']} {t['label']} ({t['weight']:.3f})" for t in tpcs)


def split_cpvs(s):
    if not isinstance(s, str) or not s.strip():
        return []
    return [c.strip() for c in s.split(",") if c.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "cpv_5_2024.parquet"))
    ap.add_argument("--models_dir", default=str(ROOT / "data"))
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "exports"))
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        args.corpus,
        columns=["place_id", "title", "cpv", "cpv_predicted", "generated_objective"],
    )
    out = pd.DataFrame({
        "place_id": df["place_id"],
        "title": df["title"].fillna("").str.strip(),
        "cpv_place": df["cpv"].apply(split_cpvs),
        "cpv_inferred": df["cpv_predicted"].fillna("").astype(str).str.strip(),
        "generated_objective": df["generated_objective"].fillna(""),
    })
    out["is_cpv79"] = out["cpv_place"].apply(lambda cs: any(c.startswith("79") for c in cs))

    topic_tables = []
    for gran, folder in MODELS.items():
        doc_topics, topic_df = load_model(pathlib.Path(args.models_dir) / folder)
        col = f"topics_{gran}"
        out[col] = out["place_id"].map(doc_topics)
        out[f"main_topic_{gran}"] = out[col].apply(
            lambda t: t[0]["label"] if isinstance(t, list) and t else None)
        out[f"main_topic_{gran}_weight"] = out[col].apply(
            lambda t: t[0]["weight"] if isinstance(t, list) and t else None)
        topic_df.insert(0, "granularity", gran)
        topic_df.insert(0, "model", folder)
        topic_tables.append(topic_df)

    out["in_topic_model"] = out["topics_low"].notna()

    cols = ["place_id", "title", "cpv_place", "cpv_inferred", "generated_objective",
            "is_cpv79", "in_topic_model",
            "main_topic_low", "main_topic_low_weight", "topics_low",
            "main_topic_high", "main_topic_high_weight", "topics_high"]
    out = out[cols]

    out.to_parquet(out_dir / "corpus_export.parquet", index=False)

    csv = out.copy()
    csv["cpv_place"] = csv["cpv_place"].apply(", ".join)
    for gran in MODELS:
        csv[f"topics_{gran}"] = csv[f"topics_{gran}"].apply(fmt_topics)
    csv.to_csv(out_dir / "corpus_export.csv", index=False)

    pd.concat(topic_tables).to_csv(out_dir / "topic_labels.csv", index=False)

    print(f"Rows: {len(out)} | CPV 79 (original): {out.is_cpv79.sum()} | "
          f"with topics: {out.in_topic_model.sum()}")
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
