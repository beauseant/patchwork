"""
Replace the `embeddings` field of the documents in a Solr corpus collection
with the vectors in a parquet file, using atomic updates (only that field
changes; all the other fields are stored, so Solr keeps them).

Usage:
  python aux_files/update_solr_embeddings.py \
      --embeddings data/exports/emb_mlm/embeddings_mlm.parquet --limit 1   # test one doc
  python aux_files/update_solr_embeddings.py \
      --embeddings data/exports/emb_mlm/embeddings_mlm.parquet             # all
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True, help="parquet with place_id and embeddings")
    ap.add_argument("--solr", default="http://localhost:9085")
    ap.add_argument("--collection", default="cpv_5_2024")
    ap.add_argument("--id_col", default="place_id")
    ap.add_argument("--emb_col", default="embeddings")
    ap.add_argument("--field", default="embeddings")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="only update the first N docs (testing)")
    args = ap.parse_args()

    df = pd.read_parquet(args.embeddings, columns=[args.id_col, args.emb_col])
    if args.limit:
        df = df.head(args.limit)
    assert df[args.id_col].is_unique
    dims = df[args.emb_col].apply(len)
    assert (dims == args.dim).all(), f"wrong dimensions: {dims.value_counts().to_dict()}"

    url = f"{args.solr}/solr/{args.collection}/update"
    t0 = time.time()
    for start in range(0, len(df), args.batch):
        chunk = df.iloc[start:start + args.batch]
        docs = [{"id": pid, args.field: {"set": [float(x) for x in np.asarray(v)]}}
                for pid, v in zip(chunk[args.id_col], chunk[args.emb_col])]
        r = requests.post(url, data=json.dumps(docs),
                          headers={"Content-Type": "application/json"}, timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"batch at {start}: {r.status_code} {r.text[:500]}")
        print(f"{min(start + args.batch, len(df))}/{len(df)}", flush=True)

    r = requests.get(url, params={"commit": "true"}, timeout=600)
    r.raise_for_status()
    print(f"committed {len(df)} docs in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
