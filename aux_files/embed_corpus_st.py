"""
Compute document embeddings exactly as data_preparation/embedder.py does,
without the `datasets` dependency, so it can run inside the np-tools container:

  - text: one column of the input parquet (generated_objective)
  - chunking: tokenizer-based windows of `chunk_size` tokens with
    `chunk_overlap` overlap, stopping at the first window that reaches the
    end of the text; chunk_size is capped to the model's
    max_seq_length (as embedder.py does with adjust_chunk_size=True)
  - each chunk embedded with SentenceTransformer (L2-normalized)
  - document embedding = mean of chunk embeddings, L2-renormalized

Output parquet: place_id, embeddings (list<float32>), n_chunks

Usage (inside np-tools, where ../data is mounted at /data/source):
  python embed_corpus_st.py --input /data/source/exports/emb_mlm/sample500.parquet \
      --output /data/source/exports/emb_mlm/sample500_emb.parquet \
      --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


def chunk_texts(tokenizer, texts, ids, chunk_size, chunk_overlap):
    # Same logic as _chunk_batch_fn in data_preparation/embedder.py
    tokenizer.model_max_length = int(1e9)
    stride = chunk_size - chunk_overlap
    if stride <= 0:
        stride = max(1, chunk_size // 2)
    doc_ids, chunks = [], []
    for text, doc_id in zip(texts, ids):
        if not text:
            continue
        input_ids = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
        for i in range(0, len(input_ids), stride):
            this_chunk = input_ids[i:i + chunk_size]
            if not this_chunk:
                continue
            doc_ids.append(doc_id)
            chunks.append(tokenizer.decode(this_chunk))
            # Stop once a window reaches the end of the text: the next window
            # would only repeat its tail. This is what the run that produced
            # the indexed embeddings did (verified: cos = 1.0 with all-MiniLM-L6-v2),
            # although the current data_preparation/embedder.py keeps that tail.
            if i + chunk_size >= len(input_ids):
                break
    return doc_ids, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--id_col", default="place_id")
    ap.add_argument("--text_col", default="generated_objective")
    ap.add_argument("--chunk_size", type=int, default=256)
    ap.add_argument("--chunk_overlap", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    t0 = time.time()
    st = SentenceTransformer(args.model, device=args.device)
    chunk_size, overlap = args.chunk_size, args.chunk_overlap
    limit = getattr(st, "max_seq_length", 512)
    if chunk_size > limit:
        chunk_size = limit
        if overlap >= chunk_size:
            overlap = int(chunk_size * 0.25)
    print(f"model={args.model} max_seq_length={limit} chunk_size={chunk_size} overlap={overlap}", flush=True)

    df = pd.read_parquet(args.input, columns=[args.id_col, args.text_col])
    doc_ids, chunks = chunk_texts(st.tokenizer, df[args.text_col].tolist(),
                                  df[args.id_col].tolist(), chunk_size, overlap)
    print(f"docs={len(df)} chunks={len(chunks)} (chunking {time.time() - t0:.1f}s)", flush=True)

    t1 = time.time()
    embs = st.encode(chunks, batch_size=args.batch_size, show_progress_bar=False,
                     convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    t_enc = time.time() - t1
    print(f"encoding {t_enc:.1f}s ({len(chunks) / max(t_enc, 1e-9):.1f} chunks/s)", flush=True)

    # Mean pooling per document + L2 renormalization (same as embedder.py)
    codes, uniques = pd.factorize(pd.Series(doc_ids), sort=False)
    sums = np.zeros((len(uniques), embs.shape[1]), dtype=np.float64)
    np.add.at(sums, codes, embs)
    counts = np.bincount(codes)
    docs = (sums / counts[:, None]).astype(np.float32)
    docs /= (np.linalg.norm(docs, axis=1, keepdims=True) + 1e-12)

    out = pd.DataFrame({args.id_col: uniques, "embeddings": list(docs), "n_chunks": counts})
    out.to_parquet(args.output, index=False)
    print(f"written {len(out)} docs to {args.output} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
