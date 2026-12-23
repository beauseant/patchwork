# Retrieval evaluation

Corpus-level evaluation of the three search modes of the deployed PONTE backend (np-solr-api on Solr 9.1.1), Appendix D and Table 13 of the paper: top-10 results of 32 candidate queries, of which 20 are evaluated with relevance judgments.

## Files

| File | Content |
| --- | --- |
| `queries/consultas_candidatas.xlsx` | The 32 queries (sheet `Consultas`). Each query has a need, a keyword query (`consulta_palabras_clave`), a semantic query (`consulta_semantica`), and a topic label (`topico_tematico`). |
| `run_retrieval_eval.py` | Runs the queries against the API and writes `results/`. |
| `results/results.csv` | 960 rows: 32 queries × 3 modes × top-10. Columns `qid, modo, posicion, place_id, titulo, puntuacion`. |
| `results/results_cpv79.csv` | 640 rows. The keyword and semantic modes restricted to tenders whose original PLACE CPV starts with 79. Same columns. |
| `results/topic_labels.csv` | Labels and keywords of the topics of the two CPV 79 topic models (8 and 17 topics). |
| `export_corpus_topics.py` | Dump of the indexed corpus, used to prepare the queries. For each tender it gives place_id, title, original and inferred CPV, generated objective, and, for CPV 79, the topics with their weights. Writes `corpus_export.parquet` (not included, about 25 MB) and `topic_labels.csv`. |
| `run_query_batch.py` | Generic version for a CSV of free-text queries (`query_id,text`). It was not used for the results above. |
| `judgments/A1.xlsx`, `judgments/A2.xlsx` | Relevance judgments of the two annotators: for each query, the top-10 lists of the three modes pooled, deduplicated, and shuffled; grade 2 (relevant), 1 (partially relevant), or 0 (not relevant). The 20 selected queries are split between the two annotators, and four of them were judged by both. |
| `evaluate_retrieval.py` | Selects the 20 queries by the fixed rule of Appendix D (column `pliegos_titulo_estimados`), checks that they are the judged queries, pools the judgments, and computes P@10, P@10 with grade 2, nDCG@10, and MRR with bootstrap intervals over queries. Writes `results/selected_queries.csv`, `results/per_query_metrics.csv`, and `results/table13_retrieval.csv`. |

To reproduce Table 13 from the stored results, run `python ponte_experiments/retrieval/evaluate_retrieval.py`. To reproduce the top-10 lists, start the backend (`backend/docker-compose.yml`) and run from the repository root:

```bash
python ponte_experiments/retrieval/run_retrieval_eval.py --cpv79_also
```

By default it reads `queries/` and writes `results/`. The API is at `http://localhost:9083` and Solr at `http://localhost:9085`.

## Configuration

Index: collection `cpv_5_2024`, 43,279 tenders. The `keyword` and `semantic` modes search the whole index. The `thematic` mode only covers the 6,968 CPV 79 tenders in the topic model.

| Mode | Endpoint and parameters | What is searched | `puntuacion` |
| --- | --- | --- | --- |
| `keyword` | `GET /queries/getDocsByYearAugmented/` with `keyword=<consulta_palabras_clave>`, `searchable_field=SearcheableField`, `sort_by_order=score:desc`, `rows=10` | Solr query `SearcheableField:(<keywords>)`, BM25, terms combined with OR. `SearcheableField` concatenates id, title, generated objective, original and inferred CPV, award criteria, solvency criteria and special conditions. | BM25 score |
| `semantic` | `GET /queries/getDocsSimilarToFreeTextEmb/` with `free_text=<consulta_semantica>`, `rows=10` | `{!knn f=embeddings topK=100}` over the embedding of the generated objective. Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, the same for queries and documents. Documents: chunks of 128 tokens with an overlap of 64; the chunk embeddings are averaged and then normalized. | (1 + cos) / 2 |
| `thematic` | `GET /queries/getTopicTopDocs/` with `cpv=79`, `granularity=high`, `topic_id=<id of topico_tematico>`, `rows=10` | Model `0_79_17_topics` (Mallet LDA, 17 topics, trained on CPV 79 tenders). Tenders are sorted by the weight of the topic, then by `nwords_per_doc`. | Weight of the topic in the tender, in % |

`results_cpv79.csv` adds `filter_cpv=79` to the keyword and semantic calls. The API turns it into the Solr filter `fq=cpv:79*` on the original PLACE CPV codes. The filter is applied before the kNN search, so every query still returns 10 results.

## Differences from the web interface

* **Keyword.** In the web interface the user picks one field from a list, results are restricted to one year, and the table is sorted by date (or by another column). It cannot sort by relevance. Here the search runs over `SearcheableField` (all text fields), with no year filter, sorted by BM25 score. Multi-word queries are grouped as `SearcheableField:(w1 w2)` so that every term is searched in that field.
* **Thematic.** The ranking depends only on the topic, not on the wording of the query, so queries that share a topic get the same top-10. Many tenders have weight 1.0 (100%) for their main topic: 425 of the 6,968 CPV 79 tenders. In 27 of the 32 queries the whole top-10 has weight 100%. Within such ties the order comes from the second sort key, `nwords_per_doc` (number of words of the tender, descending). Positions within the thematic top-10 should therefore be read as a set, not as a ranking.
* **CPV filter.** `filter_cpv` is a new optional parameter of the three search endpoints. The interface does not expose it.
