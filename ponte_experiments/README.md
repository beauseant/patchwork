# PONTE: experiments, annotations, and reproducibility material

This folder contains the material needed to reproduce the evaluation reported in

> L. Calvo-Bartolomé, S. Blanco-Fortes, E. Cedeño, R. Notivol Bezares, O. Corcho, J. Arenas-García.
> *PONTE: An NLP Pipeline for Transparent and Efficient Procurement.* Submitted to *Knowledge-Based Systems* (KNOSYS-D-26-16915), second revision, December 2026.

The complete experimental protocol is described in **Supplementary Material B** of the paper (`supplementary_B.pdf`). This README maps each result of the paper to the code and data that produce it.

## Code versions

| What | Where |
| --- | --- |
| Objective Extraction module used for all reported results (context selection, prompts, LLM calls) | commit [`0c6a827`](https://github.com/beauseant/patchwork/tree/0c6a827), `backend/np-tools/src/core/objective_extractor/` (configuration: `config/config_o.yaml`) |
| Original analysis code of the human evaluation (Potato interface, `parse2.py`) | `experiments/objective_extractor/` |
| Pinned Python environment of commit `0c6a827` | `environment/req_oct2025.lock` (see `environment/README.md`) |
| Requirements Extraction module (notebook that generated the evaluated outputs) | `requirements_extraction/notebook/` |
| Evaluation, annotation, ablation, and cost scripts | this folder (added after `0c6a827`; the scripts that run the extractor import it from a checkout of that commit and do not modify it) |

Scripts that run the extractor (`ablation/ablation_run.py`, `cost/timing_run.py`) must be launched from the root of a checkout of `0c6a827`:

```bash
git worktree add ../patchwork_0c6a827 0c6a827
```

All other scripts are run from `ponte_experiments/` and read and write files inside it. Precomputed outputs of every step are included in the corresponding `results/` folders, so each table can be reproduced without calling any LLM.

## Map of results

| Paper | Content | Script(s) | Main inputs | Outputs |
| --- | --- | --- | --- | --- |
| Sec. 5.1, Supp. B4 | Evaluation sample; block 2 of the reference objectives (block 3: 10 of the 11 tenders added to the generative evaluation) | `data_preparation/build_block2.py` | `data/evaluation_sample/` | `data/reference_objectives/block2.xlsx`, `block3.xlsx` (after annotation) |
| Table 4, Sec. 5.1.1.1, Supp. B5, B7 | Human evaluation of Objective Extraction (19 tenders in the extractive task, 30 in the generative task): agreement, points per comparison, bootstrap, pairwise tests | `human_evaluation/objective/objective_human_eval.py` | `annotations/objective_extraction/` | `human_evaluation/objective/results/` |
| Table 5, Supp. B6 | Automatic metrics vs. human judgments (title and reference objectives; model and instance level; bootstrap intervals over tenders) | `automatic_metrics/metrics_vs_references.py`, `automatic_metrics/title_metrics_1000.py`, `automatic_metrics/table5_alignment.py` | `data/model_outputs/objective/`, `data/reference_objectives/`, `annotations/objective_extraction/` | `automatic_metrics/results/` |
| Fig. 5 | Per-model ranking distributions (objectives) | `automatic_metrics/fig5_rank_distributions.py` | as above | `automatic_metrics/results/fig5_*` |
| Fig. 4, Supp. B8 (Table B4) | Inference cost vs. human preference | `cost/timing_run.py`, `cost/timing_summary.py`, `cost/fig4_cost_quality.py` | `data/model_outputs/objective/`, `data/reference_objectives/` | `cost/results/` |
| Tables 6–7, Fig. 6, Supp. B5, B7 | Human evaluation of Requirements Extraction and alignment with automatic metrics (with bootstrap intervals) | `human_evaluation/requirements/make_annotation_files.py`, `automatic_metrics/requirements/req_metrics.py`, `human_evaluation/requirements/analyze_requirements.py` | `requirements_extraction/outputs/`, `annotations/requirements_extraction/` | `human_evaluation/requirements/results/` |
| Sec. 5.2, Tables 9–10, Supp. B10 | CPV classification | `cpv_classification/` | see `cpv_classification/README.md` | |
| Appendix C.1, Table 11 | Retrieval quality of the context-selection step against annotated evidence passages | `ablation/ablation_run.py`, `ablation/retrieval_quality.py` | `data/reference_objectives/` (sheet `spans`) | `ablation/results/table11_retrieval.csv` |
| Appendix C.2, Table 12 | RAG vs. full-document prompting | `ablation/ablation_run.py`, `ablation/ablation_metrics.py`, `ablation/rag_vs_full.py` | `data/reference_objectives/` | `ablation/results/table12_rag_vs_full.csv`; `sample_doc_chars.csv` (length of the 1,000 specifications) |
| Supp. B11, Table B10 | RAG vs. full-document prompting without the truncated or translated tenders | `ablation/rag_vs_full_sensitivity.py` | `ablation/results/` | `ablation/results/tableB10_rag_vs_full_sensitivity.csv` |
| Sec. 5.1.3, Table 8, Supp. B12, Table B11 | Evaluation of the selected models against the source documents | `source_validation/make_samples.py`, `source_validation/analyze_source_validation.py` | `source_validation/samples.csv`, `annotations/source_validation/` | `source_validation/results/` |
| Appendix D, Table 13 | Corpus-level evaluation of keyword, semantic, and thematic retrieval | `retrieval/run_retrieval_eval.py`, `retrieval/evaluate_retrieval.py` | `retrieval/queries/`, `retrieval/judgments/` | `retrieval/results/` |
| Supp. B3, Table B2 | Extractive abstention of each model | `automatic_metrics/extractive_abstention.py` | `data/evaluation_sample/`, `data/model_outputs/objective/` | `automatic_metrics/results/tableB2_extractive_abstention.csv` |
| Supp. B1 | Context selection at `0c6a827` is deterministic (19 tenders) | `verification/check_telemetry.py` | `data/model_outputs/objective/`, `verification/prep_times_19.csv` | `verification/paper_vs_new_telemetry_19.csv` |

## Annotations

* `annotations/objective_extraction/`: the 570 sampled comparisons of the 19 original tenders (`Selected_Comparisons.csv`, the same file as in `experiments/objective_extractor/potato/tasks/phase1/data_files/`) and the judgments of the two annotators (`A1.jsonl`, `A2.jsonl`, Potato exports). `r2/` contains the 165 comparisons of the 11 tenders added to the generative task (`Selected_Comparisons_r2.csv`) and the returned workbooks of the same two annotators (`A1.xlsx`, `A2.xlsx`; column `juicio`). In one of these tenders, `falcon` and `gemma3-4b` produced the same generated objective, so the comparisons that involve either of them are interchangeable between the two models; this does not affect any reported result. `human_evaluation/objective/pairs.py` reads both rounds.
* `annotations/requirements_extraction/`: the blank workbooks given to the two annotators (`blank_A1.xlsx`, `blank_A2.xlsx`), the returned workbooks (`A1.xlsx`, `A2.xlsx`, 855 comparisons each), and the key that maps each row to its tender, category, and pair of models (`pairs_key.csv`). `make_annotation_files.py` regenerates the key exactly and the workbooks up to line breaks in six long cells.
* `annotations/source_validation/`: the returned workbooks of the evaluation against the source documents (`objectives/` and `requirements/`, `A1.xlsx` and `A2.xlsx` each) and the keys that map each row to its tender and category (`key.csv`).
* `retrieval/judgments/`: the relevance judgments of the retrieval evaluation (`A1.xlsx`, `A2.xlsx`).
* `data/reference_objectives/`: reference objectives for 49 tenders and evidence passages for 39 of them (see `data/README.md`).

Labels are in Spanish: *A es mejor* (A is better), *B es mejor* (B is better), *Ambos son malos* (both are inadequate). Labels of the other tasks are explained in the instructions sheet of each workbook. Annotators are identified only as A1 and A2 within each module; the annotators of the requirements evaluation also judged retrieval relevance (same A1 and A2). No LLM was used to produce any annotation or reference.

## Requirements

See `environment/README.md`. The analysis scripts only need `pandas`, `numpy`, `scipy`, `scikit-learn`, `openpyxl`, `matplotlib`, and `pyarrow` (`environment/requirements_analysis.txt`). The scripts that compute automatic metrics also need `rouge_score` and `bert_score` (`xlm-roberta-large`), and those that run the extractor need an Ollama server with the models listed in Supplementary Material B, Table B2.
