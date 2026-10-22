# Environments

* `req_oct2025.lock`: Python environment of the Objective Extraction module at commit `0c6a827`, resolved
  with the package versions available at the date of that commit
  (`uv pip compile backend/np-tools/requirements.txt --exclude-newer 2025-10-22`; e.g., transformers 4.56.0,
  sentence-transformers 3.4.1, ollama 0.6.0, bert_score 0.3.13). It is needed by the scripts that run the
  extractor (`ablation/ablation_run.py`, `cost/timing_run.py`) and by `automatic_metrics/metrics_vs_references.py`.
  Install it with `uv pip sync req_oct2025.lock` (or `pip install -r req_oct2025.lock`).
  On the NVIDIA GB10 system used for the cost measurements and the ablation, PyTorch was kept at
  2.14.1+cu130, the build available for that hardware, instead of the version resolved in the lock file.
* `requirements_analysis.txt`: packages used by the analysis scripts (tables, figures, statistics).

LLMs are served with Ollama (models and exact identifiers in Supplementary Material B, Table B2);
`gpt-4o-mini-2024-07-18` is queried through the OpenAI API.
