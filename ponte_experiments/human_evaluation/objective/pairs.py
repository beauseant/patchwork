"""
Loader of the pairwise judgments of Objective Extraction, shared by the analysis scripts.

* First round (19 tenders, both tasks): annotations/objective_extraction/Selected_Comparisons.csv and the
  Potato exports A1.jsonl, A2.jsonl.
* Second round (11 tenders, generative task only): annotations/objective_extraction/r2/
  Selected_Comparisons_r2.csv and the returned workbooks A1.xlsx, A2.xlsx (sheet "Anotación", column "juicio").

The annotators A1 and A2 are the same people in both rounds. Returns one row per comparison with the
columns id, place_id, task_type, a, b (full model identifiers), l1, l2 (labels of A1 and A2), and
batch ("original" for the 19 tenders of the first round, "added" for the 11 tenders of the second).
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANN = ROOT / "annotations" / "objective_extraction"
LABELS = ["A es mejor", "B es mejor", "Ambos son malos"]
ALIAS = {"falcon": "falcon3-10b-instruct-fp16", "gpt-4o-mini": "gpt-4o-mini-2024-07-18"}
SHORT = {v: k for k, v in ALIAS.items()}


def _potato_labels(path):
    """id -> label, from a Potato export (JSON list or JSONL)."""
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        recs = json.loads(text)
        recs = recs if isinstance(recs, list) else [recs]
    except json.JSONDecodeError:
        recs = [json.loads(l) for l in text.splitlines() if l.strip()]
    out = {}
    for r in recs:
        sel = r.get("label_annotations", {}).get("selected_model", {})
        lab = next(iter(sel)) if isinstance(sel, dict) and sel else sel if isinstance(sel, str) else None
        if lab in LABELS:
            out[str(r.get("id") or r.get("place_id"))] = lab
    return out


def load_comparisons(include_added=True):
    d = pd.read_csv(ANN / "Selected_Comparisons.csv")
    d["id"] = d.id.astype(str)
    d["l1"] = d.id.map(_potato_labels(ANN / "A1.jsonl"))
    d["l2"] = d.id.map(_potato_labels(ANN / "A2.jsonl"))
    d["batch"] = "original"
    parts = [d]
    if include_added:
        e = pd.read_csv(ANN / "r2" / "Selected_Comparisons_r2.csv")
        for lab, f in [("l1", "A1.xlsx"), ("l2", "A2.xlsx")]:
            w = pd.read_excel(ANN / "r2" / f, sheet_name="Anotación")
            assert (w.id.values == e.id.values).all()
            e[lab] = w.juicio.values
        e["id"] = "r2_" + e.id.astype(str)
        e["batch"] = "added"
        parts.append(e)
    d = pd.concat(parts, ignore_index=True)
    d["a"] = d.item_a_model.map(lambda m: ALIAS.get(m, m))
    d["b"] = d.item_b_model.map(lambda m: ALIAS.get(m, m))
    assert d[["l1", "l2"]].isin(LABELS).all().all(), "every comparison must be judged by both annotators"
    return d[["id", "place_id", "task_type", "a", "b", "l1", "l2", "batch"]]
