#!/usr/bin/env python
"""
Samples of the evaluation against the source documents (Section 5.1.3 of the paper; Supplementary
Material B, Section B12). Checks that source_validation/samples.csv is consistent with the draws.

  * objectives: the 30 tenders of the pairwise evaluation of generated objectives (no new draw);
  * requirements: random.sample(range(1000), 30) with random.seed(20261209) over the 1,000 insider tenders
    of the requirements set, in the order of requirements_extraction/outputs/sample_1000/*.json. One of the
    drawn tenders has no published administrative specification (PCAP) and was replaced by another tender
    of the set, chosen at random (REPLACEMENT below).
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "human_evaluation" / "objective"))
from pairs import load_comparisons  # noqa: E402

S = pd.read_csv(HERE / "samples.csv")
REPLACEMENT = "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/14081849"

# objectives
d = load_comparisons()
gen = set(d[d.task_type == "generative"].place_id)
assert set(S[S.module == "objectives"].place_id) == gen and len(gen) == 30
print("objectives: the 30 tenders of the pairwise evaluation")

# requirements
recs = json.load(open(ROOT / "requirements_extraction" / "outputs" / "sample_1000" / "mixtral_8x22b.json"))
random.seed(20261209)
drawn = [recs[i] for i in random.sample(range(len(recs)), 30)]
no_pcap = [r["place_id"] for r in drawn if not (r.get("url") or {}).get("administrativo")]
req = S[S.module == "requirements"]
sample = (set(r["place_id"] for r in drawn) - set(no_pcap)) | {REPLACEMENT}
assert len(no_pcap) == 1 and set(req.place_id) == sample and len(req) == 30
print(f"requirements: 29 drawn tenders and the replacement of {no_pcap[0]} (no PCAP): {REPLACEMENT}")
