# Data

* `evaluation_sample/`: the evaluation sample of 1,000 tenders (500 insiders and 500 outsiders, 2024;
  Supplementary Material B, Section B4).
  * `insiders_outsiders_500_500.parquet`: metadata and text of the technical (`texto_tecnico`) and administrative
    (`texto_administrativo`) specifications of each tender. It is the input of the extractor runs
    (`--source_parquet` of `ablation/ablation_run.py` and `cost/timing_run.py`).
  * `cpv_1000.csv`: CPV codes of the 1,000 tenders (used to select block 2 of the reference objectives).
* `reference_objectives/`: human-written reference objectives (sheet `objetivos`, column `gold_objective`) and
  the literal passages of the technical specification that support them (sheet `spans`; `tipo` = objeto /
  descripcion / justificacion / otro, i.e., object / description / justification / other).
  * `block1.xlsx`: the 19 tenders of the human evaluation.
  * `block2.xlsx`: 20 additional tenders (`data_preparation/build_block2.py`).
  * `block3.xlsx`: the 11 tenders added to the pairwise evaluation of generated objectives; 10 have a reference
    objective (column `annotatable`; the remaining tender has no description of the contract object). No
    evidence passages were marked for this block.
  The sheet `LEEME` contains the instructions given to the annotator (in Spanish).
* `model_outputs/objective/`: outputs of the Objective Extraction module at commit `0c6a827` for the 1,000
  tenders, one parquet per model (`insiders_outsiders_500_500.parquet_<model>.parquet`), with the extractive
  and generative objectives, the retrieval telemetry, and the BERTScore and Token F1 against the title
  computed by the extractor. The texts of the specifications are not repeated in these files; they are in
  `evaluation_sample/` (same `place_id`).

Tenders are identified by their PLACE URL (`place_id`). Tender documents and metadata are public data from
the Spanish Public Sector Procurement Platform (PLACE).
