#!/usr/bin/env python3
"""
Selection of block 2 of the reference objectives (Supplementary Material B, Section B4) and creation of
its annotation workbook (instructions to the annotator in Spanish).

Pool: the 1,000 tenders of the evaluation sample, excluding the 19 tenders of the human evaluation
(block 1), documents with download errors, exact duplicate texts, and technical specifications shorter
than 1,000 or longer than 40,000 characters. 10 insiders and 10 outsiders are drawn (random.Random(42)),
with a first pass that favors 2-digit CPV divisions not yet represented.

Usage (from ponte_experiments/):
    python data_preparation/build_block2.py data/evaluation_sample/insiders_outsiders_500_500.parquet
Output: gold_bloque2/ with the blank workbook and the text of each technical specification. The
workbook filled in by the annotator is data/reference_objectives/block2.xlsx.
"""
import sys, os, re, random
import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Font, Alignment, PatternFill

PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/evaluation_sample/insiders_outsiders_500_500.parquet"
N_EACH  = 10          # por estrato (insiders / outsiders)
SEED    = 42
LEN_MIN, LEN_MAX = 1000, 40000   # ventana de longitud (car.) para que sean anotables
CPV_COL = "ContractFolderStatus.ProcurementProject.RequiredCommodityClassification.ItemClassificationCode"
OUT = "gold_bloque2"

EXCLUIR_19 = {
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/14558494",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/14577802",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/14984863",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/15314304",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/15427027",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/15541939",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/15865123",
 "https://contrataciondelestado.es/sindicacion/PlataformasAgregadasSinMenores/15865231",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/13439070",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/13480336",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/13736454",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/14588585",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/14622995",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/15233263",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/15233481",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/15439299",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/15660878",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/16051735",
 "https://contrataciondelestado.es/sindicacion/licitacionesPerfilContratante/16051751",
}

def stratum(pid):
    s = str(pid)
    if "licitacionesPerfilContratante" in s: return "insider"
    if "PlataformasAgregadasSinMenores" in s: return "outsider"
    return "otro"

def cpv2(v):
    m = re.search(r"\d{2}", str(v))
    return m.group(0) if m else "??"

def pick(pool_df, n, rng):
    """Muestreo con preferencia por CPV diverso (prefijo de 2 dígitos)."""
    idx = list(pool_df.index); rng.shuffle(idx)
    seen, chosen = set(), []
    for i in idx:                       # 1ª pasada: CPV no visto
        if len(chosen) >= n: break
        c = cpv2(pool_df.at[i, CPV_COL])
        if c not in seen:
            seen.add(c); chosen.append(i)
    for i in idx:                       # 2ª pasada: completar
        if len(chosen) >= n: break
        if i not in chosen: chosen.append(i)
    return chosen

def main():
    df = pd.read_parquet(PARQUET)
    tt = df["texto_tecnico"].astype(str)
    ok = (df["resultado_tecnico"].astype(str) == "Descargado correctamente")
    good_len = tt.str.len().between(LEN_MIN, LEN_MAX)
    not19 = ~df["place_id"].isin(EXCLUIR_19)
    dedup = ~tt.duplicated(keep="first")
    pool = df[ok & good_len & not19 & dedup].copy()
    pool["stratum"] = pool["place_id"].map(stratum)
    print(f"pool filtrado: {len(pool)}  (insiders={ (pool.stratum=='insider').sum() }, "
          f"outsiders={ (pool.stratum=='outsider').sum() })")

    rng = random.Random(SEED)
    sel = []
    for strat in ("insider", "outsider"):
        sub = pool[pool.stratum == strat]
        take = pick(sub, N_EACH, rng)
        sel += take
        if len(take) < N_EACH:
            print(f"  aviso: solo {len(take)} disponibles en {strat}")
    # completar hasta 2*N_EACH si algún estrato se quedó corto
    target = 2 * N_EACH
    if len(sel) < target:
        rest = [i for i in pool.index if i not in sel]; rng.shuffle(rest)
        sel += rest[:target - len(sel)]
    seldf = pool.loc[sel].reset_index(drop=True)
    seldf["doc_id"] = [f"docB{i+1:02d}" for i in range(len(seldf))]
    seldf["source_file"] = seldf["doc_id"] + ".txt"

    print("\n=== SELECCIÓN BLOQUE 2 ===")
    for _, r in seldf.iterrows():
        print(f"  {r['doc_id']}  {r['stratum']:8s}  CPV {cpv2(r[CPV_COL])}  "
              f"len={len(str(r['texto_tecnico'])):6d}  {str(r['place_id'])[-8:]}")
    print("CPV distintos (2 díg.):", sorted({cpv2(r[CPV_COL]) for _, r in seldf.iterrows()}))

    # --- escribir fuentes ---
    os.makedirs(f"{OUT}/sources", exist_ok=True)
    for _, r in seldf.iterrows():
        open(f"{OUT}/sources/{r['source_file']}", "w", encoding="utf-8").write(str(r["texto_tecnico"]))

    # --- workbook (objetivos + spans) ---
    wb = Workbook(); ws = wb.active; ws.title = "objetivos"
    ws.append(["n","doc_id","place_id","url","source_file","source_preview",
               "gold_objective","source_lang","objective_explicit","annotatable","notes"])
    for c in ws[1]: c.font=Font(bold=True); c.fill=PatternFill("solid",fgColor="D9E1F2")
    linkcol = "url" if "url" in seldf.columns else "link"
    def _linkstr(v):
        if isinstance(v, dict): return v.get("tecnico") or v.get("administrativo") or ""
        if isinstance(v, (list, tuple)): return " | ".join(map(str, v))
        return "" if v is None else str(v)
    for i, r in seldf.iterrows():
        ws.append([i+1, r["doc_id"], str(r["place_id"]), _linkstr(r.get(linkcol,"")), r["source_file"],
                   str(r["texto_tecnico"])[:2000], "","","","",""])
    for col,w in {"A":4,"B":8,"C":42,"D":30,"E":12,"F":60,"G":60,"H":11,"I":16,"J":11,"K":30}.items():
        ws.column_dimensions[col].width=w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment=Alignment(wrap_text=True, vertical="top")
    nrows = len(seldf)
    dv_lang=DataValidation(type="list",formula1='"es,ca,gl,eu,otro"',allow_blank=True)
    dv_yn=DataValidation(type="list",formula1='"si,no"',allow_blank=True)
    ws.add_data_validation(dv_lang); ws.add_data_validation(dv_yn)
    dv_lang.add(f"H2:H{nrows+1}"); dv_yn.add(f"I2:I{nrows+1}"); dv_yn.add(f"J2:J{nrows+1}")
    ws.freeze_panes="A2"

    sp = wb.create_sheet("spans")
    sp.append(["doc_id","span_text","tipo","notes"])
    for c in sp[1]: c.font=Font(bold=True); c.fill=PatternFill("solid",fgColor="E2EFDA")
    for col,w in {"A":9,"B":90,"C":16,"D":30}.items(): sp.column_dimensions[col].width=w
    dv_doc=DataValidation(type="list",formula1='"'+",".join(seldf["doc_id"])+'"',allow_blank=True)
    dv_tipo=DataValidation(type="list",formula1='"objeto,descripcion,justificacion,otro"',allow_blank=True)
    sp.add_data_validation(dv_doc); sp.add_data_validation(dv_tipo)
    dv_doc.add("A2:A400"); dv_tipo.add("C2:C400")
    for r in range(2,401): sp.cell(row=r,column=2).alignment=Alignment(wrap_text=True, vertical="top")
    sp.freeze_panes="A2"

    le = wb.create_sheet("LEEME")
    for k,l in enumerate([
      "BLOQUE 2 — ~20 docs representativos (insiders/outsiders), para ablación contra gold y representatividad (R5.2).",
      "Misma mecánica que el bloque 1: [objetivos] 1 fila/doc; [spans] 1 fila por pasaje (doc_id del desplegable,",
      "span_text verbatim del txt, tipo opcional). Anota A CIEGAS (no mires referencia_bloque2_NO_ABRIR.csv).",
      "Fuentes completas en sources/docB NN.txt.",
    ],1): le.cell(row=k,column=1,value=l)
    le.column_dimensions["A"].width=125
    wb.save(f"{OUT}/gold_annotation_bloque2.xlsx")

    # --- referencia (solo título; NO abrir hasta terminar) ---
    ref = seldf[["doc_id","place_id","stratum",CPV_COL,"title"]].rename(columns={CPV_COL:"cpv"})
    ref["cpv"] = ref["cpv"].astype(str)
    ref.to_csv(f"{OUT}/referencia_bloque2_NO_ABRIR.csv", index=False)
    print(f"\nOK -> {OUT}/  ({len(seldf)} docs). Anota gold_annotation_bloque2.xlsx a ciegas.")

if __name__ == "__main__":
    main()
