# Annotation workbooks of the human evaluation of Requirements Extraction (Section 5.1.2.1 of the paper;
# Supplementary Material B, Section B5).
# For each of the 19 tenders and each category (award criteria, solvency requirements, special execution
# conditions), 15 pairs are sampled without replacement among the models that returned a non-empty output
# (numpy default_rng(42); tenders in the order of Selected_Comparisons.csv, categories in a fixed order).
# Output A is the alphabetically first model of the pair, as in Objective Extraction. Instructions to the
# annotators are in Spanish.
# Usage (from ponte_experiments/):  python human_evaluation/requirements/make_annotation_files.py
# Outputs: annotations/requirements_extraction/blank_A1.xlsx, blank_A2.xlsx (identical except for the annotator
#          label) and pairs_key.csv (row -> tender, category, and models of options A and B).
import numpy as np, itertools
import pandas as pd, json, os
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OBJ=ROOT/'annotations/objective_extraction/Selected_Comparisons.csv'
Z=str(ROOT/'requirements_extraction/outputs/annotated_19')+'/'
OUT=str(ROOT/'annotations/requirements_extraction')+'/'
MAP={'falcon':'falcon3_10b','llama3.1-8b':'llama_3_1_8b','gemma2-9b':'gemma2_9b','mixtral-8x22b':'mixtral_8x22b',
     'gemma3-4b':'gemma3_4b','gpt-4o-mini':'gpt-4o-mini','llama4-16x17b':'llama4_16x17b','mistral-7b':'mistral_7b',
     'qwen3-32b':'qwen3_32b','qwen3-8b':'qwen3_8b'}
CATS=[('Adjudicación','criterios_adjudicacion','ADJ','criterios de adjudicación'),
      ('Solvencia','criterios_solvencia','SOL','criterios de solvencia'),
      ('Condiciones especiales','condiciones_especiales','CES','condiciones especiales de ejecución')]
LABELS=['A es mejor','B es mejor','Ambos son malos']
d0=pd.read_csv(OBJ); d0=d0[d0.task_type=='generative'].sort_values('id').reset_index(drop=True)
OUTS={m:{r['place_id']:r for r in json.load(open(Z+m+'.json'))} for m in MAP.values()}
order=list(dict.fromkeys(d0.place_id)); num={p:i+1 for i,p in enumerate(order)}
TITLE=dict(zip(d0.place_id,d0.reference_text)); LINK=dict(zip(d0.place_id,d0.link_pdf))
assert len(order)==19 and all(p in OUTS[m] for m in OUTS for p in order)
def txt(m,p,c):
    t=str(OUTS[m][p].get(c) or '').strip()
    return t if t else '[Sin respuesta del modelo]'
rng=np.random.default_rng(42); SAMPLE={}
for p in order:
    for _,field,_,_ in CATS:
        ok=sorted(k for k,m in MAP.items() if str(OUTS[m][p].get(field) or '').strip())
        pairs=list(itertools.combinations(ok,2))
        idx=rng.choice(len(pairs),size=15,replace=False)
        SAMPLE[(p,field)]=[pairs[i] for i in idx]
key=[]
F='Arial'; hdr=PatternFill('solid',fgColor='DDEBF7'); inp=PatternFill('solid',fgColor='FFF2CC')
thin=Side(style='thin',color='BFBFBF'); B=Border(left=thin,right=thin,top=thin,bottom=thin)
CATFILL={'Adjudicación':'E2EFDA','Solvencia':'FCE4D6','Condiciones especiales':'E4DFEC'}
ROWS=[(p,sh,field,a,b) for p in order for sh,field,_,_ in CATS for a,b in SAMPLE[(p,field)]]
def build(annot):
    wb=Workbook(); ins=wb.active; ins.title='Instrucciones'
    lines=[('Evaluación humana – Extracción de requisitos (PONTE)',True),
           (f'Anotador: {annot}',False),('',False),
           ('La pestaña "Anotación" contiene 855 comparaciones: 19 licitaciones × 3 categorías × 15 pares de modelos. Las filas están agrupadas por licitación (45 filas seguidas por licitación: 15 de Adjudicación, 15 de Solvencia y 15 de Condiciones especiales); la columna "Categoría" está coloreada según la categoría.',False),
           ('En cada fila, compare la Opción A y la Opción B como extracción de la categoría indicada a partir del PCAP de la licitación (enlace en la columna PCAP; la columna PLACE enlaza a la ficha de la licitación).',False),
           ('Muchas comparaciones se resuelven a simple vista (por ejemplo, cuando una opción dice que no encontró información o está claramente incompleta). Cuando las dos opciones parezcan razonables, compruebe en el PCAP cuál recoge correcta y completamente lo que pide la categoría. Conviene tener abierto el PCAP mientras se resuelven las 45 filas de cada licitación.',False),
           ('Rellene SOLO la columna "Juicio" (celdas amarillas) eligiendo en el desplegable: "A es mejor", "B es mejor" o "Ambos son malos". La columna "Comentario" es opcional.',False),
           ('Las opciones no indican qué modelo las generó. Anote de forma independiente, sin consultar al otro anotador y sin usar LLMs ni otras herramientas automáticas para decidir.',False),
           ('No modifique, ordene ni borre filas o columnas (puede usar los filtros, pero devuelva el fichero con el orden original).',False),
           ('Ejemplo de fila completada: Juicio = "B es mejor"; Comentario = "A omite la ponderación del precio".',False),
           ('',False),('Progreso',True)]
    for i,(t,b) in enumerate(lines,1):
        c=ins.cell(i,1,t); c.font=Font(name=F,bold=b,size=13 if i==1 else 11); c.alignment=Alignment(wrap_text=True,vertical='top')
    ins.column_dimensions['A'].width=110; ins.column_dimensions['B'].width=14
    r0=len(lines)+1
    ins.cell(r0,1,'Total: comparaciones anotadas').font=Font(name=F,bold=True)
    ins.cell(r0,2,"=COUNTA('Anotación'!I2:I856)&\" / 855\"").font=Font(name=F,bold=True)
    for j,(sh,_,_,_) in enumerate(CATS,1):
        c=ins.cell(r0+j,1,f'{sh}'); c.font=Font(name=F); c.fill=PatternFill('solid',fgColor=CATFILL[sh])
        ins.cell(r0+j,2,f"=COUNTIFS('Anotación'!C2:C856,\"{sh}\",'Anotación'!I2:I856,\"<>\")&\" / 285\"").font=Font(name=F)
    ws=wb.create_sheet('Anotación')
    hdrs=['ID','Licitación','Categoría','Título','PLACE','PCAP','Opción A','Opción B','Juicio','Comentario']
    widths=[8,10,20,32,9,9,70,70,18,30]
    # Juicio is column I (9); Comentario J (10)
    for j,(h,w) in enumerate(zip(hdrs,widths),1):
        c=ws.cell(1,j,h); c.font=Font(name=F,bold=True); c.fill=hdr; c.border=B
        c.alignment=Alignment(horizontal='center',vertical='center'); ws.column_dimensions[c.column_letter].width=w
    dv=DataValidation(type='list',formula1='"'+','.join(LABELS)+'"',allow_blank=True,showErrorMessage=True,
                      errorTitle='Valor no válido',error='Elija A es mejor, B es mejor o Ambos son malos')
    ws.add_data_validation(dv)
    for i,(p,sh,field,a,b) in enumerate(ROWS):
        ma,mb=MAP[a],MAP[b]; rid=f'{i+1:03d}'
        rec=OUTS[ma][p]; pcap=(rec.get('url') or {}).get('administrativo','')
        vals=[rid,num[p],sh,TITLE[p],'Abrir','Abrir' if pcap else '—',txt(ma,p,field),txt(mb,p,field),None,None]
        for j,v in enumerate(vals,1):
            c=ws.cell(i+2,j,v); c.font=Font(name=F); c.border=B
            c.alignment=Alignment(wrap_text=j in (4,7,8,10),vertical='top')
        ws.cell(i+2,3).fill=PatternFill('solid',fgColor=CATFILL[sh])
        ws.cell(i+2,5).hyperlink=LINK[p]; ws.cell(i+2,5).font=Font(name=F,color='0563C1',underline='single')
        if pcap: ws.cell(i+2,6).hyperlink=pcap; ws.cell(i+2,6).font=Font(name=F,color='0563C1',underline='single')
        ws.cell(i+2,9).fill=inp; dv.add(ws.cell(i+2,9))
        if annot=='A1': key.append(dict(id=rid,licitacion=num[p],categoria=sh,place_id=p,model_a=ma,model_b=mb,seed=42))
    ws.freeze_panes='G2'; ws.auto_filter.ref=f'A1:J{len(ROWS)+1}'
    wb.active=0
    return wb
for a in ['A1','A2']:
    build(a).save(OUT+f'blank_{a}.xlsx')
pd.DataFrame(key).to_csv(OUT+'pairs_key.csv',index=False)
print('ok')
