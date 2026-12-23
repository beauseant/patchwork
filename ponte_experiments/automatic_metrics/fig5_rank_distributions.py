"""
Fig. 5 of the paper: per-model ranking distributions on the tenders with human judgments (19 in the
extractive task, 30 in the generative task).
  Human: per-tender ranks from the points per comparison of each annotator (ties -> average rank).
  Metrics: per-tender ranks of ROUGE-L, BERTScore and Token F1 with the title (plain boxes; all tenders
  with human judgments) and the reference objective (hatched boxes; the tenders with a reference
  objective, 29 of the 30 in the generative task), and of output length.
Models are ordered by pooled human points per comparison.

Inputs: annotations/objective_extraction/ (via human_evaluation/objective/pairs.py),
        automatic_metrics/results/title_metrics_1000.csv, metrics_title_gold_49docs.csv
Outputs: automatic_metrics/results/fig5_boxes_{extractive,generative}.{pdf,png}, fig5_medians.csv
"""
import sys
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd, numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parent / "human_evaluation" / "objective"))
from pairs import SHORT, load_comparisons  # noqa: E402

d = load_comparisons()
M = sorted(set(d.a) | set(d.b)); TK = ['extractive', 'generative']
G = pd.read_csv(RES / 'metrics_title_gold_49docs.csv')
T = pd.read_csv(RES / 'title_metrics_1000.csv').set_index('place_id')


def pts_n(sub,labs):
    p=pd.Series(0.,index=M); n=pd.Series(0.,index=M)
    for _,r in sub.iterrows():
        for lab in labs:
            l=r[lab]; n[r.a]+=1; n[r.b]+=1
            if l=='A es mejor': p[r.a]+=3
            elif l=='B es mejor': p[r.b]+=3
            else: p[r.a]+=1; p[r.b]+=1
    return p,n
def human_dist(t,lab):
    dist={m:[] for m in M}
    for pid,g in d[d.task_type==t].groupby('place_id'):
        p,n=pts_n(g,[lab]); s=(p/n)[n>0]
        for m,r in s.rank(ascending=False,method='average').items(): dist[m].append(r)
    return dist
def metric_dist(t,col):
    docs=list(d[d.task_type==t].place_id.unique())
    if col.endswith('|gold'):   # reference objective: tenders with a reference
        W=G[G.task==t].pivot(index='place_id',columns='model',values=col)
        W=W[W.index.isin(docs)][M]
    else:                       # title and length: all tenders with human judgments
        met=col.split('|')[0]
        W=T.loc[docs,[f'{m}_{t}_{met}' for m in M]]; W.columns=M
    assert W.notna().all().all()
    R=W.rank(axis=1,ascending=False,method='average'); return {m:R[m].tolist() for m in M}
METRICS=[('ROUGE-L F1','rougeL_f1'),('BERTScore F1','bert_f1'),('Token F1','token_f1')]
COL={'ROUGE-L F1':'#d39f9c','BERTScore F1':'#b5d39c','Token F1':'#d3ba9c','Length (words)':'#d39cb5','Human':'#9cd1d3'}
lw=2.2; fs=14
mpl.rcParams.update({"font.size":fs,"axes.titlesize":fs+2,"xtick.labelsize":fs-1,"ytick.labelsize":fs-1,
    "axes.linewidth":lw,"legend.fontsize":fs-1,"pdf.fonttype":42,"ps.fonttype":42,"hatch.linewidth":1.2})
summary=[]
for t in TK:
    p,n=pts_n(d[d.task_type==t],['l1','l2']); ppc=p/n
    order=sorted(M,key=lambda m:(-ppc[m],m))
    panels=[('Human',[human_dist(t,'l1'),human_dist(t,'l2')])]
    panels+=[(name,[metric_dist(t,f'{c}|title'),metric_dist(t,f'{c}|gold')]) for name,c in METRICS]
    panels+=[('Length (words)',[metric_dist(t,'len_words')])]
    fig,axes=plt.subplots(1,len(panels),figsize=(4.9*len(panels),7.2),sharey=True,gridspec_kw={"wspace":0.28})
    y=np.arange(1,len(order)+1)
    for ax,(name,dists) in zip(axes,panels):
        offs=[-0.20,0.20] if len(dists)==2 else [0.0]; w=0.30 if len(dists)==2 else 0.55
        for k,(dist,o) in enumerate(zip(dists,offs)):
            bp=ax.boxplot([dist[m] for m in order],vert=False,positions=y+o,widths=w,patch_artist=True,showfliers=False,manage_ticks=False)
            for b in bp['boxes']: b.set(facecolor=COL[name],edgecolor='black',linewidth=lw,hatch='//' if k==1 else None)
            for key in ['medians','whiskers','caps']:
                for ln in bp[key]: ln.set(color='black',linewidth=lw)
        ax.set_title(name); ax.set_xlim(10.6,0.4); ax.set_xticks([10,8,6,4,2])
        for s in ax.spines.values(): s.set_linewidth(lw)
        ax.tick_params(width=lw,length=6)
    axes[0].set_yticks(y); axes[0].set_yticklabels([SHORT.get(m,m) for m in order]); axes[0].invert_yaxis()
    fig.supxlabel("Rank (1=best)",y=0.02)
    h1=[Patch(facecolor=COL['Human'],edgecolor='black',linewidth=lw,label='Annotator 1'),
        Patch(facecolor=COL['Human'],edgecolor='black',linewidth=lw,hatch='//',label='Annotator 2')]
    h2=[Patch(facecolor='white',edgecolor='black',linewidth=lw,label='Title as reference'),
        Patch(facecolor='white',edgecolor='black',linewidth=lw,hatch='//',label='Reference objective')]
    fig.legend(handles=h1,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(0.12,-0.03))
    fig.legend(handles=h2,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(0.50,-0.03))
    fig.tight_layout(rect=[0.0,0.06,1,1])
    for ext in ['pdf','png']:
        fig.savefig(RES/f'fig5_boxes_{t}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    for name,dists in panels:
        for k,dist in enumerate(dists):
            for m in order: summary.append(dict(task=t,panel=name,series=k,model=SHORT.get(m,m),median_rank=np.median(dist[m]),n=len(dist[m])))
pd.DataFrame(summary).to_csv(RES/'fig5_medians.csv',index=False)
print('written to', RES)
