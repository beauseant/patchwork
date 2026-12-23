# Human evaluation of Requirements Extraction and alignment with automatic metrics (Section 5.1.2 of the paper:
# Table 6, Table 7, Fig. 6; Supplementary Material B, Section B7).
# Usage (from ponte_experiments/):
#   python human_evaluation/requirements/analyze_requirements.py \
#          annotations/requirements_extraction/A1.xlsx annotations/requirements_extraction/A2.xlsx
# Inputs: the two returned annotation workbooks, the key (pairs_key.csv), the blank workbook (to check that rows
#         were not reordered or edited), and the per-record automatic metrics on the 1,000-tender requirements set
#         (automatic_metrics/requirements/req_metrics_per_record.csv, written by req_metrics.py).
# Same conventions as Objective Extraction (human_evaluation/objective/objective_human_eval.py):
#   scoring 3/0 and 1+1, points per comparison (ppc); annotator rankings by position (ties broken by name)
#   for Kendall tau; pooled ppc for model selection; bootstrap over tenders (10,000, seed 42);
#   model-level alignment = Kendall tau_b between pooled ppc and per-model median metric over the records
#   in which all ten models return a non-empty output; 95% interval from two independent bootstraps over
#   tenders (2,000 resamples, seed 42 for each cell): one over the records of the reference sample in which
#   all ten models return an output, one over the 19 tenders of the human evaluation.
import sys, os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score
from scipy.stats import kendalltau, spearmanr
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ANN = str(ROOT / 'annotations' / 'requirements_extraction') + '/'
KEY = ANN + 'pairs_key.csv'
MASTER = ANN + 'blank_A1.xlsx'
METRICS = os.environ.get('REQ_METRICS') or str(ROOT / 'automatic_metrics' / 'requirements' / 'req_metrics_per_record.csv')
print('metrics file:', METRICS)
OUT = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).resolve().parent / 'results') + '/'
os.makedirs(OUT, exist_ok=True)
CATS = [('Adjudicación', 'Award criteria', 'adjudicacion', 'award'),
        ('Solvencia', 'Solvency criteria', 'solvencia', 'solvency'),
        ('Condiciones especiales', 'Special conditions', 'especiales', 'special')]
LAB = {'A es mejor': 'A', 'B es mejor': 'B', 'Ambos son malos': 'N'}
SHORT = {'falcon3_10b': 'falcon-10b', 'gemma2_9b': 'gemma-2-9b', 'gemma3_4b': 'gemma-3-4b', 'gpt-4o-mini': 'gpt-4o-mini',
         'llama_3_1_8b': 'llama-3.1-8b', 'llama4_16x17b': 'llama-4-16x17b', 'mistral_7b': 'mistral-7b',
         'mixtral_8x22b': 'mixtral-8x22b', 'qwen3_8b': 'qwen-3-8b', 'qwen3_32b': 'qwen-3-32b'}
M = sorted(SHORT)

# ---------------------------------------------------------------- read and validate
def read_sheet(path):
    ws = load_workbook(path, data_only=True)['Anotación']
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    return pd.DataFrame(rows, columns=['id', 'licitacion', 'categoria', 'titulo', 'place', 'pcap', 'A', 'B', 'juicio', 'comentario'])

master = read_sheet(MASTER); master['id'] = master.id.astype(int)
K = pd.read_csv(KEY); K['id'] = K.id.astype(int)
D = K.copy()
for tag, path in [('l1', sys.argv[1]), ('l2', sys.argv[2])]:
    x = read_sheet(path)
    assert len(x) == 855, f'{path}: {len(x)} rows'
    x['id'] = x.id.astype(int)
    same = (x[['id', 'licitacion', 'categoria', 'A', 'B']].values == master[['id', 'licitacion', 'categoria', 'A', 'B']].values).all()
    assert same, f'{path}: rows reordered or edited'
    bad = x[~x.juicio.isin(LAB)]
    assert bad.empty, f'{path}: {len(bad)} rows empty or invalid, e.g. ids {bad.id.head().tolist()}'
    D[tag] = x.juicio.map(LAB).values
    D['com_' + tag] = x.comentario.values
D['tender'] = D.licitacion
print('validated: 855 rows per annotator, order and texts unchanged, all labels valid')

# ---------------------------------------------------------------- helpers
def pts_n(sub, labs):
    p = pd.Series(0., index=M); n = pd.Series(0., index=M)
    for _, r in sub.iterrows():
        for l in labs:
            x = r[l]; n[r.model_a] += 1; n[r.model_b] += 1
            if x == 'A': p[r.model_a] += 3
            elif x == 'B': p[r.model_b] += 3
            else: p[r.model_a] += 1; p[r.model_b] += 1
    return p, n
ppc = lambda sub, labs: (lambda p, n: p / n)(*pts_n(sub, labs))
pos = lambda s: {m: i for i, m in enumerate(sorted(M, key=lambda m: (-s[m], m)))}
star = lambda p: '^{***}' if p < .001 else '^{**}' if p < .01 else '^{*}' if p < .05 else ''

# ---------------------------------------------------------------- Table 6 (reliability)
T6 = {}
T6['overall'] = (len(D), 100 * (D.l1 == D.l2).mean(), cohen_kappa_score(D.l1, D.l2))
rank_rows, tops = [], []
for es, en, _, _ in CATS:
    g = D[D.categoria == es]
    T6[en] = (len(g), 100 * (g.l1 == g.l2).mean(), cohen_kappa_score(g.l1, g.l2))
    a, b = ppc(g, ['l1']), ppc(g, ['l2']); pa, pb = pos(a), pos(b)
    k = kendalltau([pa[m] for m in M], [pb[m] for m in M]); s = spearmanr([pa[m] for m in M], [pb[m] for m in M])
    tops.append(a.idxmax() == b.idxmax())
    rank_rows.append(dict(category=en, tau=k.statistic, p_tau=k.pvalue, rho=s.statistic, p_rho=s.pvalue,
                          top_a1=SHORT[a.idxmax()], top_a2=SHORT[b.idxmax()]))
dec = D[(D.l1 != 'N') & (D.l2 != 'N')]
T6['pairwise'] = (len(dec), 100 * (dec.l1 == dec.l2).mean())
T6['top1'] = 100 * np.mean(tops)
R = pd.DataFrame(rank_rows); R.to_csv(OUT + 'table6_ranking_agreement.csv', index=False)
print('\n== Table 6'); [print(k, v) for k, v in T6.items()]; print(R.to_string(index=False))
print('per category labels:', {en: D[D.categoria == es][['l1', 'l2']].stack().value_counts().to_dict() for es, en, _, _ in CATS})

tex6 = r"""\begin{table}[!ht]
\small
\centering
\begin{tabular}{llccc}
\toprule
\textbf{Aspect} & \textbf{Setting} & \textbf{N} & \textbf{Agreement (\%)} & \textbf{Statistic} \\
\midrule
"""
tex6 += r"\multirow{4}{*}{\shortstack[l]{Label\\agreement}} & Overall & %d & %.1f & $\kappa = %.3f$ \\" % T6['overall'] + "\n"
for _, en, _, _ in CATS:
    tex6 += r" & %s & %d & %.1f & $\kappa = %.3f$ \\" % ((en,) + T6[en]) + "\n"
tex6 += "\\midrule\n"
tex6 += r"\multirow{2}{*}{\shortstack[l]{Model\\selection}} & Top-1 winner & -- & %.1f & Exact match \\" % T6['top1'] + "\n"
tex6 += r" & Pairwise winner & %d & %.1f & \%% same winner \\" % T6['pairwise'] + "\n\\midrule\n"
tex6 += r"\multirow{3}{*}{\shortstack[l]{Ranking\\agreement}} "
for i, r in R.iterrows():
    tex6 += (" " if i else "") + r"& %s & -- & -- & $\tau = %.3f%s$ \\" % (r.category, r.tau, star(r.p_tau)) + "\n"
tex6 += r"""\bottomrule
\end{tabular}
\caption{\add{Human evaluation reliability on requirements extraction ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$). Rankings are computed from points per comparison.}}
\label{tab:human_reliability_updated}
\end{table}
"""
open(OUT + 'additional_human_realiability.tex', 'w').write(tex6)

# ---------------------------------------------------------------- pooled ranking and bootstrap over tenders
P = {}; rng = np.random.default_rng(42); B = 10000
boot_rows = []
tenders = sorted(D.tender.unique())
for es, en, _, _ in CATS:
    g = D[D.categoria == es]
    P[en] = ppc(g, ['l1', 'l2'])
    # per-tender points and counts, so resamples are fast
    pt = {t: pts_n(g[g.tender == t], ['l1', 'l2']) for t in tenders}
    Pm = np.array([pt[t][0][M].values for t in tenders]); Nm = np.array([pt[t][1][M].values for t in tenders])
    ranks = np.zeros((B, len(M))); top = np.zeros(len(M))
    for b in range(B):
        idx = rng.integers(0, len(tenders), len(tenders))
        s = Pm[idx].sum(0) / np.maximum(Nm[idx].sum(0), 1e-9)
        s[Nm[idx].sum(0) == 0] = -np.inf
        r = pd.Series(s).rank(ascending=False, method='min').values; ranks[b] = r
        top[np.argmax(s)] += 1
    for j, m in enumerate(M):
        boot_rows.append(dict(category=en, model=SHORT[m], ppc=P[en][m], rank=pos(P[en])[m] + 1,
                              top1=100 * top[j] / B, lo=np.percentile(ranks[:, j], 2.5), hi=np.percentile(ranks[:, j], 97.5)))
BT = pd.DataFrame(boot_rows); BT.to_csv(OUT + 'pooled_ranking_bootstrap.csv', index=False)
print('\n== Pooled ranking (ppc) and bootstrap')
for en, g in BT.groupby('category', sort=False):
    print(en); print(g.sort_values('rank')[['rank', 'model', 'ppc', 'top1', 'lo', 'hi']].round(2).to_string(index=False))

# ---------------------------------------------------------------- Table 7 (alignment with automatic metrics)
A = pd.read_csv(METRICS)
A['model'] = A.model.replace({'llama3_1_8b': 'llama_3_1_8b', 'gpt_4o_mini': 'gpt-4o-mini'})
MET = [('rouge_l_f1', 'ROUGE-L F1'), ('bert_f1', 'BERTScore F1'), ('token_f1', 'Token F1'), ('length_words', 'Length (words)')]
rows7 = []
pt_cat = {}
for es, en, _, _ in CATS:
    g = D[D.categoria == es]
    pt = {t: pts_n(g[g.tender == t], ['l1', 'l2']) for t in tenders}
    pt_cat[en] = (np.array([pt[t][0][M].values for t in tenders]), np.array([pt[t][1][M].values for t in tenders]))
for _, en, task, _ in CATS:
    W = {met: A[A.task == task].pivot_table(index='record_id', columns='model', values=met)[M] for met, _ in MET}
    full = ((W['length_words'] > 0) & (W['bert_f1'] > 0)).all(axis=1)   # non-empty output with at least one token (excludes one control-character output)          # records in which all ten models return an output
    Pm, Nm = pt_cat[en]
    for met, mn in MET:
        for variant, sel in [('all_ten_nonempty', full), ('all_records_empty0', slice(None))]:
            med = W[met][sel].median() if variant == 'all_ten_nonempty' else W[met].median()
            k = kendalltau(P[en][M], med[M])
            row = dict(metric=mn, category=en, variant=variant, n_records=int(full.sum()) if variant == 'all_ten_nonempty' else len(W[met]),
                       tau=k.statistic, p=k.pvalue)
            if variant == 'all_ten_nonempty':
                X = W[met][full].to_numpy(float); rng = np.random.default_rng(42); v = []
                for _ in range(2000):
                    j = rng.integers(0, len(X), len(X)); i = rng.integers(0, len(tenders), len(tenders))
                    v.append(kendalltau(Pm[i].sum(0) / Nm[i].sum(0), np.median(X[j], 0)).statistic)
                row['ci_lo'], row['ci_hi'] = np.nanpercentile(v, [2.5, 97.5])
            rows7.append(row)
T7 = pd.DataFrame(rows7); T7.to_csv(OUT + 'table7_alignment.csv', index=False)
print('\n== Table 7 (pooled ppc vs per-model median)')
print(T7.pivot_table(index=['metric', 'category'], columns='variant', values='tau', sort=False).round(3).to_string())
print(T7.pivot_table(index=['metric', 'category'], columns='variant', values='p', sort=False).round(3).to_string())

main = T7[T7.variant == 'all_ten_nonempty']
tex7 = r"""\begin{table}[!ht]
\small
\centering
\begin{tabular}{llcc}
\toprule
\textbf{Metric} & \textbf{Task} & \textbf{Kendall's $\tau_b$} & \textbf{95\% CI} \\
\midrule
"""
for i, (mn, g) in enumerate(main.groupby('metric', sort=False)):
    if i: tex7 += "\\midrule\n"
    for j, r in enumerate(g.itertuples()):
        sig = '^{*}' if r.p < 0.05 and (r.ci_lo > 0 or r.ci_hi < 0) else ''
        tex7 += r"%s & %s & $%+.3f%s$ & [$%+.2f$, $%+.2f$] \\" % (mn if j == 0 else '', r.category, r.tau, sig, r.ci_lo, r.ci_hi) + "\n"
tex7 += r"""\bottomrule
\end{tabular}
\caption{Alignment between automatic metrics and human rankings on requirements extraction: Kendall's $\tau_b$ between pooled human points per comparison (19 tenders) and the per-model median metric against keyword-based PCAP excerpts (records in which all ten models return a non-empty output; $n=10$ models). 95\% intervals from two independent bootstraps over tenders (2\,000 resamples); $^{*}p<0.05$, two-sided, and interval excluding 0.}
\label{tab:human_vs_automatic_updated}
\end{table}
"""
open(OUT + 'additional_automatic_human.tex', 'w').write(tex7)

# ---------------------------------------------------------------- Figure (per-model rank distributions)
COL = {'ROUGE-L F1': '#d39f9c', 'BERTScore F1': '#b5d39c', 'Token F1': '#d3ba9c', 'Length (words)': '#d39cb5', 'Human': '#9cd1d3'}
lw = 2.2; fs = 14
mpl.rcParams.update({"font.size": fs, "axes.titlesize": fs + 2, "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                     "axes.linewidth": lw, "legend.fontsize": fs - 1, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 1.2})
def human_dist(g, lab):
    dist = {m: [] for m in M}
    for t, gt in g.groupby('tender'):
        p, n = pts_n(gt, [lab]); s = (p / n)[n > 0]
        for m, r in s.rank(ascending=False, method='average').items(): dist[m].append(r)
    return dist
med_rows = []
for es, en, task, short in CATS:
    g = D[D.categoria == es]
    order = sorted(M, key=lambda m: (-P[en][m], m))
    W = {met: A[A.task == task].pivot_table(index='record_id', columns='model', values=met)[M] for met, _ in MET}
    full = ((W['length_words'] > 0) & (W['bert_f1'] > 0)).all(axis=1)   # non-empty output with at least one token (excludes one control-character output)
    panels = [('Human', [human_dist(g, 'l1'), human_dist(g, 'l2')])]
    for met, mn in MET:
        Rk = W[met][full].rank(axis=1, ascending=False, method='average')
        panels.append((mn, [{m: Rk[m].tolist() for m in M}]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 7.2), sharey=True, gridspec_kw={"wspace": 0.28})
    y = np.arange(1, len(order) + 1)
    for ax, (name, dists) in zip(axes, panels):
        offs = [-0.20, 0.20] if len(dists) == 2 else [0.0]; w = 0.30 if len(dists) == 2 else 0.55
        for k, (dist, o) in enumerate(zip(dists, offs)):
            bp = ax.boxplot([dist[m] for m in order], vert=False, positions=y + o, widths=w, patch_artist=True, showfliers=False, manage_ticks=False)
            for b in bp['boxes']: b.set(facecolor=COL[name], edgecolor='black', linewidth=lw, hatch='//' if k == 1 else None)
            for key in ['medians', 'whiskers', 'caps']:
                for ln in bp[key]: ln.set(color='black', linewidth=lw)
            for m in order: med_rows.append(dict(category=en, panel=name, series=k, model=SHORT[m], median_rank=np.median(dist[m]), n=len(dist[m])))
        ax.set_title(name); ax.set_xlim(10.6, 0.4); ax.set_xticks([10, 8, 6, 4, 2])
        for s in ax.spines.values(): s.set_linewidth(lw)
        ax.tick_params(width=lw, length=6)
    axes[0].set_yticks(y); axes[0].set_yticklabels([SHORT[m] for m in order]); axes[0].invert_yaxis()
    fig.supxlabel("Rank (1=best)", y=0.02)
    h1 = [Patch(facecolor=COL['Human'], edgecolor='black', linewidth=lw, label='Annotator 1'),
          Patch(facecolor=COL['Human'], edgecolor='black', linewidth=lw, hatch='//', label='Annotator 2')]
    fig.legend(handles=h1, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.12, -0.03))
    fig.tight_layout(rect=[0.0, 0.06, 1, 1])
    for ext in ['pdf', 'png']:
        fig.savefig(OUT + f'req_boxes_{short}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
pd.DataFrame(med_rows).to_csv(OUT + 'figure_medians.csv', index=False)
print('\nwritten to', OUT)
