# Fig. 6 (prognosis: survival, hazard ratios, MKI67) and Fig. 7 (expression programmes of the two risk groups: Hallmark score heat map, volcano plot, Reactome pathways)
import os, sys, runpy, inspect, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
G = runpy.run_path(HERE + '/draw_main_figures.py')          # data and helpers of the main figures
globals().update({k: v for k, v in G.items() if not k.startswith('__')})
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OUTDIR = os.environ.get('SPLIT_OUT', '.')
# ---------------- Fig. 6 : the six prognosis panels
src = inspect.getsource(G['draw_fig5']); a_ = "fig.savefig(out,dpi=400); plt.close(fig)"; assert src.count(a_) == 1
exec(src.replace('def draw_fig5(', 'def draw_six(').replace(a_, "fig.savefig(out,dpi=400); fig.savefig(out[:-4]+'.pdf'); plt.close(fig)"))
draw_six(OUTDIR + '/Fig6_prognosis.png')

# ---------------- Fig. 7
C = 'work/.cache/'
res = pd.read_pickle(C + 'risk_de.pkl'); res['y'] = -np.log10(res.padj.clip(lower=1e-300)); ENR = pickle.load(open(C + 'risk_reactome_tested_bg.pkl', 'rb')); FC, Q = 0.5, 0.05
up = (res.padj < Q) & (res.log2FoldChange >= FC); dn = (res.padj < Q) & (res.log2FoldChange <= -FC); rest = ~(up | dn)
LOW, HIGH, PALE, LINE = RISK['low'], RISK['high'], '#EADFC9', '#B39B7A'
# Hallmark scores: mean z-score of the tested genes of each gene set, per patient
RG = pd.read_pickle(C + 'risk_groups.pkl'); EX = pd.read_pickle(C + 'glioma_expr.pkl'); RG = RG[RG.index.isin(EX.index)]
ann = pd.read_csv('data/TCGA_multiomics/01_projects/LUAD/RNA/TCGA-LUAD_gene_annotation_source.tsv', sep='\t', skiprows=1); ann = ann[ann.gene_name.isin(res.index)].drop_duplicates('gene_name')
X = EX.loc[RG.index, ann.gene_id]; X.columns = ann.gene_name.values; Z = (X - X.mean()) / X.std(ddof=0)
LIB = pd.read_pickle(C + 'risk_enrichment_libs.pkl'); Hs = LIB[(LIB.library == 'MSigDB_Hallmark_2020') & (LIB.padj < 0.05)]
gmt = {l.split('\t')[0]: [g for g in l.rstrip('\n').split('\t')[2:] if g] for l in open(C + 'MSigDB_Hallmark_2020.gmt')}
SC = pd.DataFrame({t: Z[[g for g in gmt[t] if g in Z.columns]].mean(1) for t in Hs.term})
RG['z'] = RG.groupby('coh').risk.transform(lambda v: (v - v.mean()) / v.std()); order = RG.sort_values(['hi', 'z']).index
diff = SC[RG.hi == 1].mean() - SC[RG.hi == 0].mean(); rows = diff.sort_values(ascending=False).index; M = SC.loc[order, rows].T.values
print('patients', len(order), 'high', int(RG.hi.sum()), 'low', int((RG.hi == 0).sum()), '| gene sets', len(rows), '| genes scored', X.shape[1])
print('mean score difference, high minus low:', {k: round(float(v), 2) for k, v in diff[rows].items()})
FW, FH = 7.2, 6.75; fig = plt.figure(figsize=(FW, FH)); XX = lambda v: v / FW; YY = lambda v: v / FH
def LET(s, x, y): fig.text(XX(x), YY(y), s, fontsize=9, fontweight='bold', ha='left', va='bottom')
# ---------------- A  heat map with annotation tracks
HM = LinearSegmentedColormap.from_list('hm', ['#3F6F8E', '#A9C3D1', '#F6EFE3', '#E3A58C', '#A63D33']); n = len(order); x0, wA = 1.95, 4.05
axh = fig.add_axes([XX(x0), YY(3.95), XX(wA), YY(0.125 * len(rows))]); im = axh.imshow(M, aspect='auto', cmap=HM, vmin=-1, vmax=1, interpolation='nearest', rasterized=True)
axh.set_yticks(range(len(rows))); axh.set_yticklabels(rows, fontsize=6.0); axh.set_xticks([]); axh.tick_params(axis='y', length=0, pad=2); axh.set_xlabel('IDH-mutant gliomas of grade 2 or 3, ordered by risk score (n = %d)' % n, labelpad=3)
for s in axh.spines.values(): s.set_linewidth(0.4); s.set_edgecolor(tint(INK, 0.5))
nlo = int((RG.hi == 0).sum()); axh.axvline(nlo - 0.5, color='white', lw=1.0)
R = RG.loc[order]; cls = np.where(R.oligo == 1, np.where(R.g3 == 1, 5, 4), np.where(R.g3 == 1, 1, 0)); TR = [('Risk group', [RISK['high'] if h else RISK['low'] for h in R.hi]), ('WHO 2021 class', [CLS[c] for c in cls]), ('Cohort', [COHORT['dev'] if c == 'dev' else COHORT['hold'] for c in R.coh])]
ytop = 3.95 + 0.125 * len(rows) + 0.05
for k, (nm, cols) in enumerate(TR[::-1]):
    at = fig.add_axes([XX(x0), YY(ytop + k * 0.115), XX(wA), YY(0.09)]); at.imshow(np.array([to_rgb(c) for c in cols])[None], aspect='auto', interpolation='nearest'); at.axvline(nlo - 0.5, color='white', lw=1.0); at.set_xticks([]); at.set_yticks([0]); at.set_yticklabels([nm], fontsize=6.0); at.tick_params(axis='y', length=0, pad=2); [s.set_visible(False) for s in at.spines.values()]
lx = XX(x0 + wA + 0.14)
fig.legend([Patch(fc=RISK['low'], lw=0), Patch(fc=RISK['high'], lw=0)], ['Low', 'High'], title='Risk group', loc='upper left', bbox_to_anchor=(lx, YY(6.50)), title_fontsize=6.5, alignment='left', borderpad=0, labelspacing=0.3, **KW)
fig.legend([Patch(fc=CLS[c], lw=0) for c in (0, 1, 4, 5)], [SHORT[c] for c in (0, 1, 4, 5)], title='WHO 2021 class', loc='upper left', bbox_to_anchor=(lx, YY(6.02)), title_fontsize=6.5, alignment='left', borderpad=0, labelspacing=0.3, **KW)
fig.legend([Patch(fc=COHORT['dev'], lw=0), Patch(fc=COHORT['hold'], lw=0)], ['Development', 'Hold-out'], title='Cohort', loc='upper left', bbox_to_anchor=(lx, YY(5.26)), title_fontsize=6.5, alignment='left', borderpad=0, labelspacing=0.3, **KW)
cax = fig.add_axes([lx, YY(4.36), XX(0.75), YY(0.07)]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, 0, 1]); cb.ax.tick_params(labelsize=6, length=1.5, width=0.5); cb.outline.set_linewidth(0.4); cax.set_title('Hallmark score\n(mean z-score)', fontsize=6.5, pad=3, loc='left')
fig.text(XX(0.08), YY(3.95 + 0.0625 * len(rows)), 'MSigDB Hallmark gene set', rotation=90, fontsize=6.5, ha='left', va='center'); LET('A', 0.06, 6.48)
# ---------------- B  volcano
a = fig.add_axes([XX(0.54), YY(0.74), XX(2.92), YY(2.48)])
a.scatter(res.log2FoldChange[rest], res.y[rest], s=1.8, color=PALE, lw=0, rasterized=True); a.scatter(res.log2FoldChange[dn], res.y[dn], s=3.2, color=LOW, lw=0, alpha=0.7, rasterized=True); a.scatter(res.log2FoldChange[up], res.y[up], s=3.2, color=HIGH, lw=0, alpha=0.7, rasterized=True)
for x in (-FC, FC): a.axvline(x, ls=(0, (3, 2)), lw=0.6, color=LINE)
a.axhline(-np.log10(Q), ls=(0, (3, 2)), lw=0.6, color=LINE)
a.set_xlim(-2.7, 2.7); a.set_ylim(-0.4, 25.5); a.set_xlabel('log2 fold change, high-risk versus low-risk group'); a.set_ylabel('−log10 adjusted P'); open_axes(a)
def pick(side, named):
    S = res[side]; edge = S.reindex(S.log2FoldChange.abs().sort_values(ascending=False).index).index[:5]; top = S.sort_values('pvalue').index[:5]
    return list(dict.fromkeys(list(named) + list(top) + list(edge)))
labs = [(g_, +1) for g_ in pick(up, ['MKI67', 'TOP2A', 'MYBL2', 'FOXM1', 'CDK1'])] + [(g_, -1) for g_ in pick(dn, [])]
fig.canvas.draw(); rend = fig.canvas.get_renderer(); placed = []; box = a.get_window_extent(rend)
for g_, sgn in sorted(labs, key=lambda t: -res.y[t[0]]):
    x, yv = res.log2FoldChange[g_], res.y[g_]; side = 'left' if sgn > 0 else 'right'; opp = 'right' if sgn > 0 else 'left'
    for dx, dy, ha, va in ((4 * sgn, 0, side, 'center'), (0, 4, 'center', 'bottom'), (4 * sgn, 5, side, 'bottom'), (4 * sgn, -5, side, 'top'), (-4 * sgn, 4, opp, 'bottom'), (0, -4, 'center', 'top')):
        t = a.annotate(g_, (x, yv), xytext=(dx, dy), textcoords='offset points', fontsize=5.6, style='italic', ha=ha, va=va, color=INK); bb = t.get_window_extent(rend).expanded(1.05, 1.15)
        if box.contains(bb.x0, bb.y0) and box.contains(bb.x1, bb.y1) and not any(bb.overlaps(p) for p in placed): placed.append(bb); break
        t.remove()
a.legend([Line2D([], [], marker='o', ls='', ms=3.5, color=LOW), Line2D([], [], marker='o', ls='', ms=3.5, color=HIGH), Line2D([], [], marker='o', ls='', ms=3.5, color=PALE), Line2D([], [], ls=(0, (3, 2)), lw=0.6, color=LINE)],
         [f'Higher in low-risk group ({int(dn.sum())})', f'Higher in high-risk group ({int(up.sum())})', 'Other genes', 'Adjusted P = 0.05; fold change 1.41'], loc='upper left', bbox_to_anchor=(-0.06, -0.17), ncol=2, borderpad=0, **KW)
LET('B', 0.06, 3.27)
# ---------------- C, D  Reactome pathways
def distinct(T, k=5, jac=0.5):
    out = []
    for _, r in T.iterrows():
        gset = set(r.genes.split(','))
        if all(len(gset & set(o.genes.split(','))) / len(gset | set(o.genes.split(','))) <= jac for o in out): out.append(r)
        if len(out) == k: break
    return out
for j, (key, col, ttl) in enumerate((('low', LOW, 'Reactome pathways, higher in low-risk group'), ('high', HIGH, 'Reactome pathways, higher in high-risk group'))):
    axb = fig.add_axes([XX(4.07), YY(2.14 - j * 1.74), XX(3.02), YY(1.08)]); rws = distinct(ENR[key]); xmax = max(-np.log10(r.padj) for r in rws) * 1.02
    for i, r in enumerate(rws):
        v = -np.log10(r.padj); axb.barh(i, v, height=0.46, color=tint(col, 0.50) if i < 3 else tint(col, 0.22), lw=0)
        axb.text(xmax * 0.015, i, r.pathway, va='center', ha='left', fontsize=5.5, color=INK); axb.text(xmax * 0.015, i + 0.47, ', '.join(r.genes.split(',')[:4]), va='center', ha='left', fontsize=5.3, style='italic', color=col)
    axb.set_ylim(len(rws) - 0.25, -0.5); axb.set_yticks([]); axb.set_xlim(0, xmax); axb.set_xlabel('−log10 adjusted P', labelpad=2); open_axes(axb); axb.spines['left'].set_visible(False)
    axb.set_title(ttl, fontsize=7, loc='left', pad=3, color=col); LET('CD'[j], 3.82, 3.27 - j * 1.74)
out = OUTDIR + '/Fig7_risk_group_biology.png'; fig.savefig(out, dpi=400); fig.savefig(out[:-4] + '.pdf', dpi=400); plt.close(fig); print('font', FONT, '| labels', len(placed), 'of', len(labs))
# Methods: Fig7_risk_group_biology.png, Fig7_risk_group_biology.pdf
# 1. Patients: IDH-mutant gliomas of grade 2 or 3 of the TCGA development and hold-out cohorts with expression data, split at the median GlioScope-O risk score within each cohort.
# 2. Panel A: log2 expression of the tested protein-coding genes standardized across these patients; for each MSigDB Hallmark gene set that was over-represented among the differential genes (adjusted P below 0.05), the score of a patient is the mean z-score of the genes of the set; patients ordered by risk group and by the risk score standardized within cohort; colour range limited to -1 to 1.
# 3. Panel B: Welch t-test on log2 expression of 14,446 protein-coding genes between the two groups, Benjamini-Hochberg adjustment; coloured genes, adjusted P below 0.05 and absolute log2 fold change of at least 0.5.
# 4. Panels C and D: Reactome gene sets with 10 to 500 tested genes; one-sided hypergeometric test against the tested genes; the five most significant pathways, leaving out a pathway that shares more than half of its genes with one already shown.
