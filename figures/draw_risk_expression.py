# Genes and Reactome pathways that differ between patients with a high and a low risk score
# top: pathways (left, higher in the low-risk group; right, higher in the high-risk group); bottom: volcano plot with gene labels beside the points
import os, sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_style import *
from matplotlib.lines import Line2D
C = 'work/.cache/'
res = pd.read_pickle(C + 'risk_de.pkl'); res['y'] = -np.log10(res.padj.clip(lower=1e-300)); ENR = pickle.load(open(C + 'risk_reactome_tested_bg.pkl', 'rb')); FC, Q = 0.5, 0.05
up = (res.padj < Q) & (res.log2FoldChange >= FC); dn = (res.padj < Q) & (res.log2FoldChange <= -FC); rest = ~(up | dn)
LOW, HIGH, PALE, LINE = RISK['low'], RISK['high'], '#EADFC9', '#B39B7A'
def distinct(T, k=5, jac=0.5):   # most significant pathways, leaving out one that shares more than half of its genes with a pathway already chosen
    out = []
    for _, r in T.iterrows():
        g = set(r.genes.split(','))
        if all(len(g & set(o.genes.split(','))) / len(g | set(o.genes.split(','))) <= jac for o in out): out.append(r)
        if len(out) == k: break
    return out
fig = plt.figure(figsize=(4.8, 5.6))
for j, (key, col, ttl) in enumerate((('low', LOW, 'Higher in low-risk group'), ('high', HIGH, 'Higher in high-risk group'))):
    ax = fig.add_axes([0.085 + j * 0.47, 0.655, 0.415, 0.275]); rows = distinct(ENR[key]); xmax = max(-np.log10(r.padj) for r in rows) * 1.02
    for i, r in enumerate(rows):
        v = -np.log10(r.padj); dark = i < 3; ax.barh(i, v, height=0.46, color=tint(col, 0.50) if dark else tint(col, 0.22), lw=0)
        nm = r.pathway if len(r.pathway) <= 44 else r.pathway[:42].rsplit(' ', 1)[0] + ' …'
        ax.text(xmax * 0.015, i, nm, va='center', ha='left', fontsize=5.6, color=INK)
        ax.text(xmax * 0.015, i + 0.47, ', '.join(r.genes.split(',')[:4]), va='center', ha='left', fontsize=5.4, style='italic', color=col)
    ax.set_ylim(len(rows) - 0.25, -0.5); ax.set_yticks([]); ax.set_xlim(0, xmax); ax.set_xlabel('−log10 adjusted P'); open_axes(ax); ax.spines['left'].set_visible(False)
    ax.set_title(ttl, fontsize=7, loc='left', pad=4, color=col, fontweight='bold')
    if j == 0: ax.set_ylabel('Reactome pathway')
    letter(fig, ax, 'ab'[j], 0.06 if j == 0 else 0.025, 0.035)
a = fig.add_axes([0.125, 0.135, 0.845, 0.415])
a.scatter(res.log2FoldChange[rest], res.y[rest], s=2.2, color=PALE, lw=0, rasterized=True); a.scatter(res.log2FoldChange[dn], res.y[dn], s=4, color=LOW, lw=0, alpha=0.7, rasterized=True); a.scatter(res.log2FoldChange[up], res.y[up], s=4, color=HIGH, lw=0, alpha=0.7, rasterized=True)
for x in (-FC, FC): a.axvline(x, ls=(0, (3, 2)), lw=0.6, color=LINE)
a.axhline(-np.log10(Q), ls=(0, (3, 2)), lw=0.6, color=LINE)
a.set_xlim(-2.6, 2.6); a.set_ylim(-0.4, 25.5); a.set_xlabel('log2 fold change, high-risk versus low-risk group'); a.set_ylabel('−log10 adjusted P'); open_axes(a)
# labels beside the points: genes on the outer edge of each side and at the top
def pick(side, named):
    S = res[side]; edge = S.reindex(S.log2FoldChange.abs().sort_values(ascending=False).index).index[:5]; top = S.sort_values('pvalue').index[:5]
    return list(dict.fromkeys(list(named) + list(top) + list(edge)))
labs = [(g, +1) for g in pick(up, ['MKI67', 'TOP2A', 'MYBL2', 'FOXM1', 'CDK1'])] + [(g, -1) for g in pick(dn, [])]
fig.canvas.draw(); rend = fig.canvas.get_renderer(); placed = []
for g, sgn in sorted(labs, key=lambda t: -res.y[t[0]]):
    x, yv = res.log2FoldChange[g], res.y[g]
    for dx, dy, ha, va in ((4 * sgn, 0, 'left' if sgn > 0 else 'right', 'center'), (0, 4, 'center', 'bottom'), (4 * sgn, 5, 'left' if sgn > 0 else 'right', 'bottom'), (4 * sgn, -5, 'left' if sgn > 0 else 'right', 'top'), (-4 * sgn, 4, 'right' if sgn > 0 else 'left', 'bottom'), (0, -4, 'center', 'top')):
        t = a.annotate(g, (x, yv), xytext=(dx, dy), textcoords='offset points', fontsize=5.8, style='italic', ha=ha, va=va, color=INK); bb = t.get_window_extent(rend).expanded(1.05, 1.15)
        inside = a.get_window_extent(rend).contains(bb.x0, bb.y0) and a.get_window_extent(rend).contains(bb.x1, bb.y1)
        if inside and not any(bb.overlaps(p) for p in placed): placed.append(bb); break
        t.remove()
fig.legend([Line2D([], [], marker='o', ls='', ms=3.5, color=LOW), Line2D([], [], marker='o', ls='', ms=3.5, color=HIGH), Line2D([], [], marker='o', ls='', ms=3.5, color=PALE), Line2D([], [], ls=(0, (3, 2)), lw=0.6, color=LINE)],
           [f'Higher in low-risk group ({int(dn.sum())} genes)', f'Higher in high-risk group ({int(up.sum())} genes)', 'Other genes', 'Adjusted P = 0.05; fold change of 1.41'], loc='lower left', bbox_to_anchor=(0.10, 0.0), ncol=2, **KW)
letter(fig, a, 'c', 0.105, 0.02)
# Methods:
# 1. TCGA patients with IDH-mutant glioma of grade 2 or 3 and expression data (358 patients), split at the median risk score of GlioScope-O within each cohort (179 high, 179 low).
# 2. Protein-coding genes with log2 expression above 1 in at least 20% of patients (14,446 genes); Welch t-test on log2 expression; Benjamini-Hochberg adjustment. Coloured genes, adjusted P below 0.05 and absolute log2 fold change of at least 0.5.
# 3. Reactome release 98 gene sets with 10 to 500 tested genes (1,616 pathways); one-sided hypergeometric test of the coloured genes of each side against the 8,847 tested genes that Reactome holds; Benjamini-Hochberg adjustment over the pathways.
# 4. Bars, the five most significant pathways of each side, leaving out a pathway that shares more than half of its genes with one already shown; darker bars, the three most significant; below each bar, its four genes with the largest fold change.
out = os.environ.get('RISK_OUT', 'work/results/new_figs/Panel_risk_pathways_volcano.png'); fig.savefig(out, dpi=400); fig.savefig(out[:-4] + '.pdf'); plt.close(fig)
print(FONT, len(placed), 'labels placed of', len(labs))
for key in ('low', 'high'):
    print(key, [(r.pathway, f'{r.padj:.1e}') for r in distinct(ENR[key])]); T = ENR[key].reset_index(drop=True); cc = T[T.pathway.str.contains('Cell Cycle|Mitotic|Checkpoint')].head(3); print('   cell cycle terms:', [(i + 1, r.pathway, f'{r.padj:.1e}') for i, r in cc.iterrows()])
