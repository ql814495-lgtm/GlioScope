# Supplementary Fig. 2 | Gene sets of three further libraries over-represented among the genes of each risk group
import os, sys, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_style import *
A = pd.read_pickle('work/.cache/risk_enrichment_libs.pkl')
LOW, HIGH = RISK['low'], RISK['high']
LIBS = [('GO_Biological_Process_2023', 'Gene Ontology, biological process'), ('KEGG_2021_Human', 'KEGG'), ('MSigDB_Hallmark_2020', 'MSigDB Hallmark')]
def distinct(T, k=5, jac=0.5):
    out = []
    for _, r in T[T.padj < 0.05].iterrows():
        g = set(r.genes.split(','))
        if all(len(g & set(o.genes.split(','))) / len(g | set(o.genes.split(','))) <= jac for o in out): out.append(r)
        if len(out) == k: break
    return out
fig = plt.figure(figsize=(7.2, 6.6)); H, Y = 0.205, [0.725, 0.405, 0.085]
for i, (lib, ttl) in enumerate(LIBS):
    for j, (grp, col, side) in enumerate((('Low risk score', LOW, 'higher in low-risk group'), ('High risk score', HIGH, 'higher in high-risk group'))):
        ax = fig.add_axes([0.035 + j * 0.495, Y[i], 0.455, H]); rows = distinct(A[(A.library == lib) & (A.group == grp)]); xmax = max(-np.log10(r.padj) for r in rows) * 1.02
        for q, r in enumerate(rows):
            v = -np.log10(r.padj); ax.barh(q, v, height=0.46, color=tint(col, 0.50) if q < 3 else tint(col, 0.22), lw=0)
            ax.text(xmax * 0.012, q, re.sub(r'\s*\(GO:\d+\)$', '', r.term), va='center', ha='left', fontsize=5.6, color=INK); ax.text(xmax * 0.012, q + 0.47, ', '.join(r.genes.split(',')[:4]), va='center', ha='left', fontsize=5.3, style='italic', color=col)
        ax.set_ylim(5 - 0.25, -0.5); ax.set_yticks([]); ax.set_xlim(0, xmax); ax.set_xlabel('−log10 adjusted P', labelpad=2); open_axes(ax); ax.spines['left'].set_visible(False)
        ax.set_title(f'{ttl}, {side}', fontsize=7, loc='left', pad=3, color=col); letter(fig, ax, 'abcdef'[i * 2 + j], 0.022, 0.022)
# Methods:
# 1. Genes of Supplementary Table 16 (adjusted P below 0.05, absolute log2 fold change of at least 0.5), tested separately for each direction.
# 2. Gene-set libraries GO Biological Process 2023, KEGG 2021 Human and MSigDB Hallmark 2020 from Enrichr; sets with 10 to 500 tested genes; one-sided hypergeometric test against the tested genes that the library holds; Benjamini-Hochberg adjustment within each library and direction.
# 3. Bars, up to five sets with adjusted P below 0.05, most significant first, leaving out a set that shares more than half of its genes with one already shown; below each bar, its four genes with the largest fold change.
out = os.environ.get('FIGS2_OUT', 'work/results/new_figs/FigS2_risk_group_enrichment.png'); fig.savefig(out, dpi=400); fig.savefig(out[:-4] + '.pdf'); plt.close(fig); print(FONT)
