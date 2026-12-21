# Fig. 8 | Reliability of GlioScope (hold-out cohort), eight panels
# A Sankey  B Venn  C types of error  D patient-level map  E accuracy against coverage  F confidence histogram  G calibration  H limited molecular data
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_style import *
from matplotlib.patches import Polygon, Circle, Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch

SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]; PC = ['p_' + c for c in SIX]; SUB = np.array([0, 0, 0, 1, 2, 2])
A = pd.read_csv('./external/TCGA_holdout/analysis/holdout_all_models_predictions.csv', index_col=0)
y = A.true_class.map(SIX.index).values; g = lambda m: A[[f'p_{m}_{c}' for c in SIX]].values
P = {'O': g('omics_model'), 'I': g('image_model'), 'F': g('cross_attention_fusion'), 'Fmc': g('fusion_expression_and_methylation_hidden')}
o = pd.read_csv('work/cv/oof_predictions_all_models.csv'); q = o[o.model == 'Cross-attention fusion']; ycv = q.y.values.astype(int); pcv = q[PC].values
abl = pd.read_csv('work/figs2/holdout_data_type_ablation.csv').set_index('data_types')
def resamples(n): r = np.random.default_rng(2026); return [r.integers(0, n, n) for _ in range(2000)]
B = resamples(len(y))
def acc2(yy, p): pr = p.argmax(1); return np.array([(pr == yy).mean(), (SUB[pr] == SUB[yy]).mean()])
def ci2(p): v = acc2(y, p); b = np.array([acc2(y[i], p[i]) for i in B]); return v, np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)
fig = plt.figure(figsize=(7.2, 7.0))
# ---------------- A  Sankey
a = fig.add_axes([0.095, 0.69, 0.30, 0.265]); pred = P['F'].argmax(1); M = np.zeros((6, 6), int)
for i, j in zip(y, pred): M[i, j] += 1
n = len(y); gap = 0.022 * n; W = 0.07
def stack(tot):
    pos = []; c = 0
    for t in tot: pos.append(c); c += t + gap
    return np.array(pos)
L, Rr = stack(M.sum(1)), stack(M.sum(0)); H = M.sum() + 5 * gap; lo_l, lo_r = L.copy(), Rr.copy()
for i in range(6):
    for j in range(6):
        v = M[i, j]
        if v == 0: continue
        y0, y1 = lo_l[i], lo_r[j]; lo_l[i] += v; lo_r[j] += v
        verts = [(W, H - y0), (0.5, H - y0), (0.5, H - y1), (1 - W, H - y1), (1 - W, H - y1 - v), (0.5, H - y1 - v), (0.5, H - y0 - v), (W, H - y0 - v), (W, H - y0)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        a.add_patch(PathPatch(Path(verts, codes), fc=CLS[i], ec='none', alpha=0.62 if i == j else 0.9, lw=0))
for i in range(6):
    a.add_patch(Rectangle((0, H - L[i] - M.sum(1)[i]), W, M.sum(1)[i], fc=CLS[i], ec='none')); a.add_patch(Rectangle((1 - W, H - Rr[i] - M.sum(0)[i]), W, M.sum(0)[i], fc=CLS[i], ec='none'))
    a.text(-0.02, H - L[i] - M.sum(1)[i] / 2, f'{SHORT[i]} ({M.sum(1)[i]})', ha='right', va='center', fontsize=6.0, color=INK)
    a.text(1.02, H - Rr[i] - M.sum(0)[i] / 2, f'{SHORT[i]} ({M.sum(0)[i]})', ha='left', va='center', fontsize=6.0, color=INK)
a.set_xlim(-0.40, 1.40); a.set_ylim(-2, H + 2); a.axis('off')
a.text(W / 2, H + 6, 'Reference class', ha='center', va='bottom', fontsize=6.5, color=INK); a.text(1 - W / 2, H + 6, 'Predicted class', ha='center', va='bottom', fontsize=6.5, color=INK)
letter(fig, a, 'a', 0.085, 0.012)
# ---------------- B  Venn
b = fig.add_axes([0.44, 0.735, 0.215, 0.215]); b.set_aspect('equal'); ok = {k: P[k].argmax(1) == y for k in ('O', 'I', 'F')}
cen = {'O': (-0.5, 0.33), 'I': (0.5, 0.33), 'F': (0, -0.52)}; rad = 0.92
for k in ('O', 'I', 'F'): b.add_patch(Circle(cen[k], rad, fc=MODEL[k], ec=MODEL[k], alpha=0.36, lw=0.8))
cnt = lambda O_, I_, F_: int(((ok['O'] == O_) & (ok['I'] == I_) & (ok['F'] == F_)).sum())
reg = {(1, 0, 0): (-1.02, 0.72), (0, 1, 0): (1.02, 0.72), (0, 0, 1): (0, -1.08), (1, 1, 0): (0, 0.82), (1, 0, 1): (-0.62, -0.25), (0, 1, 1): (0.62, -0.25), (1, 1, 1): (0, 0.08)}
for kx, (xx, yy_) in reg.items(): b.text(xx, yy_, str(cnt(*map(bool, kx))), ha='center', va='center', fontsize=6.8, color=INK)
b.set_xlim(-1.5, 1.5); b.set_ylim(-1.5, 1.32); b.axis('off')
b.legend([Patch(fc=MODEL[k], alpha=0.5, lw=0) for k in ('O', 'I', 'F')], [f"{MNAME[k]} ({int(ok[k].sum())})" for k in ('O', 'I', 'F')], loc='upper center', bbox_to_anchor=(0.5, 0.02), title='Patients classified correctly', title_fontsize=6.5, alignment='left', **KW)
letter(fig, b, 'b', 0.02, 0.005)
# ---------------- C  types of error
c0 = fig.add_axes([0.775, 0.745, 0.205, 0.195]); ET = ['Adjacent grade, same subtype', 'Two grades apart, same subtype', 'Different subtype']; EC = ['#F3CDB8', '#DC917C', '#A9566C']; GR = np.array([2, 3, 4, 4, 2, 3])
def etype(k):
    pr = P[k].argmax(1); w = pr != y; same = SUB[pr] == SUB[y]; d = np.abs(GR[pr] - GR[y]); return np.array([(w & same & (d == 1)).sum(), (w & same & (d == 2)).sum(), (w & ~same).sum()])
E3 = {k: etype(k) for k in ('O', 'I', 'F')}; bot = np.zeros(3)
for j in range(3):
    v = np.array([E3[k][j] for k in ('O', 'I', 'F')]); c0.bar(range(3), v, 0.62, bottom=bot, color=EC[j], lw=0); bot += v
c0.set_xticks(range(3)); c0.set_xticklabels(['GlioScope-O', 'GlioScope-I', 'GlioScope-F'], fontsize=6.0); c0.set_ylim(0, 90); c0.set_yticks(range(0, 91, 30)); c0.set_ylabel('Misclassified patients'); c0.set_xlabel('Model'); open_axes(c0)
c0.legend([Patch(fc=cc, lw=0) for cc in EC], ET, loc='upper center', bbox_to_anchor=(0.42, -0.30), ncol=1, title='Type of error', title_fontsize=6.5, alignment='left', **KW); letter(fig, c0, 'c', 0.065, 0.015)
# ---------------- D  patient-level map
nc = sum(ok[k].astype(int) for k in ('O', 'I', 'F')); cfF = P['F'].max(1); od = np.lexsort((-cfF, -nc, y))
dt = fig.add_axes([0.135, 0.535, 0.845, 0.045]); dt.bar(np.arange(n), cfF[od], 1.0, color=tint(MODEL['F'], 0.6), lw=0); dt.set_xlim(-0.5, n - 0.5); dt.set_ylim(0, 1); dt.set_yticks([0, 0.5, 1]); dt.set_xticks([]); dt.set_ylabel('Confidence of\nGlioScope-F', rotation=0, ha='right', va='center', fontsize=6.3); open_axes(dt); dt.spines['bottom'].set_visible(False)
dm = fig.add_axes([0.135, 0.445, 0.845, 0.082]); img = np.ones((4, n, 3))
img[0] = np.array([to_rgb(CLS[i]) for i in y[od]])
for r_, k in enumerate(('O', 'I', 'F')): img[r_ + 1] = np.where(ok[k][od][:, None], np.array(to_rgb(MODEL[k])), np.array(tint(MODEL[k], 0.16)))
dm.imshow(img, aspect='auto', interpolation='nearest', extent=(-0.5, n - 0.5, 4, 0))
for yy_ in (1, 2, 3): dm.axhline(yy_, color='white', lw=1.0)
dm.set_yticks([0.5, 1.5, 2.5, 3.5]); dm.set_yticklabels(['WHO 2021 class', 'GlioScope-O', 'GlioScope-I', 'GlioScope-F'], fontsize=6.3); dm.set_xticks([0, 49, 99, 149, 199, n - 1]); dm.set_xticklabels([1, 50, 100, 150, 200, n]); dm.set_xlabel(f'Patients of the hold-out cohort (n = {n}), ordered by class and by the number of models that were correct'); dm.tick_params(axis='y', length=0)
for s_ in ('top', 'right'): dm.spines[s_].set_visible(False)
fig.legend([Patch(fc=CLS[i], lw=0) for i in range(6)], list(SHORT), loc='upper left', bbox_to_anchor=(0.13, 0.392), ncol=6, **KW)
fig.legend([Patch(fc=MODEL['F'], lw=0), Patch(fc=tint(MODEL['F'], 0.16), lw=0)], ['Correct (model colour)', 'Incorrect (light shade)'], loc='upper right', bbox_to_anchor=(0.985, 0.392), ncol=2, **KW)
letter(fig, dt, 'd', 0.125, 0.008)
# ---------------- E  accuracy against coverage
YB, HB = 0.172, 0.158
c = fig.add_axes([0.08, YB, 0.165, HB])
for k in ('O', 'I', 'F'):
    cf = P[k].max(1); o_ = np.argsort(-cf); hit = (P[k].argmax(1) == y)[o_]; cov = np.arange(1, n + 1) / n; ac = np.cumsum(hit) / np.arange(1, n + 1); s = cov >= 0.1
    c.plot(cov[s] * 100, ac[s], color=MODEL[k], lw=1.2, label=MNAME[k])
c.set_xlim(10, 100); c.set_ylim(0.5, 1.02); c.set_xticks([20, 40, 60, 80, 100]); c.set_yticks(np.arange(0.5, 1.01, 0.1)); c.set_xlabel('Patients retained (%)'); c.set_ylabel('Six-class accuracy'); open_axes(c)
c.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=1, **KW); letter(fig, c, 'e', 0.07, 0.015)
# ---------------- F  confidence of correct and incorrect predictions
f = fig.add_axes([0.325, YB, 0.165, HB]); bins = np.arange(0.2, 1.001, 0.1); hitF = ok['F']
f.hist([cfF[hitF], cfF[~hitF]], bins=bins, stacked=True, color=[MODEL['F'], '#C9706B'], lw=0.4, ec='white', label=['Correct', 'Incorrect'])
f.set_xlim(0.2, 1.0); f.set_xticks(np.arange(0.2, 1.01, 0.2)); f.set_ylim(0, 80); f.set_yticks(range(0, 81, 20)); f.set_xlabel('Confidence of GlioScope-F'); f.set_ylabel('Patients'); open_axes(f)
f.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=1, **KW); letter(fig, f, 'f', 0.06, 0.015)
# ---------------- G  calibration
d = fig.add_axes([0.575, YB, 0.165, HB])
def rel(yy, p, nb=5):
    cf = p.max(1); hit = p.argmax(1) == yy; o_ = np.argsort(cf); parts = np.array_split(o_, nb); return [cf[i].mean() for i in parts], [hit[i].mean() for i in parts]
d.plot([0.3, 1], [0.3, 1], ls=(0, (3, 2)), color='#7FB8A4', lw=0.8)
for (yy, p, lab, col) in ((y, P['F'], 'Hold-out', MODEL['F']), (ycv, pcv, 'Cross-validation', tint(MODEL['F'], 0.55))):
    xs, ys = rel(yy, p); d.plot(xs, ys, marker='o', ms=3.0, lw=1.2, color=col, label=lab)
d.set_xlim(0.3, 1); d.set_ylim(0.3, 1.02); d.set_xticks(np.arange(0.4, 1.01, 0.2)); d.set_yticks(np.arange(0.4, 1.01, 0.2)); d.set_xlabel('Confidence of GlioScope-F'); d.set_ylabel('Six-class accuracy'); open_axes(d)
h_, l_ = d.get_legend_handles_labels(); h_.append(Line2D([], [], ls=(0, (3, 2)), color='#7FB8A4', lw=0.8)); l_.append('Accuracy = confidence')
d.legend(h_, l_, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=1, **KW); letter(fig, d, 'g', 0.06, 0.015)
# ---------------- H  limited molecular data
e = fig.add_axes([0.82, YB, 0.165, HB]); r = abl.loc['SNV + CNV']; r2 = abl.loc['Expression + SNV + CNV + Methylation']
vF, lF, hF = ci2(P['Fmc']); vA, lA, hA = ci2(P['F'])
COND = [('O, mutation + copy number', tint(MODEL['O'], 0.5), [r.accuracy, r.subtype_accuracy], [r.acc_lo, r.sub_lo], [r.acc_hi, r.sub_hi]),
        ('F, slide + mutation + copy number', tint(MODEL['F'], 0.55), vF, lF, hF),
        ('O, all omics', MODEL['O'], [r2.accuracy, r2.subtype_accuracy], [r2.acc_lo, r2.sub_lo], [r2.acc_hi, r2.sub_hi]),
        ('F, slide + all omics', MODEL['F'], vA, lA, hA)]
for i, (lab, col, v, lo, hi) in enumerate(COND): bars(e, np.arange(2) + (i - 1.5) * 0.2, np.array(v, float), np.array(lo, float), np.array(hi, float), 0.18, col)
e.set_xticks([0, 1]); e.set_xticklabels(['Six-class', 'Subtype']); e.set_ylim(0, 1.05); e.set_yticks(np.arange(0, 1.01, 0.2)); e.set_ylabel('Accuracy'); e.set_xlabel('Task'); open_axes(e)
e.legend([Patch(fc=cc, lw=0) for _, cc, *_ in COND], [l for l, *_ in COND], loc='upper right', bbox_to_anchor=(1.02, -0.30), ncol=1, title='GlioScope model, input', title_fontsize=6.5, alignment='left', **KW); letter(fig, e, 'h', 0.06, 0.015)
# Methods:
# 1. Hold-out cohort, 244 patients with slide features; probabilities are the mean of the five models from cross-validation.
# 2. A, reference class against the class with the highest probability of GlioScope-F. B, patients whose class was predicted correctly by each model. C, misclassified patients of each model by type of error (grade distance within the subtype, or another subtype).
# 3. D, one column per patient, ordered by reference class, then by the number of models that were correct, then by the confidence of GlioScope-F (highest class probability).
# 4. E, patients ranked by confidence; accuracy among the most confident share. F, confidence of GlioScope-F in bins of 0.1, correct and incorrect predictions stacked. G, five equal-sized groups by confidence, hold-out and out-of-fold cross-validation (394 patients).
# 5. H, GlioScope-O (246 patients) and GlioScope-F (244 patients) with expression and methylation masked or with all data types; error bars, 95% confidence intervals from 2,000 bootstrap resamples of patients.
out = os.environ.get('FIG8_OUT', 'work/results/Fig8_reliability.png'); fig.savefig(out, dpi=400); fig.savefig(out[:-4] + '.pdf'); plt.close(fig)
print('font', FONT); print('errors', {k: E3[k].tolist() for k in E3}); print('conf correct/incorrect median', np.median(cfF[hitF]).round(3), np.median(cfF[~hitF]).round(3)); print('n models correct', np.bincount(nc).tolist())
