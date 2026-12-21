# Fig. 2 (second layout): a molecular landscape of the hold-out cohort; b-e accuracy by task; f radar, hold-out; g image methods
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_style import *
from matplotlib.patches import Patch, Rectangle
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]; PC = ['p_' + c for c in SIX]; SUB = np.array([0, 0, 0, 1, 2, 2]); rng = np.random.default_rng(2026)
oof = pd.read_csv('work/cv/oof_predictions_all_models.csv'); hp = pd.read_csv('./external/TCGA_holdout/analysis/holdout_all_models_predictions.csv', index_col=0); yh = hp.true_class.map(SIX.index).values
MOD = [('O', 'Omics model', 'omics_model'), ('I', 'Image model', 'image_model'), ('F', 'Cross-attention fusion', 'cross_attention_fusion'), ('H', 'Subtype omics + grade image', 'hierarchical_combination'), ('LR', 'Logistic regression', 'logistic_regression')]
DEV = {m[0]: (oof[oof.model == m[1]].y.values, oof[oof.model == m[1]][PC].values) for m in MOD}; HO = {m[0]: (yh, hp[[f'p_{m[2]}_{c}' for c in SIX]].values) for m in MOD}
def four(y, p):
    pr = p.argmax(1); st = SUB[y]; ag, og = st == 0, st == 2
    return np.array([(pr == y).mean(), (SUB[pr] == st).mean(), (p[ag][:, :3].argmax(1) == y[ag]).mean(), (p[og][:, 4:].argmax(1) + 4 == y[og]).mean()])
def ci(y, p, n=2000):
    b = np.array([four(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]); return four(y, p), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)
R = {k: (ci(*DEV[k]), ci(*HO[k])) for k in DEV}; T = pd.read_csv('work/results/image_baselines_five_fold.csv').set_index('model')
TASK = ['Six-class diagnosis', 'Subtype', 'Astrocytoma grade', 'Oligodendroglioma grade']
Wt = pd.read_csv('./glioscope/WHO2021_rule_based_labels_all_TCGA_glioma.csv').set_index('patient_id').reindex(hp.index)

fig = plt.figure(figsize=(7.2, 8.0))
# ------------------------------------------------ a  landscape
P = HO['F'][1]; pred = P.argmax(1); conf = P.max(1); order = np.lexsort((-conf, pred, yh)); n = len(yh)
ALT, REF, NA = '#8C2A2A', '#F3E6CF', '#FFFFFF'; GRADE = {'G2': '#E6DFF0', 'G3': '#B7A3D4', 'G4': '#7A5BA8'}
def binary(s, pos): return np.where(s.isna(), -1, np.where(s.isin(pos), 1, 0))
ROWS = [('IDH mutation', binary(Wt['IDH status'], ['Mutant'])), ('1p/19q codeletion', binary(Wt['1p/19q codeletion'], ['codel'])), ('ATRX mutation', binary(Wt['ATRX status'], ['Mutant'])),
        ('TERT promoter mutation', binary(Wt['TERT promoter status'], ['Mutant'])), ('Chromosome 7 gain and 10 loss', binary(Wt['Chr 7 gain/Chr 10 loss'], ['Gain chr 7 & loss chr 10'])),
        ('EGFR amplification', binary(Wt['EGFR'], [2.0])), ('CDKN2A/B homozygous deletion', np.where(Wt['CDKN2A'].isna(), -1, ((Wt['CDKN2A'] == -2) | (Wt['CDKN2B'] == -2)).astype(int)))]
X0, WD = 0.235, 0.60; hh, gp = 0.0228, 0.0050
def strip(yb, colors, label):
    ax = fig.add_axes([X0, yb, WD, hh]); ax.imshow(np.array([[to_rgb(c) for c in colors]]), aspect='auto', interpolation='nearest', extent=(0, n, 0, 1))
    ax.set_xticks([]); ax.set_yticks([0.5]); ax.set_yticklabels([label], fontsize=6.3); ax.tick_params(axis='y', length=0)
    for s in ax.spines.values(): s.set_visible(False)
    return ax
yb = 0.957; a0 = strip(yb, [CLS[i] for i in yh[order]], 'Reference class'); yb -= hh + gp
strip(yb, [CLS[i] for i in pred[order]], 'Class predicted by GlioScope-F'); yb -= hh + gp
ac = fig.add_axes([X0, yb, WD, hh]); im = ac.imshow(conf[order][None, :], aspect='auto', cmap=TEAL, vmin=0.2, vmax=1, interpolation='nearest', extent=(0, n, 0, 1)); ac.set_xticks([]); ac.set_yticks([0.5]); ac.set_yticklabels(['Confidence'], fontsize=6.3); ac.tick_params(axis='y', length=0)
for s in ac.spines.values(): s.set_visible(False)
yb -= hh + gp; strip(yb, [GRADE.get(v, NA) for v in Wt['grade_used'].values[order]], 'Histological grade'); yb -= hh + gp + 0.008
for lab, v in ROWS:
    ax = strip(yb, [{1: ALT, 0: REF, -1: NA}[int(t)] for t in v[order]], lab); yb -= hh + gp
ax.set_xticks([0, 50, 100, 150, 200, n]); ax.tick_params(axis='x', length=2.5, labelsize=6.3); ax.set_xlabel('Patients of the hold-out cohort', labelpad=2); ax.spines['bottom'].set_visible(True)
kx = X0 + WD + 0.018
fig.legend([Patch(fc=c, lw=0) for c in CLS], SHORT, loc='upper left', bbox_to_anchor=(kx, 0.985), title='Class', title_fontsize=6.5, alignment='left', **KW)
fig.legend([Patch(fc=GRADE[k], lw=0) for k in GRADE], ['Grade 2', 'Grade 3', 'Grade 4'], loc='upper left', bbox_to_anchor=(kx, 0.865), title='Histological grade', title_fontsize=6.5, alignment='left', **KW)
fig.legend([Patch(fc=ALT, lw=0), Patch(fc=REF, lw=0), Patch(fc=NA, ec='#C9B8A0', lw=0.5)], ['Present', 'Absent', 'Not assessed'], loc='upper left', bbox_to_anchor=(kx, 0.79), title='Alteration', title_fontsize=6.5, alignment='left', **KW)
cb = fig.add_axes([kx + 0.008, 0.668, 0.085, 0.010]); cbar = fig.colorbar(im, cax=cb, orientation='horizontal'); cbar.set_ticks([0.2, 0.6, 1.0]); cbar.ax.tick_params(labelsize=6, length=2); cbar.outline.set_linewidth(0.4); cb.set_title('Confidence', fontsize=6.5, loc='left', pad=3)
fig.text(0.012, 0.975, 'A', fontsize=9, fontweight='bold', va='bottom')
# ------------------------------------------------ b-e  accuracy by task
X0b, Wb, G, Y0, H = 0.062, 0.205, 0.028, 0.385, 0.15
for t in range(4):
    ax = fig.add_axes([X0b + t * (Wb + G), Y0, Wb, H])
    for k, m in enumerate(MOD):
        c = MODEL[m[0]]
        for j in range(2):
            v, lo, hi = (R[m[0]][j][q][t] for q in range(3)); bars(ax, [k + (j - 0.5) * 0.4], [v], [lo], [hi], 0.36, c if j == 0 else tint(c, 0.45))
        ax.add_patch(Rectangle((k - 0.42, -0.075), 0.84, 0.04, color=c, clip_on=False, transform=ax.get_xaxis_transform(), lw=0))
    ax.set_xticks(range(5)); ax.set_xticklabels([m[0] for m in MOD], fontsize=6.3); ax.tick_params(axis='x', length=0, pad=8); ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 1); ax.set_yticks(np.arange(0, 1.01, 0.2))
    if t == 0: ax.set_ylabel('Accuracy')
    else: ax.set_yticklabels([])
    open_axes(ax); ax.set_title(TASK[t], fontsize=7, loc='left', pad=3); ax.set_xlabel('Model', labelpad=3); ax.text(-0.02 if t else -0.29, 1.10, 'BCDE'[t], transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
fig.legend([Patch(fc=MODEL[m[0]], lw=0) for m in MOD], [f'{m[0]}, {MNAME[m[0]]}' for m in MOD], loc='upper left', bbox_to_anchor=(0.055, 0.612), ncol=5, **KW)
fig.legend([Patch(fc=MODEL['O'], lw=0), Patch(fc=tint(MODEL['O'], 0.45), lw=0)], ['Dark shade, cross-validation (n = 394)', 'Light shade, hold-out cohort (n = 244)'], loc='upper left', bbox_to_anchor=(0.055, 0.588), ncol=2, **KW)
# ------------------------------------------------ f  radar, hold-out
def seven(yy, p):
    pr = p.argmax(1); st = SUB[yy]; ag, og = st == 0, st == 2; pn = p / p.sum(1, keepdims=True)
    return [(pr == yy).mean(), balanced_accuracy_score(yy, pr), f1_score(yy, pr, average='macro'), roc_auc_score(yy, pn, multi_class='ovr', average='macro'), (SUB[pr] == st).mean(), (p[ag][:, :3].argmax(1) == yy[ag]).mean(), (p[og][:, 4:].argmax(1) + 4 == yy[og]).mean()]
LAB = ['Six-class\naccuracy', 'Balanced\naccuracy', 'Macro F1', 'Macro AUC', 'Subtype\naccuracy', 'Astrocytoma\ngrade accuracy', 'Oligodendroglioma\ngrade accuracy']
ang = np.linspace(0, 2 * np.pi, 7, endpoint=False); angc = np.r_[ang, ang[0]]
ar = fig.add_axes([0.095, 0.040, 0.30, 0.205], polar=True); ar.set_theta_offset(np.pi / 2); ar.set_theta_direction(-1)
for k, *_ in MOD:
    v = seven(*HO[k]); v = np.r_[v, v[0]]; ar.plot(angc, v, color=MODEL[k], lw=1.1); ar.fill(angc, v, color=MODEL[k], alpha=0.06)
ar.set_ylim(0.4, 1.0); ar.set_yticks([0.4, 0.6, 0.8, 1.0]); ar.set_yticklabels(['', '', '0.8', '1.0'], fontsize=5.6, color=INK); ar.set_rlabel_position(116)
ar.set_xticks(ang); ar.set_xticklabels(LAB, fontsize=6.0, linespacing=0.95); ar.tick_params(axis='x', pad=2)
ar.grid(color='#D9CDB8', lw=0.5); ar.spines['polar'].set_color('#C9B8A0'); ar.spines['polar'].set_linewidth(0.6)
fig.text(0.012, 0.268, 'F', fontsize=9, fontweight='bold', va='bottom'); fig.text(0.04, 0.2725, 'Hold-out cohort (n = 244)', fontsize=7, va='bottom')
# ------------------------------------------------ g  image methods
axf = fig.add_axes([0.555, 0.085, 0.43, 0.15]); MB = [('Image model', 'GlioScope-I', MODEL['I']), ('TransMIL', 'TransMIL', '#6C8FB3'), ('ABMIL', 'ABMIL', '#B9A6CF'), ('CLAM', 'CLAM', '#D9A9A0')]
K = [('Six-class', 'accuracy', 'acc_lo', 'acc_hi'), ('Subtype', 'subtype', 'sub_lo', 'sub_hi'), ('Astrocytoma\ngrade', 'astro_grade', 'ag_lo', 'ag_hi'), ('Oligodendroglioma\ngrade', 'oligo_grade', 'og_lo', 'og_hi')]
for j, (m, lab, fc) in enumerate(MB): bars(axf, np.arange(4) + (j - 1.5) * 0.2, [T.loc[m, k[1]] for k in K], [T.loc[m, k[2]] for k in K], [T.loc[m, k[3]] for k in K], 0.18, fc, label=lab)
axf.set_xticks(range(4)); axf.set_xticklabels([k[0] for k in K], fontsize=6.3, linespacing=0.95); axf.set_ylim(0, 1); axf.set_yticks(np.arange(0, 1.01, 0.2)); axf.set_ylabel('Accuracy'); axf.set_xlabel('Task'); axf.set_xlim(-0.55, 3.55)
open_axes(axf); axf.set_title('Image models, cross-validation (n = 394)', fontsize=7, loc='left', pad=3); axf.text(-0.13, 1.14, 'G', transform=axf.transAxes, fontsize=9, fontweight='bold', va='bottom'); axf.legend(loc='upper left', bbox_to_anchor=(0.0, -0.36), ncol=4, **KW)
# Methods:
# 1. a, 244 hold-out patients, one column each, ordered by reference class, predicted class and decreasing confidence; predicted class and confidence from the mean probability of the five GlioScope-F models; alterations from the TCGA annotation.
# 2. b-e, patient-level accuracy for four tasks, pooled out-of-fold cross-validation (394 patients) and hold-out (244 patients); error bars, 95% confidence intervals from 2,000 bootstrap resamples of patients.
# 3. f, seven measures in the hold-out cohort on a radial axis from 0.4 to 1.0. g, image-only methods in cross-validation with the same patch features and training settings.
out = os.environ.get('FIG2_OUT', 'work/results/new_figs/Fig2_diagnostic_accuracy.png'); fig.savefig(out, dpi=400); fig.savefig(out[:-4] + '.pdf'); plt.close(fig); print('font', FONT)
print({k: np.round(seven(*HO[k]), 3).tolist() for k in HO})
