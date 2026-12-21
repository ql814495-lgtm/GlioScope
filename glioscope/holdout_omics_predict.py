# -*- coding: utf-8 -*-
"""
holdout_omics_predict.py
Hold-out test of the omics-based models (no slides needed).

For the 246 hold-out patients it
  1. reads the four omics data types with the same code as build_dataset.py,
  2. for each cross-validation round builds the 1,350 features with the feature list and the scaling values
     stored for that round (nothing is re-selected or re-scaled on hold-out patients),
  3. applies the stored masked VAE and cascaded classifier of the round, and a logistic regression refitted on
     the training and validation patients of the round exactly as in train_omics_fold.py,
  4. averages the class probabilities of the five rounds,
  5. writes patient-level predictions, metrics, and the omics embeddings needed later by the fusion model.

Checks made before predicting
  a. the features computed here for development patients equal those stored in omics_table.csv,
  b. the stored test predictions of the omics model and of the logistic regression are reproduced.

Run (CPU is enough, a few minutes):
  python <project folder>\\glioscope\\holdout_omics_predict.py
"""
import os, json, time, warnings
import torch                       # torch first (Windows library order)
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings("ignore")

BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GLIOMA = os.environ.get("GLIOSCOPE_GLIOMA", os.path.join(BASE, "data", "TCGA_GLIOMA"))
DATA = os.path.join(BASE, "glioscope", "dataset_v2")
RUNS = os.path.join(BASE, "glioscope", "runs")
OUT = os.environ.get("HOLDOUT_OUT", os.path.join(BASE, "external", "TCGA_holdout", "analysis"))
LABELS = os.path.join(BASE, "glioscope", "WHO2021_rule_based_labels_all_TCGA_glioma.csv")
HOLD = os.path.join(BASE, "external", "TCGA_holdout", "TCGA_holdout_246_patients.csv")
EXPR = os.path.join(GLIOMA, "RNA", "TCGA-Glioma_FINAL_expression_patient_level.parquet")
METH = os.path.join(GLIOMA, "Methylation", "TCGA-Glioma_FINAL_methylation_patient_level.parquet")
GISTIC = os.path.join(GLIOMA, "CNV", "TCGA-Glioma_FINAL_GISTIC2_patient_level.parquet")
MAF = os.path.join(GLIOMA, "SNV", "TCGA-Glioma_FINAL_MC3.maf.gz")
WXS = os.path.join(GLIOMA, "cohort", "01_WXS_assayed_patients.csv")
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB = np.array([0, 0, 0, 1, 2, 2])
SUB_SHORT = {"Astrocytoma": "Astro", "Oligodendroglioma": "Oligo", "GBM": "GBM"}
HIER = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (2, 0), 4: (1, 0), 5: (1, 1)}
SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA", "IGR"}
LATENT = 128
RNG = np.random.default_rng(2026)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


class UnsupervisedVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                     nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU())
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
                                     nn.Linear(512, input_dim))

    def forward(self, x):
        return self.fc_mu(self.encoder(x))


class BranchNet(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, out_dim))

    def forward(self, x):
        return self.net(x)


class UnifiedCascadeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.sub_net, self.ast_net, self.oli_net = BranchNet(LATENT, 3), BranchNet(LATENT, 3), BranchNet(LATENT, 2)

    def forward(self, x):
        sp, ap, op = (torch.softmax(n(x), 1) for n in (self.sub_net, self.ast_net, self.oli_net))
        cols = []
        for i in range(6):
            s, g = HIER[i]
            cols.append(sp[:, 0] * ap[:, g] if s == 0 else (sp[:, 1] * op[:, g] if s == 1 else sp[:, 2]))
        return torch.stack(cols, 1)


def patient_indexed(df, name):
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    tcga_cols = [c for c in df.columns if str(c).startswith("TCGA-")]
    if len(tcga_cols) > 0.5 * df.shape[1]:
        id_cols = [c for c in df.columns if c not in tcga_cols]
        if id_cols:
            df = df.drop_duplicates(id_cols[0]).set_index(id_cols[0])
        df = df[tcga_cols].apply(pd.to_numeric, errors="coerce").T
    df.index = df.index.astype(str).str[:12]
    df = df.loc[~df.index.duplicated()]
    df = df.select_dtypes(include=[np.number])
    return df.loc[:, ~df.columns.duplicated()]


def metrics(y, P):
    pr = P.argmax(1); st = SUB[y]; ag, og = st == 0, st == 2
    return {"n": len(y), "accuracy": (pr == y).mean(), "balanced_accuracy": balanced_accuracy_score(y, pr),
            "macro_F1": f1_score(y, pr, average="macro"), "macro_AUC": roc_auc_score(y, P / P.sum(1, keepdims=True), multi_class="ovr"),
            "subtype_accuracy": (SUB[pr] == st).mean(),
            "astro_grade_accuracy": (P[ag][:, :3].argmax(1) == y[ag]).mean(), "astro_n": int(ag.sum()),
            "oligo_grade_accuracy": (P[og][:, 4:].argmax(1) + 4 == y[og]).mean(), "oligo_n": int(og.sum())}


def main():
    os.makedirs(OUT, exist_ok=True)
    hold = pd.read_csv(HOLD).set_index("patient_id")
    lab = pd.read_csv(LABELS).set_index("patient_id")
    assert (lab.WHO2021_class.reindex(hold.index) == hold.WHO2021_class).all()
    dev = pd.read_csv(os.path.join(DATA, "fold0", "omics_table.csv"), usecols=["patient_id"]).patient_id.drop_duplicates()
    assert not set(dev) & set(hold.index), "hold-out and development patients overlap"
    both = pd.Index(list(hold.index) + list(dev), dtype=object)
    y = hold.WHO2021_class.map(SIX.index).values
    log(f"hold-out patients {len(hold)} |", hold.WHO2021_class.value_counts().reindex(SIX).to_dict(), f"| development patients {len(dev)} (used for checks only)")

    # ---------------- raw data, same reading as build_dataset.py
    expr = patient_indexed(pd.read_parquet(EXPR), "expression"); expr = expr.reindex(both.intersection(expr.index))
    assert np.nanmax(expr.values) <= 100, "expression is expected on a log scale, as in the development data"
    meth = patient_indexed(pd.read_parquet(METH), "methylation"); meth = meth.reindex(both.intersection(meth.index))
    g = pd.read_parquet(GISTIC)
    gene_col = "Gene Symbol" if "Gene Symbol" in g.columns else g.columns[0]
    g = g.drop_duplicates(gene_col).set_index(gene_col)[[c for c in g.columns if str(c).startswith("TCGA-")]].apply(pd.to_numeric, errors="coerce").T
    g.index = g.index.astype(str).str[:12]
    cnv = g.loc[~g.index.duplicated()]; cnv = cnv.reindex(both.intersection(cnv.index))
    maf = pd.read_csv(MAF, sep="\t", comment="#", low_memory=False, usecols=lambda c: c in ("Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"))
    maf["patient_id"] = maf.Tumor_Sample_Barcode.astype(str).str[:12]
    assayed = set(pd.read_csv(WXS).patient_id.astype(str)) | set(maf.patient_id)
    snv_pat = both[both.isin(list(assayed))]
    m = maf[~maf.Variant_Classification.isin(SILENT) & maf.patient_id.isin(snv_pat)]
    snv = (pd.crosstab(m.patient_id, m.Hugo_Symbol) > 0).astype(float).reindex(snv_pat, fill_value=0.0)
    have = pd.DataFrame({"expression": hold.index.isin(expr.index), "SNV": hold.index.isin(snv.index), "CNV": hold.index.isin(cnv.index),
                         "methylation": hold.index.isin(meth.index)}, index=hold.index)
    log("hold-out patients with each data type:", have.sum().to_dict())

    def build(pats, k):
        """Standardized 1,350-feature matrix and mask for the given patients with the stored lists and scaling of round k."""
        d = os.path.join(DATA, f"fold{k}")
        feats = list(pd.read_csv(os.path.join(d, "omics_table.csv"), nrows=0).columns[13:])
        sc = pd.read_csv(os.path.join(d, "scaling_from_training_patients.csv")).set_index("feature")
        sd = pd.read_csv(os.path.join(RUNS, f"fold{k}", "omics", "snv_cnv_scaling.csv")).set_index("feature")
        X = np.zeros((len(pats), len(feats))); M = np.zeros_like(X); RAW = np.zeros_like(X)
        for j, f in enumerate(feats):
            if f.startswith("EXP_") or f.startswith("METH_"):
                src, name = (expr, f[4:]) if f.startswith("EXP_") else (meth, f[5:])
                v = src[name].reindex(pats).values.astype(float) if name in src.columns else np.full(len(pats), np.nan)
                ok = pd.Index(pats).isin(src.index)
                v = np.where(np.isnan(v) & ok, sc.train_median[name], v)                     # single missing values of a patient who has the data type
                z = (v - sc.train_mean[name]) / sc.train_sd[name]
                RAW[:, j] = np.where(ok, z, 0.0); X[:, j] = RAW[:, j]; M[:, j] = ok
            else:
                src, name = (snv, f[4:-4]) if f.startswith("SNV_") else (cnv, f[4:-4])
                ok = pd.Index(pats).isin(src.index)
                v = src[name].reindex(pats).values.astype(float) if name in src.columns else np.where(ok, 0.0, np.nan)
                ok = ok & ~np.isnan(v)
                RAW[:, j] = np.where(ok, v, 2.0 if f.startswith("SNV_") else 3.0)
                X[:, j] = np.where(ok, (np.nan_to_num(v) - sd.train_mean[f]) / sd.train_sd[f], 0.0); M[:, j] = ok
        return feats, X, M, RAW

    def models(k):
        vae = UnsupervisedVAE(1350, LATENT); vae.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "omics", "vae_model.pth"), map_location="cpu")); vae.eval()
        cas = UnifiedCascadeModel(); cas.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "omics", "best_cascade.pth"), map_location="cpu")); cas.eval()
        return vae, cas

    P_om, P_lr, P_hid = [], [], []
    for k in range(5):
        d = os.path.join(DATA, f"fold{k}")
        tab = pd.read_csv(os.path.join(d, "omics_table.csv"), low_memory=False)
        msk = pd.read_csv(os.path.join(d, "omics_mask.csv"))
        spl = pd.read_csv(os.path.join(d, "slide_split_summary.csv"))
        first = ~tab.patient_id.duplicated()
        dpat = tab.patient_id[first].values; split = spl.split[first].values
        feats = list(tab.columns[13:])
        Md = msk.loc[first, feats].values.astype(float); Rd = tab.loc[first, feats].values.astype(float)
        yd = np.array([SIX.index(a + "_" + str(b)) for a, b in zip(tab.subtype[first].map(SUB_SHORT), tab.grade[first])])
        # check a: features computed from the raw files equal the stored table (patients whose CNV came from the local file)
        f2, Xd, Md2, Rd2 = build(dpat, k)
        assert f2 == feats
        cnv_cols = np.array([f.startswith("CNV_") for f in feats]); local = pd.Index(dpat).isin(cnv.index)
        same_mask = (Md2 == Md)[local].all() and (Md2 == Md)[:, ~cnv_cols].all()
        diff = np.abs(np.where(Md2 == 1, Rd2, 0) - np.where(Md == 1, Rd, 0))[local].max()
        # development matrix exactly as in training (stored table + stored scaling), used for the logistic regression
        sd = pd.read_csv(os.path.join(RUNS, f"fold{k}", "omics", "snv_cnv_scaling.csv")).set_index("feature")
        Xtrain = np.where(Md == 1, Rd, 0.0)
        for j, f in enumerate(feats):
            if f in sd.index: Xtrain[:, j] = np.where(Md[:, j] == 1, (Rd[:, j] - sd.train_mean[f]) / sd.train_sd[f], 0.0)
        vae, cas = models(k)
        ref = pd.read_csv(os.path.join(RUNS, f"fold{k}", "omics", "test_predictions.csv"))
        te = split == "test"
        with torch.no_grad():
            p_te = cas(vae(torch.tensor(Xtrain[te], dtype=torch.float32))).numpy()
        r1 = ref[ref.model == "omics_model"].set_index("patient_id").loc[dpat[te], ["p_" + c for c in SIX]].values
        lr = LogisticRegression(C=0.05, max_iter=3000).fit(Xtrain[~te], yd[~te])
        p_lr = np.zeros((te.sum(), 6)); p_lr[:, lr.classes_] = lr.predict_proba(Xtrain[te])
        r2 = ref[ref.model == "logistic_regression"].set_index("patient_id").loc[dpat[te], ["p_" + c for c in SIX]].values
        log(f"round {k} checks | computed features vs stored table: masks equal {bool(same_mask)}, largest difference {diff:.1e} | "
            f"stored test predictions reproduced: omics model {np.abs(p_te - r1).max():.1e}, logistic regression {np.abs(p_lr - r2).max():.1e}")
        assert same_mask and diff < 1e-4 and np.abs(p_te - r1).max() < 1e-3 and np.abs(p_lr - r2).max() < 2e-2   # logistic regression is refitted: small solver differences between library versions
        # hold-out patients
        _, Xh, Mh, _ = build(hold.index.values, k)
        hide = np.array([f.startswith("EXP_") or f.startswith("METH_") for f in feats])
        Xh_hid = Xh.copy(); Xh_hid[:, hide] = 0.0
        with torch.no_grad():
            e_obs = vae(torch.tensor(Xh, dtype=torch.float32)); e_hid = vae(torch.tensor(Xh_hid, dtype=torch.float32))
            P_om.append(cas(e_obs).numpy()); P_hid.append(cas(e_hid).numpy())
        p = np.zeros((len(hold), 6)); p[:, lr.classes_] = lr.predict_proba(Xh); P_lr.append(p)
        np.savez(os.path.join(RUNS, f"fold{k}", "omics", "holdout_omics_embeddings.npz"), patient_id=hold.index.values.astype(str), label6=y,
                 observed=e_obs.numpy().astype(np.float32), without_expr_meth=e_hid.numpy().astype(np.float32), features_observed_share=Mh.mean(1))
    res, out = [], pd.DataFrame({"true_class": hold.WHO2021_class}, index=hold.index)
    for name, Ps in (("Omics model", P_om), ("Logistic regression", P_lr), ("Omics model, expression and methylation hidden", P_hid)):
        P = np.mean(Ps, 0); mm = metrics(y, P)
        b = np.array([[(P[i].argmax(1) == y[i]).mean(), (SUB[P[i].argmax(1)] == SUB[y[i]]).mean()] for i in (RNG.integers(0, len(y), len(y)) for _ in range(2000))])
        mm.update(model=name, accuracy_CI=f"{np.percentile(b[:, 0], 2.5):.3f} to {np.percentile(b[:, 0], 97.5):.3f}",
                  subtype_CI=f"{np.percentile(b[:, 1], 2.5):.3f} to {np.percentile(b[:, 1], 97.5):.3f}",
                  accuracy_single_rounds=" ".join(f"{(p.argmax(1) == y).mean():.3f}" for p in Ps))
        res.append(mm)
        tag = {"Omics model": "omics", "Logistic regression": "lr", "Omics model, expression and methylation hidden": "omics_hidden"}[name]
        for j, c in enumerate(SIX): out[f"p_{tag}_{c}"] = P[:, j]
        out[f"pred_{tag}"] = [SIX[i] for i in P.argmax(1)]
        cm = pd.crosstab(hold.WHO2021_class.values, np.array(SIX)[P.argmax(1)], rownames=["true"], colnames=["predicted"]).reindex(index=SIX, columns=SIX).fillna(0).astype(int)
        log(f"\nconfusion matrix, {name}:\n" + cm.to_string())
    res = pd.DataFrame(res).set_index("model")
    res.to_csv(os.path.join(OUT, "holdout_omics_metrics.csv")); out.to_csv(os.path.join(OUT, "holdout_omics_predictions.csv"))
    pd.set_option("display.width", 250)
    log("\nhold-out results, patient level (mean probability of the five rounds):\n" + res.to_string(float_format=lambda v: f"{v:.3f}"))
    log("Output folder: " + OUT)


if __name__ == "__main__":
    main()
