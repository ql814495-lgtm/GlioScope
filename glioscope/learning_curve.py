# -*- coding: utf-8 -*-
"""
learning_curve.py
Accuracy on the hold-out cohort as a function of the number of development patients used for training.

For each fraction of the development cohort (class-stratified random subset) the whole omics pipeline is repeated
on the subset only: feature selection, scaling, masked VAE, cascaded classifier and the logistic regression
(the training code of train_omics_fold.py is called unchanged). The 246 hold-out patients are the test set.
Also evaluates, with the stored five cross-validation models, the omics model on the hold-out cohort when only
some of the four data types are supplied (--ablation).
"""
import os, sys, json, itertools, shutil, time, warnings, importlib.util
import torch
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import f_classif
warnings.filterwarnings("ignore")
BASE = os.environ.get("GLIOSCOPE_BASE", ".")
GLIOMA = os.environ.get("GLIOSCOPE_GLIOMA", "data/TCGA_GLIOMA")
OUT = os.environ.get("LC_OUT", "work/figs2/lc"); TMP = os.path.join(OUT, "tmp")
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]; SUB = np.array([0, 0, 0, 1, 2, 2])
SUBTYPE_NAME = {"Astro": "Astrocytoma", "GBM": "GBM", "Oligo": "Oligodendroglioma"}
SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA", "IGR"}
CLIN = ["patient_id", "sample_id", "slide_id", "path", "subtype", "grade", "age", "gender", "race", "vital_status", "days_to_death", "days_to_last_follow_up", "OS_days"]
T0 = time.time()


def log(*a): print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def patient_indexed(df):
    if "patient_id" in df.columns: df = df.set_index("patient_id")
    tc = [c for c in df.columns if str(c).startswith("TCGA-")]
    if len(tc) > 0.5 * df.shape[1]:
        ic = [c for c in df.columns if c not in tc]
        if ic: df = df.drop_duplicates(ic[0]).set_index(ic[0])
        df = df[tc].apply(pd.to_numeric, errors="coerce").T
    df.index = df.index.astype(str).str[:12]
    df = df.loc[~df.index.duplicated()].select_dtypes(include=[np.number])
    return df.loc[:, ~df.columns.duplicated()]


def anova_top(X, y, n):
    Xv = X.values.astype(np.float64); med = np.nanmedian(Xv, axis=0); Xv = np.where(np.isnan(Xv), med, Xv)
    keep = Xv.std(axis=0) > 0; F = np.full(X.shape[1], -np.inf)
    F[keep] = np.nan_to_num(f_classif(Xv[:, keep], y)[0], nan=-np.inf)
    return list(X.columns[np.argsort(-F)[:n]])


def zscore_block(X, cols, train_ids):
    tr = X.loc[X.index.intersection(train_ids), cols].astype(np.float64); med = tr.median(axis=0)
    tr, B = tr.fillna(med), X[cols].astype(np.float64).fillna(med)
    return (B - tr.mean(axis=0)) / tr.std(axis=0).replace(0, 1e-6)


def load():
    lab = pd.read_csv(os.path.join(BASE, "glioscope", "WHO2021_rule_based_labels_all_TCGA_glioma.csv")).set_index("patient_id")
    hold = pd.read_csv(os.path.join(BASE, "external", "TCGA_holdout", "TCGA_holdout_246_patients.csv")).patient_id.values
    dev = pd.read_csv(os.path.join(BASE, "glioscope", "dataset_v2", "fold0", "omics_table.csv"), usecols=["patient_id"]).patient_id.drop_duplicates().values
    both = pd.Index(list(dev) + list(hold), dtype=object)
    expr = patient_indexed(pd.read_parquet(os.path.join(GLIOMA, "RNA", "TCGA-Glioma_FINAL_expression_patient_level.parquet"))); expr = expr.reindex(both.intersection(expr.index))
    expr = expr.loc[:, expr.std(axis=0) > 0].astype(np.float32)
    meth = patient_indexed(pd.read_parquet(os.path.join(GLIOMA, "Methylation", "TCGA-Glioma_FINAL_methylation_patient_level.parquet"))); meth = meth.reindex(both.intersection(meth.index)).astype(np.float32)
    g = pd.read_parquet(os.path.join(GLIOMA, "CNV", "TCGA-Glioma_FINAL_GISTIC2_patient_level.parquet")); gc = "Gene Symbol" if "Gene Symbol" in g.columns else g.columns[0]
    g = g.drop_duplicates(gc).set_index(gc)[[c for c in g.columns if str(c).startswith("TCGA-")]].apply(pd.to_numeric, errors="coerce").T; g.index = g.index.astype(str).str[:12]
    cnv = g.loc[~g.index.duplicated()]; cnv = cnv.reindex(both.intersection(cnv.index))
    x = pd.read_csv(os.path.join(BASE, "Ceccarelli2016_supp", "cBioPortal_lgggbm_tcga_pub_GISTIC2_cohort_patients_absent_locally.csv"), index_col=0).T; x.index = x.index.astype(str).str[:12]
    x = x.loc[x.index.isin(both) & ~x.index.isin(cnv.index)]; shared = cnv.columns.intersection(x.columns); cnv = pd.concat([cnv[shared], x[shared].astype(float)])
    maf = pd.read_csv(os.path.join(GLIOMA, "SNV", "TCGA-Glioma_FINAL_MC3.maf.gz"), sep="\t", comment="#", low_memory=False, usecols=lambda c: c in ("Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"))
    maf["patient_id"] = maf.Tumor_Sample_Barcode.astype(str).str[:12]
    assayed = set(pd.read_csv(os.path.join(GLIOMA, "cohort", "01_WXS_assayed_patients.csv")).patient_id.astype(str)) | set(maf.patient_id)
    sp = both[both.isin(list(assayed))]; m = maf[~maf.Variant_Classification.isin(SILENT) & maf.patient_id.isin(sp)]
    snv = (pd.crosstab(m.patient_id, m.Hugo_Symbol) > 0).astype(np.int8).reindex(sp, fill_value=0)
    cls = lab.WHO2021_class.reindex(both); project = lab.Study.reindex(both).astype(str).str.contains("Glioblastoma").map({True: "GBM", False: "LGG"})
    log(f"development {len(dev)}, hold-out {len(hold)} | expression {expr.shape}, methylation {meth.shape}, CNV {cnv.shape}, SNV {snv.shape}")
    return dev, hold, cls, project, expr, meth, cnv, snv


def build_fold(train_ids, val_ids, hold, cls, project, expr, meth, cnv, snv, d):
    """Feature selection and scaling on train_ids only; table for train, validation and hold-out (test) patients."""
    train_ids = pd.Index(train_ids, dtype=object); pats = pd.Index(list(train_ids) + list(val_ids) + list(hold), dtype=object); ytr = cls.reindex(train_ids)
    tr = expr.index.intersection(train_ids); e_cols = anova_top(expr.loc[tr], ytr.reindex(tr).values, 1000); E = zscore_block(expr, e_cols, train_ids)
    tr = meth.index.intersection(train_ids); ok = meth.columns[meth.loc[tr].isna().mean(axis=0) <= 0.20]
    m_cols = anova_top(meth.loc[tr, ok], ytr.reindex(tr).values, 200); Mx = zscore_block(meth, m_cols, train_ids)
    tr = snv.index.intersection(train_ids)
    fr = pd.DataFrame({p: snv.loc[tr[project.reindex(tr).values == p]].mean(axis=0) for p in ("LGG", "GBM")}).fillna(0.0)
    mean_f, diff_f = fr.mean(axis=1), (fr.LGG - fr.GBM).abs()
    s_cols = list(dict.fromkeys(list(mean_f.sort_values(ascending=False).index[:25]) + list(diff_f.sort_values(ascending=False).index[:25])))
    for gname in mean_f.sort_values(ascending=False).index:
        if len(s_cols) >= 50: break
        if gname not in s_cols: s_cols.append(gname)
    tr = cnv.index.intersection(train_ids); sc = []
    for p in ("LGG", "GBM"):
        a = cnv.loc[tr[project.reindex(tr).values == p]].abs(); sc.append((a == 1).mean(axis=0) + 2.0 * (a == 2).mean(axis=0))
    c_cols = list(pd.concat(sc, axis=1).max(axis=1).fillna(0).sort_values(ascending=False).index[:100])
    blocks, masks = [], []
    for B, cols, pref, suff, ph in ((E, e_cols, "EXP_", "", 0.0), (snv, s_cols, "SNV_", "_snv", 2.0), (cnv, c_cols, "CNV_", "_cnv", 3.0), (Mx, m_cols, "METH_", "", 0.0)):
        full = B[cols].reindex(pats); mk = full.notna().astype(np.int8); full = full.fillna(ph)
        full.columns = mk.columns = [f"{pref}{c}{suff}" for c in cols]; blocks.append(full); masks.append(mk)
    feat, mask = pd.concat(blocks, axis=1), pd.concat(masks, axis=1)
    clin = pd.DataFrame({c: "" for c in CLIN}, index=pats); clin["patient_id"] = pats; clin["slide_id"] = pats
    clin["subtype"] = cls.reindex(pats).str.split("_").str[0].map(SUBTYPE_NAME).values; clin["grade"] = cls.reindex(pats).str.split("_").str[1].values
    os.makedirs(d, exist_ok=True)
    pd.concat([clin.reset_index(drop=True), feat.reset_index(drop=True)], axis=1).to_csv(os.path.join(d, "omics_table.csv"), index=False)
    pd.concat([clin[["patient_id", "slide_id"]].reset_index(drop=True), mask.reset_index(drop=True)], axis=1).to_csv(os.path.join(d, "omics_mask.csv"), index=False)
    split = np.array(["train"] * len(train_ids) + ["val"] * len(val_ids) + ["test"] * len(hold))
    pd.DataFrame({"patient_id": pats, "slide_id": pats, "split": split}).to_csv(os.path.join(d, "slide_split_summary.csv"), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    dev, hold, cls, project, expr, meth, cnv, snv = load()
    spec = importlib.util.spec_from_file_location("tof", os.path.join(BASE, "glioscope", "train_omics_fold.py")); tof = importlib.util.module_from_spec(spec); spec.loader.exec_module(tof)
    tof.DATA, tof.RUNS = os.path.join(TMP, "data"), os.path.join(TMP, "runs"); tof.log = lambda *a: None
    yh = cls.reindex(hold).map(SIX.index).values; rows = []; done = os.path.join(OUT, "learning_curve_runs.csv")
    if os.path.exists(done): rows = pd.read_csv(done).to_dict("records")
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        for rep in range(5):
            if any(r["fraction"] == frac and r["repeat"] == rep for r in rows): continue
            rs = 1000 * rep + int(frac * 100)
            sub = np.asarray(dev, dtype=object) if frac == 1.0 else train_test_split(np.asarray(dev, dtype=object), train_size=frac, stratify=cls.reindex(dev).values, random_state=rs)[0]
            tr, va = train_test_split(sub, test_size=0.125, stratify=cls.reindex(sub).values, random_state=rs + 1)
            shutil.rmtree(TMP, ignore_errors=True)
            build_fold(tr, va, hold, cls, project, expr, meth, cnv, snv, os.path.join(TMP, "data", "fold0"))
            tof.SEED = 2026 + rs; tof.run_fold(0)
            p = pd.read_csv(os.path.join(TMP, "runs", "fold0", "omics", "test_predictions.csv"))
            for model in ("omics_model", "logistic_regression"):
                q = p[p.model == model].set_index("patient_id").loc[hold]; pr = q[["p_" + c for c in SIX]].values.argmax(1)
                rows.append({"fraction": frac, "repeat": rep, "n_patients": len(sub), "n_train": len(tr), "model": model, "accuracy": (pr == yh).mean(), "subtype_accuracy": (SUB[pr] == SUB[yh]).mean()})
            pd.DataFrame(rows).to_csv(done, index=False)
            log(f"fraction {frac} repeat {rep}: n = {len(sub)} | " + " | ".join(f"{r['model']} acc {r['accuracy']:.3f} subtype {r['subtype_accuracy']:.3f}" for r in rows[-2:]))
    shutil.rmtree(TMP, ignore_errors=True)
    R = pd.DataFrame(rows); print(R.groupby(["model", "n_patients"])[["accuracy", "subtype_accuracy"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
