# -*- coding: utf-8 -*-
"""
build_dataset.py
Build the glioma multi-omics tables with patient-level 5-fold cross-validation.

What it does
  1. Cohort: patients with image features and a rule-based WHO 2021 class (six classes).
  2. Patient-level stratified 5-fold split; inside each fold the remaining patients are split
     into training and validation (about 70 / 10 / 20 overall).
  3. For every fold, feature selection and scaling use TRAINING patients only:
       expression  : log2(CPM+1) when the matrix holds counts, ANOVA F-test, top 1000 genes, z-score
       SNV         : non-silent MC3 calls, 25 most frequent + 25 most different between LGG and GBM projects
       CNV         : GISTIC2 thresholded calls, weighted alteration score, top 100 genes
                     (cohort patients absent from the local file take the calls of Ceccarelli et al. 2016)
       methylation : probes with <= 20% missing, ANOVA F-test, top 200 probes, median fill, z-score
  4. A whole modality that a patient lacks is NOT imputed. It is written as a placeholder
     (0 for expression / methylation, 2 for SNV, 3 for CNV) and flagged 0 in the mask file.
  5. Each output table has one row per slide
     (13 clinical columns, 1000 expression, 50 SNV, 100 CNV, 200 methylation).

Run:
  python <project folder>\\glioscope\\build_dataset.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_selection import f_classif

# ----------------------------------------------------------------------------- configuration
BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
GLIOMA = os.environ.get("GLIOSCOPE_GLIOMA", os.path.join(BASE, "data", "TCGA_GLIOMA"))
SLIDE_TABLE = os.path.join(BASE, "data", "slide_table.csv")   # one row per slide, 13 clinical columns
LABELS = os.path.join(BASE, "glioscope", "WHO2021_rule_based_labels_all_TCGA_glioma.csv")
OUT = os.environ.get("GLIOSCOPE_OUT", os.path.join(BASE, "glioscope", "dataset_v2"))
EXPR = os.path.join(GLIOMA, "RNA", "TCGA-Glioma_FINAL_expression_patient_level.parquet")
METH = os.path.join(GLIOMA, "Methylation", "TCGA-Glioma_FINAL_methylation_patient_level.parquet")
GISTIC = os.path.join(GLIOMA, "CNV", "TCGA-Glioma_FINAL_GISTIC2_patient_level.parquet")
MAF = os.path.join(GLIOMA, "SNV", "TCGA-Glioma_FINAL_MC3.maf.gz")
WXS = os.path.join(GLIOMA, "cohort", "01_WXS_assayed_patients.csv")
# GISTIC2 calls of Ceccarelli et al. 2016 (cBioPortal study lgggbm_tcga_pub) for cohort patients absent from the local file
CNV_EXTRA = os.path.join(BASE, "Ceccarelli2016_supp", "cBioPortal_lgggbm_tcga_pub_GISTIC2_cohort_patients_absent_locally.csv")

N_FOLDS, SEED = 5, 2026
N_EXPR, N_SNV, N_CNV, N_METH = 1000, 50, 100, 200
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUBTYPE_NAME = {"Astro": "Astrocytoma", "GBM": "GBM", "Oligo": "Oligodendroglioma"}
SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA", "IGR"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def patient_indexed(df, name):
    """Return a numeric patient x feature frame indexed by 12-character TCGA patient id."""
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    tcga_cols = [c for c in df.columns if str(c).startswith("TCGA-")]
    if len(tcga_cols) > 0.5 * df.shape[1]:
        # stored as features x patients (one row per gene or probe): turn it into patients x features
        id_cols = [c for c in df.columns if c not in tcga_cols]
        if id_cols:
            df = df.drop_duplicates(id_cols[0]).set_index(id_cols[0])
        df = df[tcga_cols].apply(pd.to_numeric, errors="coerce").T
    df.index = df.index.astype(str).str[:12]
    if not str(df.index[0]).startswith("TCGA"):
        raise SystemExit(f"{name}: the row index does not hold TCGA patient ids (first value {df.index[0]!r})")
    df = df.loc[~df.index.duplicated()]
    df = df.select_dtypes(include=[np.number])
    df = df.loc[:, ~df.columns.duplicated()]
    return df


# ----------------------------------------------------------------------------- 1. cohort
for p in (SLIDE_TABLE, LABELS, EXPR, METH, GISTIC, MAF, WXS):
    if not os.path.exists(p):
        raise SystemExit("missing input file: " + p)
os.makedirs(OUT, exist_ok=True)

lab = pd.read_csv(LABELS)
lab = lab[lab.WHO2021_class.isin(SIX) & (lab.features_extracted == True)].set_index("patient_id")
slides = pd.read_csv(SLIDE_TABLE, usecols=range(13), low_memory=False)
CLIN = list(slides.columns)
slides = slides[slides.patient_id.isin(lab.index)].reset_index(drop=True)
cls = lab.WHO2021_class
slides["subtype"] = slides.patient_id.map(cls).str.split("_").str[0].map(SUBTYPE_NAME)
slides["grade"] = slides.patient_id.map(cls).str.split("_").str[1]
for c in ("days_to_death", "days_to_last_follow_up"):
    slides[c] = pd.to_numeric(slides[c], errors="coerce")
dead = slides.vital_status.astype(str).str.strip().str.lower().eq("dead")
slides["OS_days"] = np.where(dead, slides.days_to_death, slides.days_to_last_follow_up)  # observed values only
patients = pd.Index(sorted(slides.patient_id.astype(str).unique()), dtype=object)
y_all = cls.reindex(patients)
project = lab.Study.reindex(patients).astype(str).str.contains("Glioblastoma").map({True: "GBM", False: "LGG"})
log(f"cohort: {len(patients)} patients, {len(slides)} slides |", y_all.value_counts().reindex(SIX).to_dict())

# ----------------------------------------------------------------------------- 2. raw data
log("reading expression ...")
expr = patient_indexed(pd.read_parquet(EXPR), "expression")
expr = expr.reindex(patients.intersection(expr.index))
vals = expr.values
looks_like_counts = (np.nanmedian(np.nansum(vals, axis=1)) > 1e6) and np.allclose(vals[:20, :200], np.round(vals[:20, :200]), equal_nan=True)
if looks_like_counts:
    expr = np.log2(expr.div(expr.sum(axis=1), axis=0) * 1e6 + 1.0)
    how = "raw counts -> log2(CPM + 1)"
elif np.nanmax(vals) > 100:
    expr = np.log2(expr.clip(lower=0) + 1.0)
    how = "linear scale -> log2(x + 1)"
else:
    how = "already on a log scale, used as is"
expr = expr.loc[:, expr.std(axis=0) > 0].astype(np.float32)
log(f"expression: {expr.shape[0]} cohort patients x {expr.shape[1]} genes | {how}")

log("reading methylation ...")
meth = patient_indexed(pd.read_parquet(METH), "methylation")
meth = meth.reindex(patients.intersection(meth.index)).astype(np.float32)
log(f"methylation: {meth.shape[0]} cohort patients x {meth.shape[1]} probes | value range {np.nanmin(meth.values):.3f} to {np.nanmax(meth.values):.3f}")

log("reading GISTIC2 ...")
g = pd.read_parquet(GISTIC)
gene_col = "Gene Symbol" if "Gene Symbol" in g.columns else g.columns[0]
pat_cols = [c for c in g.columns if str(c).startswith("TCGA-")]
g = g.drop_duplicates(gene_col).set_index(gene_col)[pat_cols].apply(pd.to_numeric, errors="coerce").T
g.index = g.index.astype(str).str[:12]
cnv = g.loc[~g.index.duplicated()].reindex(patients.intersection(g.index))
n_local = cnv.shape[0]
if os.path.exists(CNV_EXTRA):
    x = pd.read_csv(CNV_EXTRA, index_col=0).T            # patients x genes, same -2..2 coding
    x.index = x.index.astype(str).str[:12]
    x = x.loc[x.index.isin(patients) & ~x.index.isin(cnv.index)]
    shared = cnv.columns.intersection(x.columns)         # keep genes called in both sources
    cnv = pd.concat([cnv[shared], x[shared].astype(float)])
    log(f"CNV: {n_local} patients from the local file + {x.shape[0]} from Ceccarelli 2016, {len(shared)} genes called in both")
log(f"CNV: {cnv.shape[0]} cohort patients x {cnv.shape[1]} genes | values {sorted(pd.unique(cnv.values.ravel())[:8].tolist())}")

log("reading MC3 mutations ...")
maf = pd.read_csv(MAF, sep="\t", comment="#", low_memory=False,
                  usecols=lambda c: c in ("Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"))
maf["patient_id"] = maf.Tumor_Sample_Barcode.astype(str).str[:12]
assayed = set(pd.read_csv(WXS).patient_id.astype(str)) | set(maf.patient_id)
snv_pat = patients[patients.isin(list(assayed))]
m = maf[~maf.Variant_Classification.isin(SILENT) & maf.patient_id.isin(snv_pat)]
snv = (pd.crosstab(m.patient_id, m.Hugo_Symbol) > 0).astype(np.int8).reindex(snv_pat, fill_value=0)
log(f"SNV: {snv.shape[0]} assayed cohort patients x {snv.shape[1]} mutated genes")

avail = pd.DataFrame({"class": y_all, "project": project,
                      "expression": patients.isin(expr.index), "SNV": patients.isin(snv.index),
                      "CNV": patients.isin(cnv.index), "methylation": patients.isin(meth.index)}, index=patients)
avail.index.name = "patient_id"
avail.to_csv(os.path.join(OUT, "modality_availability.csv"))
log("patients with each modality, by class:\n" + avail.groupby("class")[["expression", "SNV", "CNV", "methylation"]].sum().assign(n=avail.groupby("class").size()).reindex(SIX).to_string())

# ----------------------------------------------------------------------------- 3. folds
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_of = pd.Series(-1, index=patients)
for k, (_, te) in enumerate(skf.split(np.zeros(len(patients)), y_all.astype(str).values)):
    fold_of.iloc[te] = k


def anova_top(X, y, n):
    """Top-n columns of X by one-way ANOVA F across the classes in y (training patients only)."""
    Xv = X.values.astype(np.float64)
    med = np.nanmedian(Xv, axis=0)
    Xv = np.where(np.isnan(Xv), med, Xv)
    keep = Xv.std(axis=0) > 0
    F = np.full(X.shape[1], -np.inf)
    F[keep] = np.nan_to_num(f_classif(Xv[:, keep], y)[0], nan=-np.inf)
    return list(X.columns[np.argsort(-F)[:n]])


def zscore_block(X, cols, train_ids, fill_median):
    """Scale selected columns with training mean and SD; return frame for all patients having the modality."""
    tr = X.loc[X.index.intersection(train_ids), cols].astype(np.float64)
    med = tr.median(axis=0)
    B = X[cols].astype(np.float64)
    if fill_median:
        tr, B = tr.fillna(med), B.fillna(med)
    mu, sd = tr.mean(axis=0), tr.std(axis=0).replace(0, 1e-6)
    return (B - mu) / sd, pd.DataFrame({"feature": cols, "train_mean": mu.values, "train_sd": sd.values, "train_median": med.values})


summary = []
for k in range(N_FOLDS):
    test_ids = patients[fold_of.values == k]
    rest = patients[fold_of.values != k]
    train_ids, val_ids = train_test_split(np.asarray(rest, dtype=object), test_size=0.125, stratify=y_all.reindex(rest).astype(str).values, random_state=SEED + k)
    train_ids, val_ids = pd.Index(train_ids, dtype=object), pd.Index(val_ids, dtype=object)
    split = pd.Series("train", index=patients)
    split[val_ids], split[test_ids] = "val", "test"
    ytr = y_all.reindex(train_ids)

    # expression
    tr = expr.index.intersection(train_ids)
    e_cols = anova_top(expr.loc[tr], ytr.reindex(tr).values, N_EXPR)
    E, e_stat = zscore_block(expr, e_cols, train_ids, fill_median=True)
    # methylation
    tr = meth.index.intersection(train_ids)
    ok = meth.columns[meth.loc[tr].isna().mean(axis=0) <= 0.20]
    m_cols = anova_top(meth.loc[tr, ok], ytr.reindex(tr).values, N_METH)
    Mx, m_stat = zscore_block(meth, m_cols, train_ids, fill_median=True)
    # SNV: frequency in LGG and GBM projects among training patients
    tr = snv.index.intersection(train_ids)
    fr = pd.DataFrame({p: snv.loc[tr[project.reindex(tr).values == p]].mean(axis=0) for p in ("LGG", "GBM")}).fillna(0.0)
    mean_f, diff_f = fr.mean(axis=1), (fr.LGG - fr.GBM).abs()
    s_cols = list(dict.fromkeys(list(mean_f.sort_values(ascending=False).index[:25]) + list(diff_f.sort_values(ascending=False).index[:25])))
    for gname in mean_f.sort_values(ascending=False).index:
        if len(s_cols) >= N_SNV: break
        if gname not in s_cols: s_cols.append(gname)
    # CNV: weighted alteration score, maximum over the two projects
    tr = cnv.index.intersection(train_ids)
    sc = []
    for p in ("LGG", "GBM"):
        a = cnv.loc[tr[project.reindex(tr).values == p]].abs()
        sc.append((a == 1).mean(axis=0) + 2.0 * (a == 2).mean(axis=0))
    c_cols = list(pd.concat(sc, axis=1).max(axis=1).sort_values(ascending=False).index[:N_CNV])

    # assemble patient-level blocks with placeholders and masks
    blocks, masks = [], []
    for B, cols, pref, suff, placeholder in ((E, e_cols, "EXP_", "", 0.0), (snv, s_cols, "SNV_", "_snv", 2.0),
                                             (cnv, c_cols, "CNV_", "_cnv", 3.0), (Mx, m_cols, "METH_", "", 0.0)):
        names = [f"{pref}{c}{suff}" for c in cols]
        full = B[cols].reindex(patients)
        mk = full.notna().astype(np.int8)
        full = full.fillna(placeholder)
        full.columns, mk.columns = names, names
        blocks.append(full); masks.append(mk)
    feat = pd.concat(blocks, axis=1)
    mask = pd.concat(masks, axis=1)
    assert feat.shape[1] == N_EXPR + N_SNV + N_CNV + N_METH, feat.shape

    table = pd.concat([slides[CLIN].reset_index(drop=True), feat.reindex(slides.patient_id).reset_index(drop=True)], axis=1)
    split_col = pd.Series(slides.patient_id.map(split).values)
    mask_tab = pd.concat([slides[["patient_id", "slide_id"]].reset_index(drop=True), mask.reindex(slides.patient_id).reset_index(drop=True)], axis=1)
    d = os.path.join(OUT, f"fold{k}")
    os.makedirs(d, exist_ok=True)
    table.to_csv(os.path.join(d, "omics_table.csv"), index=False)
    mask_tab.to_csv(os.path.join(d, "omics_mask.csv"), index=False)
    for s in ("train", "val", "test"):
        table[split_col.values == s].to_csv(os.path.join(d, f"{s}_set_slide.csv"), index=False)
    pd.DataFrame({"patient_id": slides.patient_id, "slide_id": slides.slide_id, "split": split_col.values}).to_csv(os.path.join(d, "slide_split_summary.csv"), index=False)
    pd.concat([e_stat.assign(modality="expression"), m_stat.assign(modality="methylation")]).to_csv(os.path.join(d, "scaling_from_training_patients.csv"), index=False)
    with open(os.path.join(d, "selected_features.json"), "w", encoding="utf-8") as f:
        json.dump({"expression": e_cols, "SNV": s_cols, "CNV": c_cols, "methylation": m_cols}, f, ensure_ascii=False)

    assert not (set(train_ids) & set(test_ids)) and not (set(val_ids) & set(test_ids)) and not (set(train_ids) & set(val_ids))
    for s, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        row = {"fold": k, "split": s, "patients": len(ids), "slides": int(slides.patient_id.isin(ids).sum())}
        row.update(y_all.reindex(ids).value_counts().reindex(SIX).fillna(0).astype(int).to_dict())
        row["expression_missing"] = int((~avail.expression.reindex(ids)).sum())
        row["CNV_missing"] = int((~avail.CNV.reindex(ids)).sum())
        row["methylation_missing"] = int((~avail.methylation.reindex(ids)).sum())
        summary.append(row)
    log(f"fold {k}: train {len(train_ids)} / val {len(val_ids)} / test {len(test_ids)} patients | "
        f"CNV non-neutral share in training {float((cnv.loc[tr, c_cols] != 0).mean().mean()):.2f}")

pd.DataFrame(summary).to_csv(os.path.join(OUT, "fold_summary.csv"), index=False)
sel = [json.load(open(os.path.join(OUT, f"fold{k}", "selected_features.json"), encoding="utf-8")) for k in range(N_FOLDS)]
for mod in ("expression", "SNV", "CNV", "methylation"):
    common = set(sel[0][mod]).intersection(*[set(s[mod]) for s in sel[1:]])
    log(f"{mod}: {len(common)} of {len(sel[0][mod])} selected features are shared by all {N_FOLDS} folds")
log("Done. Output folder:", OUT)
