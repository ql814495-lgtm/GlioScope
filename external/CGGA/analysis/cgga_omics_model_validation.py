# -*- coding: utf-8 -*-
"""
cgga_omics_model_validation.py
External validation of the trained omics models (masked VAE + cascaded classifier, five folds) on CGGA.

Inputs given to the models
  expression only          : selected expression features found in CGGA; mutation, copy number and methylation masked
  expression and mutation  : as above plus the selected mutation features from CGGA WEseq_286 (patients with exome data)
No model is retrained. Each of the five fold models predicts every CGGA patient and the five probability
vectors are averaged.

Preprocessing of CGGA expression: log2(FPKM + 1), then z-score of each gene within each sequencing batch
(primary tumours), which places the values on the scale of the training features (z-scores).
A selected feature that CGGA does not provide is masked (value 0, the training mean).

Run:
  python cgga_omics_model_validation.py            (BASE = two folders above external\\CGGA\\analysis)
  or set the environment variable GLIOSCOPE_BASE to the folder that contains glioscope\\ and external\\
"""
import os, io, json, zipfile, warnings
import torch                      # torch first (Windows library order)
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
CGGA = os.path.join(BASE, "external", "CGGA")
DATA = os.path.join(BASE, "glioscope", "dataset_v2")
RUNS = os.path.join(BASE, "glioscope", "runs")
OUT = os.environ.get("CGGA_OUT", os.path.join(CGGA, "analysis"))
MAP = os.environ.get("CGGA_GENE_MAP", os.path.join(OUT, "ensembl_to_symbol_selected_expression_features.csv"))
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB = np.array([0, 0, 0, 1, 2, 2])                      # 0 astrocytoma, 1 glioblastoma, 2 oligodendroglioma
HIER = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (2, 0), 4: (1, 0), 5: (1, 1)}
LATENT = 128
RNG = np.random.default_rng(2026)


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
        h = self.encoder(x)
        return self.fc_mu(h)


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


def load_fold(k):
    feats = list(pd.read_csv(os.path.join(DATA, f"fold{k}", "omics_table.csv"), nrows=0).columns[13:])
    assert len(feats) == 1350
    vae = UnsupervisedVAE(1350, LATENT); vae.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "omics", "vae_model.pth"), map_location="cpu")); vae.eval()
    cas = UnifiedCascadeModel(); cas.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "omics", "best_cascade.pth"), map_location="cpu")); cas.eval()
    sc = pd.read_csv(os.path.join(RUNS, f"fold{k}", "omics", "snv_cnv_scaling.csv")).set_index("feature")
    return feats, vae, cas, sc


def predict(vae, cas, X):
    with torch.no_grad():
        return cas(vae(torch.tensor(X, dtype=torch.float32))).numpy()


def read_zip(name, **kw):
    z = zipfile.ZipFile(os.path.join(CGGA, name))
    inner = [n for n in z.namelist() if not n.startswith("__MACOSX") and n.endswith(".txt")][0]
    return pd.read_csv(io.BytesIO(z.read(inner)), sep="\t", **kw)


def who2021(r):
    if pd.isna(r.grade) or pd.isna(r.idh): return None
    if r.idh == "Mutant":
        if r.codel == "Codel": return {2: "Oligo_G2", 3: "Oligo_G3"}.get(r.grade)
        if r.codel == "Non-codel": return {2: "Astro_G2", 3: "Astro_G3", 4: "Astro_G4"}.get(r.grade)
        return None
    return "GBM_G4" if r.grade == 4 else None


def metrics(y, P):
    pr = P.argmax(1); st = SUB[y]; ag, og = st == 0, st == 2
    m = {"n": len(y), "accuracy": (pr == y).mean(), "balanced_accuracy": balanced_accuracy_score(y, pr),
         "macro_F1": f1_score(y, pr, average="macro", labels=sorted(set(y))), "subtype_accuracy": (SUB[pr] == st).mean(),
         "astro_grade_accuracy": (P[ag][:, :3].argmax(1) == y[ag]).mean() if ag.any() else np.nan,
         "oligo_grade_accuracy": (P[og][:, 4:].argmax(1) + 4 == y[og]).mean() if og.any() else np.nan}
    if len(set(y)) == 6: m["macro_AUC"] = roc_auc_score(y, P / P.sum(1, keepdims=True), multi_class="ovr")
    return m


def boot_ci(y, P, fn, n=2000):
    v = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y)); v.append(fn(y[i], P[i]))
    return np.percentile(v, [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True)
    gmap = pd.read_csv(MAP).drop_duplicates("gene_id").set_index("gene_id").gene_name

    # ---------------- check: the loader reproduces the stored TCGA test predictions of each fold
    for k in range(5):
        feats, vae, cas, sc = load_fold(k)
        tab = pd.read_csv(os.path.join(DATA, f"fold{k}", "omics_table.csv"), low_memory=False).drop_duplicates("patient_id").set_index("patient_id")
        msk = pd.read_csv(os.path.join(DATA, f"fold{k}", "omics_mask.csv")).drop_duplicates("patient_id").set_index("patient_id")
        ref = pd.read_csv(os.path.join(RUNS, f"fold{k}", "omics", "test_predictions.csv")); ref = ref[ref.model == "omics_model"].set_index("patient_id")
        Xr, M = tab.loc[ref.index, feats].values.astype(float), msk.loc[ref.index, feats].values.astype(float)
        X = np.where(M == 1, Xr, 0.0)
        for j, f in enumerate(feats):
            if f in sc.index: X[:, j] = np.where(M[:, j] == 1, (Xr[:, j] - sc.train_mean[f]) / sc.train_sd[f], 0.0)
        d = np.abs(predict(vae, cas, X) - ref[["p_" + c for c in SIX]].values).max()
        print(f"fold {k}: stored TCGA test predictions reproduced, largest difference {d:.2e}")
        assert d < 1e-3

    # ---------------- CGGA expression and labels
    parts = []
    for b in ("693", "325"):
        E = read_zip(f"CGGA.mRNAseq_{b}.RSEM-genes.20200506.txt.zip", index_col=0)
        cl = read_zip(f"CGGA.mRNAseq_{b}_clinical.20200506.txt.zip").set_index("CGGA_ID")
        cl = cl[cl.PRS_type == "Primary"]; ids = [i for i in E.columns if i in cl.index]
        Z = np.log2(E[ids].T.astype(float) + 1); Z = (Z - Z.mean(0)) / Z.std(0).replace(0, 1)
        q = pd.DataFrame({"batch": b, "idh": cl.IDH_mutation_status.reindex(ids), "codel": cl["1p19q_codeletion_status"].reindex(ids),
                          "grade": cl.Grade.reindex(ids).str.replace("WHO ", "").map({"II": 2, "III": 3, "IV": 4}),
                          "age": pd.to_numeric(cl.Age.reindex(ids), errors="coerce"), "OS_days": pd.to_numeric(cl.OS.reindex(ids), errors="coerce"),
                          "dead": pd.to_numeric(cl["Censor (alive=0; dead=1)"].reindex(ids), errors="coerce"),
                          "radiotherapy": pd.to_numeric(cl["Radio_status (treated=1;un-treated=0)"].reindex(ids), errors="coerce"),
                          "chemotherapy": pd.to_numeric(cl["Chemo_status (TMZ treated=1;un-treated=0)"].reindex(ids), errors="coerce")}, index=ids)
        parts.append((q, Z))
    Q = pd.concat([p[0] for p in parts]); Q["cls"] = Q.apply(who2021, axis=1)
    genes = sorted(set(parts[0][1].columns) & set(parts[1][1].columns))
    Zall = pd.concat([p[1][genes] for p in parts])
    mut = read_zip("CGGA.WEseq_286.20200506.txt.zip", index_col=0, low_memory=False)
    mut = mut.notna().groupby(level=0).max().astype(float)                  # gene x sample, 1 = protein-altering mutation reported
    has_wes = Q.index.isin(mut.columns)
    print(f"\nCGGA primary tumours {len(Q)} | with WHO 2021 class {int(Q.cls.notna().sum())} | with exome data {int(has_wes.sum())} | class and exome {int((has_wes & Q.cls.notna()).sum())}")

    # ---------------- predictions of the five fold models
    P_expr, P_mut, cover = [], [], []
    for k in range(5):
        feats, vae, cas, sc = load_fold(k)
        X = np.zeros((len(Q), 1350)); n_e = n_s = 0
        for j, f in enumerate(feats):
            if f.startswith("EXP_"):
                g = gmap.get(f[4:])
                if g in Zall.columns: X[:, j] = Zall[g].values; n_e += 1
        Xm = X.copy()
        for j, f in enumerate(feats):
            if f.startswith("SNV_"):
                g = f[4:].replace("_snv", "")
                v = mut.loc[g].reindex(Q.index).values if g in mut.index else np.where(has_wes, 0.0, np.nan)   # gene with no reported mutation in the cohort
                Xm[:, j] = np.where(np.isnan(v), 0.0, (np.nan_to_num(v) - sc.train_mean[f]) / sc.train_sd[f]); n_s += int(g in mut.index)
        P_expr.append(predict(vae, cas, X)); P_mut.append(predict(vae, cas, Xm)); cover.append((k, n_e, n_s))
        print(f"fold {k} model: expression features found {n_e}/1000, mutation features with a reported mutation {n_s}/50")
    Pe, Pm = np.mean(P_expr, 0), np.mean(P_mut, 0)

    out = Q.copy(); out["has_exome"] = has_wes
    for c, j in zip(SIX, range(6)): out["p_expr_" + c] = Pe[:, j]
    for c, j in zip(SIX, range(6)): out["p_expr_mut_" + c] = np.where(has_wes, Pm[:, j], np.nan)
    out["pred_expr"] = [SIX[i] for i in Pe.argmax(1)]
    out.index.name = "CGGA_ID"; out.to_csv(os.path.join(OUT, "cgga_omics_model_predictions.csv"))

    # ---------------- classification
    lab = Q.cls.notna().values; y = Q.cls[lab].map(SIX.index).values
    rows = []
    def add(name, sel, P):
        yy = Q.cls[sel].map(SIX.index).values; m = metrics(yy, P[sel]); lo, hi = boot_ci(yy, P[sel], lambda a, b: (b.argmax(1) == a).mean())
        m.update(model=name, accuracy_CI_low=lo, accuracy_CI_high=hi); rows.append(m)
    add("omics model, expression (all labelled)", lab, Pe)
    for b in ("693", "325"): add(f"omics model, expression (batch {b})", lab & (Q.batch == b).values, Pe)
    for k in range(5): add(f"omics model, expression (fold {k} model alone)", lab, P_expr[k])
    w = lab & has_wes
    add("omics model, expression (exome subset)", w, Pe)
    add("omics model, expression and mutation (exome subset)", w, Pm)
    R = pd.DataFrame(rows).set_index("model"); R.to_csv(os.path.join(OUT, "cgga_omics_model_metrics.csv"))
    print("\n" + R.drop(columns=["accuracy_CI_low", "accuracy_CI_high"]).to_string(float_format=lambda v: f"{v:.3f}"))
    print("\naccuracy 95%% CI, all labelled: %.3f to %.3f" % (R.accuracy_CI_low.iloc[0], R.accuracy_CI_high.iloc[0]))
    yw = Q.cls[w].map(SIX.index).values; d = []
    for _ in range(2000):
        i = RNG.integers(0, len(yw), len(yw)); d.append((Pm[w][i].argmax(1) == yw[i]).mean() - (Pe[w][i].argmax(1) == yw[i]).mean())
    print("exome subset, accuracy with mutation minus expression only: %.3f (95%% CI %.3f to %.3f)" %
          ((Pm[w].argmax(1) == yw).mean() - (Pe[w].argmax(1) == yw).mean(), *np.percentile(d, [2.5, 97.5])))
    for nm, P, s in (("expression, all labelled", Pe, lab), ("expression and mutation, exome subset", Pm, w)):
        cm = pd.crosstab(Q.cls[s].values, np.array(SIX)[P[s].argmax(1)], rownames=["true"], colnames=["predicted"]).reindex(index=SIX, columns=SIX).fillna(0).astype(int)
        print(f"\nconfusion matrix, {nm}:\n" + cm.to_string())

    # ---------------- prognosis within IDH-mutant grade 2-3 (needs lifelines)
    try:
        from lifelines import CoxPHFitter
        from lifelines.statistics import logrank_test
        from lifelines.utils import concordance_index
    except ImportError:
        print("\nlifelines not installed, survival part skipped"); return
    d = Q.copy(); d["risk"] = 1 - Pe[:, 0] - Pe[:, 4]; d["yr"] = d.OS_days / 365.25
    d = d[d.cls.isin(["Astro_G2", "Astro_G3", "Oligo_G2", "Oligo_G3"])].dropna(subset=["yr", "dead", "age"]); d = d[d.yr > 0]
    d["r"] = (d.risk - d.risk.mean()) / d.risk.std(); d["g3"] = (d.grade == 3).astype(int); d["oligo"] = d.cls.str.startswith("Oligo").astype(int); d["b"] = (d.batch == "693").astype(int)
    f = lambda r: f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f} to {r['exp(coef) upper 95%']:.2f}), P = {r['p']:.2g}"
    uni = CoxPHFitter().fit(d[["yr", "dead", "r", "b"]], "yr", "dead", strata=["b"]).summary.loc["r"]
    adj = CoxPHFitter().fit(d[["yr", "dead", "r", "age", "g3", "oligo", "b"]], "yr", "dead", strata=["b"]).summary.loc["r"]
    hi = d.risk > d.risk.median(); lr = logrank_test(d.yr[hi], d.yr[~hi], d.dead[hi], d.dead[~hi]).p_value
    print(f"\nIDH-mutant grade 2-3, omics model risk score (expression input): n = {len(d)}, deaths = {int(d.dead.sum())}")
    print(f"  C-index risk score {concordance_index(d.yr, -d.risk, d.dead):.3f} | WHO grade {concordance_index(d.yr, -d.g3, d.dead):.3f}")
    print(f"  HR per SD, stratified by batch: {f(uni)}")
    print(f"  HR per SD, adjusted for age, grade and subtype: {f(adj)}")
    t = d.dropna(subset=["radiotherapy", "chemotherapy"])
    adj2 = CoxPHFitter().fit(t[["yr", "dead", "r", "age", "g3", "oligo", "radiotherapy", "chemotherapy", "b"]], "yr", "dead", strata=["b"]).summary.loc["r"]
    print(f"  HR per SD, also adjusted for radiotherapy and chemotherapy (n = {len(t)}, deaths = {int(t.dead.sum())}): {f(adj2)}")
    print(f"  median split log-rank P = {lr:.2g} (deaths {int(d.dead[hi].sum())}/{int(hi.sum())} vs {int(d.dead[~hi].sum())}/{int((~hi).sum())})")
    d[["batch", "cls", "grade", "age", "yr", "dead", "radiotherapy", "chemotherapy", "risk"]].to_csv(os.path.join(OUT, "cgga_omics_model_idhmut_g23_scores.csv"))


if __name__ == "__main__":
    main()
