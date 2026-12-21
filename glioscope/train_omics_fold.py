# -*- coding: utf-8 -*-
"""
train_omics_fold.py
Omics branch for one cross-validation fold.

For each fold it
  1. reads the fold tables written by build_dataset.py (features, masks, split),
  2. trains the masked VAE (1350 -> 512 -> 256 -> 128) on TRAINING patients only,
  3. writes the 128-d omics embedding of every slide in two versions
        observed          : the data the patient really has
        without_expr_meth : expression and methylation hidden (the pattern of patients who lack them)
  4. trains the cascaded omics classifier (subtype -> grade -> joint six classes) on training patients,
     choosing the best epoch on validation patients,
  5. evaluates once on test patients and also fits a logistic-regression reference on the same split.

During training, a patient who has expression and methylation is shown without them with probability
P_DROP, so that "expression missing" cannot serve as a shortcut for the class.

Run one fold (about a minute):
  python <project folder>\\glioscope\\train_omics_fold.py --fold 0
Run all five folds:
  python <project folder>\\glioscope\\train_omics_fold.py
"""
import os, json, argparse, random, time
import torch                       # keep torch first: on Windows it must load its libraries before pandas / pyarrow
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix

BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
DATA = os.environ.get("GLIOSCOPE_DATA", os.path.join(BASE, "glioscope", "dataset_v2"))
RUNS = os.environ.get("GLIOSCOPE_RUNS", os.path.join(BASE, "glioscope", "runs"))
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB_OF = {"Astrocytoma": 0, "Oligodendroglioma": 1, "GBM": 2}
SUB_SHORT = {"Astrocytoma": "Astro", "Oligodendroglioma": "Oligo", "GBM": "GBM"}
HIER = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (2, 0), 4: (1, 0), 5: (1, 1)}  # six-class index -> (subtype, grade index)
LATENT, VAE_EPOCHS, VAE_BS, VAE_LR, BETA = 128, 200, 64, 1e-4, 0.01
P_DROP = 0.3
SEED = 2026
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- models (architecture unchanged)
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
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return self.decoder(z), mu, logvar


class BranchNet(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, out_dim))

    def forward(self, x):
        return self.net(x)


class UnifiedCascadeModel(nn.Module):
    """Six-class probability = P(subtype) x P(grade | subtype)."""
    def __init__(self, sub_net, ast_net, oli_net):
        super().__init__()
        self.sub_net, self.ast_net, self.oli_net = sub_net, ast_net, oli_net

    def forward(self, x):
        sub_p = torch.softmax(self.sub_net(x), dim=1)
        ast_p = torch.softmax(self.ast_net(x), dim=1)
        oli_p = torch.softmax(self.oli_net(x), dim=1)
        cols = []
        for i in range(6):
            s, g = HIER[i]
            cols.append(sub_p[:, 0] * ast_p[:, g] if s == 0 else (sub_p[:, 1] * oli_p[:, g] if s == 1 else sub_p[:, 2]))
        return torch.log(torch.stack(cols, dim=1) + 1e-8)


# ----------------------------------------------------------------------------- one fold
def run_fold(k):
    set_seed(SEED + k)
    d = os.path.join(DATA, f"fold{k}")
    out = os.path.join(RUNS, f"fold{k}", "omics")
    os.makedirs(out, exist_ok=True)
    tab = pd.read_csv(os.path.join(d, "omics_table.csv"), low_memory=False)
    msk = pd.read_csv(os.path.join(d, "omics_mask.csv"))
    spl = pd.read_csv(os.path.join(d, "slide_split_summary.csv"))
    assert (tab.slide_id.values == msk.slide_id.values).all() and (tab.slide_id.values == spl.slide_id.values).all()
    feats = list(tab.columns[13:])
    assert len(feats) == 1350 and list(msk.columns[2:]) == feats
    is_expr = np.array([c.startswith("EXP_") for c in feats])
    is_meth = np.array([c.startswith("METH_") for c in feats])
    is_disc = np.array([c.startswith("SNV_") or c.startswith("CNV_") for c in feats])
    hide = is_expr | is_meth

    # one row per patient (omics values are identical for all slides of a patient)
    first = ~tab.patient_id.duplicated()
    pat = tab.loc[first, "patient_id"].values
    Xraw = tab.loc[first, feats].values.astype(np.float64)
    M = msk.loc[first, feats].values.astype(np.float64)
    split = spl.loc[first, "split"].values
    cls = (tab.loc[first, "subtype"].map(SUB_SHORT) + "_" + tab.loc[first, "grade"].astype(str)).values
    y6 = np.array([SIX.index(c) for c in cls])
    ysub = np.array([HIER[i][0] for i in y6]); ygrd = np.array([HIER[i][1] for i in y6])
    tr, va, te = split == "train", split == "val", split == "test"
    has_em = (M[:, is_expr].mean(1) > 0.5) & (M[:, is_meth].mean(1) > 0.5)
    log(f"\n===== fold {k} | patients train {tr.sum()} / val {va.sum()} / test {te.sum()} | device {DEVICE} =====")
    log(f"patients with expression and methylation: train {int(has_em[tr].sum())}, val {int(has_em[va].sum())}, test {int(has_em[te].sum())}")

    # scaling: expression / methylation were z-scored by build_dataset.py with training statistics;
    # SNV / CNV columns are z-scored here with the observed values of training patients; missing -> 0
    X = np.where(M == 1, Xraw, 0.0)
    scal = []
    for j in np.where(is_disc)[0]:
        v = (M[:, j] == 1) & tr
        mu, sd = (Xraw[v, j].mean(), Xraw[v, j].std()) if v.sum() > 1 else (0.0, 1.0)
        sd = sd if sd > 0 else 1e-6
        X[:, j] = np.where(M[:, j] == 1, (Xraw[:, j] - mu) / sd, 0.0)
        scal.append((feats[j], mu, sd))
    pd.DataFrame(scal, columns=["feature", "train_mean", "train_sd"]).to_csv(os.path.join(out, "snv_cnv_scaling.csv"), index=False)
    Xdrop, Mdrop = X.copy(), M.copy()
    Xdrop[:, hide] = 0.0; Mdrop[:, hide] = 0.0
    Xt, Mt = torch.tensor(X, dtype=torch.float32), torch.tensor(M, dtype=torch.float32)
    hide_t = torch.tensor(hide)

    # ---- masked VAE on training patients
    vae = UnsupervisedVAE(len(feats), LATENT).to(DEVICE)
    opt = torch.optim.Adam(vae.parameters(), lr=VAE_LR)
    idx_tr = np.where(tr)[0]
    for ep in range(VAE_EPOCHS):
        vae.train(); perm = np.random.permutation(idx_tr); tot, nb = 0.0, 0
        for b in range(0, len(perm), VAE_BS):
            ii = perm[b:b + VAE_BS]
            if len(ii) < 2: continue
            x, m = Xt[ii].to(DEVICE), Mt[ii].to(DEVICE)
            x_in = x.clone()
            dropped = torch.rand(len(ii), device=DEVICE) < P_DROP          # hide expression + methylation in the input
            x_in[dropped.nonzero().flatten()[:, None], hide_t.nonzero().flatten()[None, :].to(DEVICE)] = 0.0
            rec, mu, logvar = vae(x_in)
            rec_loss = (F.mse_loss(rec, x, reduction="none") * m).sum() / m.sum().clamp(min=1.0)   # observed values only
            kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec_loss + BETA * kld
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if (ep + 1) % 50 == 0:
            log(f"  VAE epoch {ep + 1:3d} | loss {tot / max(nb, 1):.4f}")
    vae.eval()
    with torch.no_grad():
        E_obs = vae(Xt.to(DEVICE))[1].cpu().numpy()
        E_drop = vae(torch.tensor(Xdrop, dtype=torch.float32).to(DEVICE))[1].cpu().numpy()
    torch.save(vae.state_dict(), os.path.join(out, "vae_model.pth"))
    # per-slide embeddings for the fusion model
    row = pd.Series(np.arange(len(pat)), index=pat).reindex(tab.patient_id).values
    np.savez(os.path.join(out, "omics_embeddings.npz"), slide_id=tab.slide_id.values.astype(str), patient_id=tab.patient_id.values.astype(str),
             split=spl.split.values.astype(str), label6=y6[row], observed=E_obs[row].astype(np.float32),
             without_expr_meth=E_drop[row].astype(np.float32), has_expr_meth=has_em[row])

    # ---- cascaded classifier on the embeddings
    Eo, Ed = torch.tensor(E_obs, dtype=torch.float32), torch.tensor(E_drop, dtype=torch.float32)

    def batches(idx, bs=32):
        perm = np.random.permutation(idx)
        for b in range(0, len(perm), bs):
            ii = perm[b:b + bs]
            use_drop = torch.rand(len(ii)) < P_DROP
            yield torch.where(use_drop[:, None], Ed[ii], Eo[ii]).to(DEVICE), ii

    def predict(model, idx, emb):
        model.eval()
        with torch.no_grad():
            return model(emb[idx].to(DEVICE)).cpu()

    def train_stage(model, name, target, keep, epochs, lr, patience, nll=False):
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        itr, iva = np.where(tr & keep)[0], np.where(va & keep)[0]
        yt = torch.tensor(target, dtype=torch.long)
        best, wait, path = -1.0, 0, os.path.join(out, f"best_{name}.pth")
        for ep in range(epochs):
            model.train()
            for xb, ii in batches(itr):
                if len(ii) < 2: continue
                o = model(xb)
                loss = F.nll_loss(o, yt[ii].to(DEVICE)) if nll else F.cross_entropy(o, yt[ii].to(DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
            acc = (predict(model, iva, Eo).argmax(1) == yt[iva]).float().mean().item() if len(iva) else 0.0
            if acc > best: best, wait = acc, 0; torch.save(model.state_dict(), path)
            else: wait += 1
            if wait >= patience: break
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        log(f"  {name:<12} stopped at epoch {ep + 1:3d} | best validation accuracy {best:.3f} (n={len(iva)})")
        return model

    everyone = np.ones(len(pat), bool)
    sub = train_stage(BranchNet(LATENT, 3).to(DEVICE), "subtype", ysub, everyone, 100, 1e-3, 20)
    ast = train_stage(BranchNet(LATENT, 3).to(DEVICE), "astro_grade", ygrd, ysub == 0, 100, 1e-3, 20)
    oli = train_stage(BranchNet(LATENT, 2).to(DEVICE), "oligo_grade", ygrd, ysub == 1, 100, 1e-3, 20)
    cas = train_stage(UnifiedCascadeModel(sub, ast, oli).to(DEVICE), "cascade", y6, everyone, 150, 2e-4, 30, nll=True)

    # ---- logistic-regression reference on the same split (four omics, missing values as 0)
    lr_model = LogisticRegression(C=0.05, max_iter=3000)
    lr_model.fit(X[tr | va], y6[tr | va])

    # ---- test, once
    ite = np.where(te)[0]
    P_obs = predict(cas, ite, Eo).exp().numpy()
    P_drop = predict(cas, ite, Ed).exp().numpy()
    P_lr = np.zeros((len(ite), 6)); P_lr[:, lr_model.classes_] = lr_model.predict_proba(X[ite])
    rows, res = [], []
    for name, P in (("omics_model", P_obs), ("omics_model_without_expr_meth", P_drop), ("logistic_regression", P_lr)):
        df = pd.DataFrame(P, columns=["p_" + c for c in SIX])
        df.insert(0, "has_expr_meth", has_em[ite]); df.insert(0, "true_class", cls[ite]); df.insert(0, "patient_id", pat[ite])
        df.insert(0, "model", name); df.insert(0, "fold", k)
        df["pred_class"] = [SIX[i] for i in P.argmax(1)]
        rows.append(df)
        for grp, sel in (("all test patients", np.ones(len(ite), bool)), ("with expression", has_em[ite]), ("expression missing", ~has_em[ite])):
            if sel.sum() == 0: continue
            yt_, pr_ = y6[ite][sel], P[sel].argmax(1)
            r = {"fold": k, "model": name, "group": grp, "n": int(sel.sum()), "accuracy": accuracy_score(yt_, pr_),
                 "balanced_accuracy": balanced_accuracy_score(yt_, pr_) if len(set(yt_)) > 1 else np.nan,
                 "macro_F1": f1_score(yt_, pr_, average="macro", labels=sorted(set(yt_)))}
            if grp == "all test patients" and len(set(yt_)) == 6:
                r["macro_AUC"] = roc_auc_score(yt_, P[sel] / P[sel].sum(1, keepdims=True), multi_class="ovr", average="macro")
            res.append(r)
    pd.concat(rows).to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(out, "test_metrics.csv"), index=False)
    log("\n  test results, fold %d (patient level):" % k)
    log(res.drop(columns="fold").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    cm = pd.DataFrame(confusion_matrix(y6[ite], P_obs.argmax(1), labels=range(6)), index=["true " + c for c in SIX], columns=SIX)
    log("\n  confusion matrix, omics model:\n" + cm.to_string())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=-1, help="0-4; omit to run all five folds")
    a = ap.parse_args()
    folds = range(5) if a.fold < 0 else [a.fold]
    allres = pd.concat([run_fold(k) for k in folds])
    if len(folds) > 1:
        allres.to_csv(os.path.join(RUNS, "omics_test_metrics_all_folds.csv"), index=False)
        s = allres.groupby(["model", "group"]).agg(folds=("fold", "nunique"), patients=("n", "sum"), accuracy_mean=("accuracy", "mean"),
                                                   accuracy_sd=("accuracy", "std"), macro_F1_mean=("macro_F1", "mean"), macro_AUC_mean=("macro_AUC", "mean"))
        log("\n===== five folds, mean over folds =====\n" + s.to_string(float_format=lambda v: f"{v:.3f}"))
    log(f"\nDone in {time.time() - T0:.0f}s. Output folder: {RUNS}")
