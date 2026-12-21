# -*- coding: utf-8 -*-
"""
omics_attribution.py
Gradient x Input attribution of the omics-based model (masked VAE encoder + cascaded classifier), five folds.

For every test patient of a round whose prediction for the task is correct, the attribution of feature j is
|x_j * d(logit of the true class)/d(x_j)|, with x the standardized input. Features of a missing data type are 0
and therefore receive 0. Scores are averaged over patients, pooling the test patients of the five rounds;
a feature enters the average in the rounds in which it was selected.

Tasks: subtype (3 classes, all patients), astrocytoma grade (3 classes), oligodendroglioma grade (2 classes).
Run:  python omics_attribution.py     (CPU, under a minute)
"""
import os, json
import torch, torch.nn as nn
import numpy as np, pandas as pd
BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, RUNS = os.path.join(BASE, "glioscope", "dataset_v2"), os.path.join(BASE, "glioscope", "runs")
OUT = os.environ.get("ATTR_OUT", os.path.join(RUNS, "summary", "attribution_omics"))
MAP = os.environ.get("GENE_MAP", os.path.join(BASE, "external", "CGGA", "analysis", "ensembl_to_symbol_selected_expression_features.csv"))
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB_SHORT = {"Astrocytoma": "Astro", "Oligodendroglioma": "Oligo", "GBM": "GBM"}
HIER = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (2, 0), 4: (1, 0), 5: (1, 1)}      # six-class -> (subtype index in sub_net: 0 Astro, 1 Oligo, 2 GBM; grade index)
SUBNAME = {0: "Astrocytoma", 1: "Oligodendroglioma", 2: "Glioblastoma"}
LATENT = 128


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(1350, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU())
        self.fc_mu = nn.Linear(256, LATENT); self.fc_logvar = nn.Linear(256, LATENT)
        self.decoder = nn.Sequential(nn.Linear(LATENT, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 1350))

    def forward(self, x):
        return self.fc_mu(self.encoder(x))


class Branch(nn.Module):
    def __init__(self, o):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LATENT, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, o))

    def forward(self, x):
        return self.net(x)


class Cascade(nn.Module):
    def __init__(self):
        super().__init__()
        self.sub_net, self.ast_net, self.oli_net = Branch(3), Branch(3), Branch(2)


def modality(f):
    return {"EXP": "Expression", "SNV": "SNV", "CNV": "CNV", "METH": "Methylation"}[f.split("_")[0]]


def main():
    os.makedirs(OUT, exist_ok=True)
    gmap = pd.read_csv(MAP).drop_duplicates("gene_id").set_index("gene_id").gene_name if os.path.exists(MAP) else pd.Series(dtype=str)
    rec, share = [], []
    for k in range(5):
        d = os.path.join(DATA, f"fold{k}")
        tab = pd.read_csv(os.path.join(d, "omics_table.csv"), low_memory=False); msk = pd.read_csv(os.path.join(d, "omics_mask.csv")); spl = pd.read_csv(os.path.join(d, "slide_split_summary.csv"))
        first = ~tab.patient_id.duplicated(); feats = list(tab.columns[13:])
        te = (spl.split[first] == "test").values
        R, M = tab.loc[first, feats].values.astype(float)[te], msk.loc[first, feats].values.astype(float)[te]
        y6 = np.array([SIX.index(a + "_" + str(b)) for a, b in zip(tab.subtype[first].map(SUB_SHORT), tab.grade[first])])[te]
        sc = pd.read_csv(os.path.join(RUNS, f"fold{k}", "omics", "snv_cnv_scaling.csv")).set_index("feature")
        X = np.where(M == 1, R, 0.0)
        for j, f in enumerate(feats):
            if f in sc.index: X[:, j] = np.where(M[:, j] == 1, (R[:, j] - sc.train_mean[f]) / sc.train_sd[f], 0.0)
        vae, cas = VAE(), Cascade()
        vae.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "omics", "vae_model.pth"), map_location="cpu")); vae.eval()
        cas.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "omics", "best_cascade.pth"), map_location="cpu")); cas.eval()
        ysub = np.array([HIER[i][0] for i in y6]); ygrd = np.array([HIER[i][1] for i in y6])
        mods = np.array([modality(f) for f in feats])
        for task, net, tgt, keep, names in (("Subtype", cas.sub_net, ysub, np.ones(len(y6), bool), SUBNAME),
                                            ("Astrocytoma grade", cas.ast_net, ygrd, ysub == 0, {0: "Grade 2", 1: "Grade 3", 2: "Grade 4"}),
                                            ("Oligodendroglioma grade", cas.oli_net, ygrd, ysub == 1, {0: "Grade 2", 1: "Grade 3"})):
            x = torch.tensor(X[keep], dtype=torch.float32, requires_grad=True); t = torch.tensor(tgt[keep])
            logit = net(vae(x)); correct = (logit.argmax(1) == t).numpy()
            logit.gather(1, t[:, None]).sum().backward()
            S = (x * x.grad).abs().detach().numpy()[correct]; tc = t.numpy()[correct]
            for c in np.unique(tc):
                s = S[tc == c]
                for j, f in enumerate(feats): rec.append((task, names[int(c)], f, k, s[:, j].sum(), len(s)))
                tot = s.sum(1, keepdims=True); tot[tot == 0] = 1
                for mname in ("Expression", "SNV", "CNV", "Methylation"):
                    share.append((task, names[int(c)], k, mname, (s[:, mods == mname].sum(1) / tot[:, 0]).sum(), len(s), int((mods == mname).sum())))
    A = pd.DataFrame(rec, columns=["task", "class", "feature", "fold", "sum_score", "n"])
    g = A.groupby(["task", "class", "feature"]).agg(sum_score=("sum_score", "sum"), n_patients=("n", "sum"), n_folds=("fold", "nunique")).reset_index()
    g["mean_score"] = g.sum_score / g.n_patients; g["modality"] = g.feature.map(modality)
    core = g.feature.str.replace(r"^(EXP|SNV|CNV|METH)_", "", regex=True).str.replace(r"_(snv|cnv)$", "", regex=True)
    g["name"] = [gmap.get(c, c) if m == "Expression" else c for c, m in zip(core, g.modality)]
    allc = A.groupby(["task", "feature"]).agg(sum_score=("sum_score", "sum"), n_patients=("n", "sum"), n_folds=("fold", "nunique")).reset_index()
    allc["mean_score"] = allc.sum_score / allc.n_patients; allc["class"] = "All classes"; allc["modality"] = allc.feature.map(modality)
    core = allc.feature.str.replace(r"^(EXP|SNV|CNV|METH)_", "", regex=True).str.replace(r"_(snv|cnv)$", "", regex=True)
    allc["name"] = [gmap.get(c, c) if m == "Expression" else c for c, m in zip(core, allc.modality)]
    full = pd.concat([allc, g])[["task", "class", "modality", "name", "feature", "mean_score", "n_patients", "n_folds"]].sort_values(["task", "class", "mean_score"], ascending=[True, True, False])
    full.to_csv(os.path.join(OUT, "omics_attribution_by_feature.csv"), index=False)
    Sh = pd.DataFrame(share, columns=["task", "class", "fold", "modality", "sum_share", "n", "n_features"])
    sh = Sh.groupby(["task", "class", "modality"]).agg(sum_share=("sum_share", "sum"), n=("n", "sum"), n_features=("n_features", "first")).reset_index()
    sh["share_of_attribution"] = sh.sum_share / sh.n; sh["share_of_features"] = sh.n_features / 1350
    sh.drop(columns="sum_share").to_csv(os.path.join(OUT, "omics_attribution_modality_share.csv"), index=False)
    pd.set_option("display.width", 220)
    print("correctly predicted test patients per task and class:\n", sh[sh.modality == "SNV"][["task", "class", "n"]].to_string(index=False))
    print("\nshare of total attribution by data type (share of the 1,350 features: expression 0.741, SNV 0.037, CNV 0.074, methylation 0.148)")
    print(sh.pivot_table(index=["task", "class"], columns="modality", values="share_of_attribution")[["Expression", "SNV", "CNV", "Methylation"]].round(3).to_string())
    for task in ("Subtype", "Astrocytoma grade", "Oligodendroglioma grade"):
        a = allc[(allc.task == task) & (allc.n_folds >= 4)].sort_values("mean_score", ascending=False)
        print(f"\n{task}, highest mean attribution among features selected in at least four rounds:")
        for mname in ("Expression", "SNV", "CNV", "Methylation"):
            print(f"  {mname:<12}", ", ".join(a[a.modality == mname].name.head(10)))
        print("  overall top 15:", ", ".join(f"{n} ({m[:4]})" for n, m in zip(a.name.head(15), a.modality.head(15))))


if __name__ == "__main__":
    main()
