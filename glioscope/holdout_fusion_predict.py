# -*- coding: utf-8 -*-
"""
holdout_fusion_predict.py
Hold-out test of the image model, the fusion model and the hierarchical combination (no training).

Needs, all already produced:
  external\\TCGA_holdout\\patch_cache\\full\\<slide>.npy        CONCH features of the hold-out slides (extract_conch_features.py)
  glioscope\\runs\\fold{k}\\fusion\\best_final.pth, image\\best_final.pth   the five cross-validation models of each kind
  glioscope\\runs\\fold{k}\\omics\\holdout_omics_embeddings.npz   omics embeddings of the hold-out patients (holdout_omics_predict.py)
  external\\TCGA_holdout\\analysis\\holdout_omics_predictions.csv

For every slide and every round it predicts with
  image model                         slide alone
  fusion model, observed omics        the omics data of the patient
  fusion model, expression and methylation hidden
  fusion model, image only input      omics token set to zero
Slide probabilities are averaged per patient, then over the five rounds.
Hierarchical combination = subtype probability of the omics model x grade probability of the image model within the subtype.

Run (GPU, well under an hour; can be stopped and restarted, finished rounds are kept):
  python <project folder>\\glioscope\\holdout_fusion_predict.py
"""
import os, sys, time, importlib.util
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(HERE))
RUNS = os.environ.get("GLIOSCOPE_RUNS", os.path.join(BASE, "glioscope", "runs"))
HOLD = os.path.join(BASE, "external", "TCGA_holdout")
FULL, POOL = os.path.join(HOLD, "patch_cache", "full"), os.path.join(HOLD, "patch_cache", "pool16384")
OUT = os.environ.get("HOLDOUT_OUT", os.path.join(HOLD, "analysis"))
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
PC = ["p_" + c for c in SIX]
SUB = np.array([0, 0, 0, 1, 2, 2])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"
RNG = np.random.default_rng(2026)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def hier(Ps, Pg):
    """Subtype probability from Ps, grade probability within the subtype from Pg."""
    out = np.zeros_like(Ps)
    for idx in ([0, 1, 2], [3], [4, 5]):
        out[:, idx] = Ps[:, idx].sum(1, keepdims=True) * Pg[:, idx] / np.clip(Pg[:, idx].sum(1, keepdims=True), 1e-9, None)
    return out


def metrics(y, P):
    pr = P.argmax(1); st = SUB[y]; ag, og = st == 0, st == 2
    return {"n": len(y), "accuracy": (pr == y).mean(), "balanced_accuracy": balanced_accuracy_score(y, pr), "macro_F1": f1_score(y, pr, average="macro"),
            "macro_AUC": roc_auc_score(y, P / P.sum(1, keepdims=True), multi_class="ovr"), "subtype_accuracy": (SUB[pr] == st).mean(),
            "astro_grade_accuracy": (P[ag][:, :3].argmax(1) == y[ag]).mean(), "oligo_grade_accuracy": (P[og][:, 4:].argmax(1) + 4 == y[og]).mean()}


def main():
    os.makedirs(OUT, exist_ok=True)
    spec = importlib.util.spec_from_file_location("tff", os.path.join(HERE, "train_fusion_fold.py")); tff = importlib.util.module_from_spec(spec); spec.loader.exec_module(tff)
    hold = pd.read_csv(os.path.join(HOLD, "TCGA_holdout_246_patients.csv")).set_index("patient_id")
    slides = sorted(f[:-4] for f in os.listdir(FULL) if f.endswith(".npy") and not f.endswith("_idx.npy"))
    S = pd.DataFrame({"slide": slides}); S["patient_id"] = S.slide.str[:12]; S = S[S.patient_id.isin(hold.index)].reset_index(drop=True)
    missing = sorted(set(hold.index) - set(S.patient_id))
    log(f"device {DEVICE} | hold-out patients {len(hold)} | slides with features {len(S)} | patients with at least one slide {S.patient_id.nunique()}")
    if missing:
        log(f"patients without slide features ({len(missing)}): {missing[:10]}{' ...' if len(missing) > 10 else ''}")

    per_fold = []
    for k in range(5):
        f_out = os.path.join(OUT, f"holdout_slide_predictions_round{k}.csv")
        if os.path.exists(f_out):
            d = pd.read_csv(f_out)
            if set(S.slide) <= set(d.slide):
                per_fold.append(d[d.slide.isin(S.slide)]); log(f"round {k}: already done, loaded"); continue
        z = np.load(os.path.join(RUNS, f"fold{k}", "omics", "holdout_omics_embeddings.npz"), allow_pickle=False)
        row = pd.Series(np.arange(len(z["patient_id"])), index=z["patient_id"].astype(str))
        E_obs, E_hid = torch.tensor(z["observed"]), torch.tensor(z["without_expr_meth"])
        fus = tff.DeepMultimodalModel(use_omics=True).to(DEVICE); fus.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "fusion", "best_final.pth"), map_location=DEVICE)); fus.eval()
        img = tff.DeepMultimodalModel(use_omics=False).to(DEVICE); img.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "image", "best_final.pth"), map_location=DEVICE)); img.eval()
        rows, n_pool = [], 0
        for n, (slide, pid) in enumerate(zip(S.slide, S.patient_id), 1):
            i = row[pid]
            conds = (("image_model", img, torch.zeros(128)), ("fusion_observed", fus, E_obs[i]), ("fusion_without_expr_meth", fus, E_hid[i]), ("fusion_image_only", fus, torch.zeros(128)))
            for src in (FULL, POOL):
                try:
                    x = torch.from_numpy(np.load(os.path.join(src, slide + ".npy"))).to(DEVICE)
                    x = (x.half() if AMP else x.float()).unsqueeze(0)
                    res = []
                    for cname, model, om in conds:
                        with torch.no_grad(), torch.autocast(DEVICE, enabled=AMP):
                            o = model(x, om.unsqueeze(0).to(DEVICE))
                        p = o["final_logits"].float().exp().squeeze(0).cpu().numpy(); res.append([k, slide, pid, cname, x.shape[1]] + list(p / p.sum()))
                    rows += res
                    break
                except Exception as e:                       # a very large slide that does not fit in GPU memory: use its pool of up to 16,384 patches
                    if "out of memory" not in str(e).lower() or src == POOL:
                        raise
                    x = None; torch.cuda.empty_cache(); n_pool += 1
            if n % 50 == 0 or n == len(S):
                log(f"round {k}: {n}/{len(S)} slides")
        d = pd.DataFrame(rows, columns=["round", "slide", "patient_id", "input", "n_patches"] + PC); d.to_csv(f_out, index=False); per_fold.append(d)
        if n_pool:
            log(f"round {k}: slides tested on their cached pool because all patches did not fit in GPU memory: {n_pool}")
        del fus, img
        if DEVICE == "cuda": torch.cuda.empty_cache()

    A = pd.concat(per_fold)
    pat = A.groupby(["input", "round", "patient_id"])[PC].mean().groupby(["input", "patient_id"]).mean()        # slides -> patient, then the five rounds
    pats = [p for p in hold.index if p in set(S.patient_id)]
    y = hold.WHO2021_class.reindex(pats).map(SIX.index).values
    om = pd.read_csv(os.path.join(OUT, "holdout_omics_predictions.csv"), index_col=0).reindex(pats)
    P = {"Omics model": om[["p_omics_" + c for c in SIX]].values, "Logistic regression": om[["p_lr_" + c for c in SIX]].values,
         "Image model": pat.loc["image_model"].reindex(pats).values, "Cross-attention fusion": pat.loc["fusion_observed"].reindex(pats).values,
         "Fusion, expression and methylation hidden": pat.loc["fusion_without_expr_meth"].reindex(pats).values, "Fusion, image only input": pat.loc["fusion_image_only"].reindex(pats).values}
    P["Hierarchical combination"] = hier(P["Omics model"], P["Image model"])
    P["Subtype LR + grade image"] = hier(P["Logistic regression"], P["Image model"])
    P["Subtype omics + grade fusion"] = hier(P["Omics model"], P["Cross-attention fusion"])
    res, out = [], pd.DataFrame({"true_class": hold.WHO2021_class.reindex(pats)}, index=pats)
    boot = [RNG.integers(0, len(y), len(y)) for _ in range(2000)]
    for name, p in P.items():
        m = metrics(y, p); b = np.array([(p[i].argmax(1) == y[i]).mean() for i in boot])
        m.update(model=name, accuracy_CI_low=np.percentile(b, 2.5), accuracy_CI_high=np.percentile(b, 97.5)); res.append(m)
        tag = name.lower().replace(",", "").replace("+", "").replace("-", "_").replace("  ", " ").replace(" ", "_")
        for j, c in enumerate(SIX): out[f"p_{tag}_{c}"] = p[:, j]
    R = pd.DataFrame(res).set_index("model")
    R.to_csv(os.path.join(OUT, "holdout_all_models_metrics.csv")); out.index.name = "patient_id"; out.to_csv(os.path.join(OUT, "holdout_all_models_predictions.csv"))
    pd.set_option("display.width", 250)
    log(f"\nhold-out results, {len(pats)} patients (mean probability of the five rounds):\n" + R.to_string(float_format=lambda v: f"{v:.3f}"))
    log("\naccuracy differences on the same patients (2,000 bootstrap resamples):")
    for a, b_ in (("Hierarchical combination", "Cross-attention fusion"), ("Hierarchical combination", "Omics model"), ("Hierarchical combination", "Logistic regression"),
                  ("Hierarchical combination", "Image model"), ("Cross-attention fusion", "Image model"), ("Cross-attention fusion", "Omics model")):
        d = np.array([(P[a][i].argmax(1) == y[i]).mean() - (P[b_][i].argmax(1) == y[i]).mean() for i in boot])
        log(f"  {a} minus {b_}: {(P[a].argmax(1) == y).mean() - (P[b_].argmax(1) == y).mean():+.3f} (95% CI {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")
    for name in ("Image model", "Cross-attention fusion", "Hierarchical combination"):
        cm = pd.crosstab(np.array(SIX)[y], np.array(SIX)[P[name].argmax(1)], rownames=["true"], colnames=["predicted"]).reindex(index=SIX, columns=SIX).fillna(0).astype(int)
        log(f"\nconfusion matrix, {name}:\n" + cm.to_string())
    log(f"\nDone. Output folder: {OUT}")


if __name__ == "__main__":
    main()
