# -*- coding: utf-8 -*-
"""
holdout_ablation_predict.py
Hold-out test of the fusion-ablation variants (no training).

For every variant, the five models of the cross-validation folds are applied to all hold-out slides with the
omics embedding of the patient, on the CPU with all patches of a slide. The probabilities are averaged over the
slides of a patient and over the five models, as for GlioScope-F.

Needs, all already produced:
  external\\TCGA_holdout\\patch_cache\\full\\<slide>.npy
  glioscope\\runs\\fold{k}\\ablation_<variant>\\best_final.pth
  glioscope\\runs\\fold{k}\\omics\\holdout_omics_embeddings.npz

Output: external\\TCGA_holdout\\analysis\\ablation\\
  holdout_ablation_slide_predictions_round{k}.csv     one file per fold, all variants
  holdout_ablation_patient_predictions.csv            mean over slides and folds
  holdout_ablation_accuracy.csv

Run (a fold that is already saved is skipped, so the script can be started again):
  python <project folder>\\glioscope\\holdout_ablation_predict.py
"""
import os, time, argparse, importlib.util
import torch
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(HERE))
RUNS = os.path.join(BASE, "glioscope", "runs")
HOLD = os.path.join(BASE, "external", "TCGA_holdout")
FULL = os.path.join(HOLD, "patch_cache", "full")
OUT = os.path.join(HOLD, "analysis", "ablation")
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB = np.array([0, 0, 0, 1, 2, 2])
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["concat", "o2i_only", "i2o_only", "layers1"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    spec = importlib.util.spec_from_file_location("abl", os.path.join(HERE, "train_fusion_ablation.py")); abl = importlib.util.module_from_spec(spec); spec.loader.exec_module(abl)
    hold = pd.read_csv(os.path.join(HOLD, "TCGA_holdout_246_patients.csv")).set_index("patient_id")
    slides = sorted(f[:-4] for f in os.listdir(FULL) if f.endswith(".npy") and not f.endswith("_idx.npy"))
    S = pd.DataFrame({"slide": slides}); S["patient_id"] = S.slide.str[:12]; S = S[S.patient_id.isin(hold.index)].reset_index(drop=True)
    log(f"CPU | hold-out slides {len(S)} | patients {S.patient_id.nunique()} | variants {a.variants} | folds {a.folds}")

    for k in a.folds:
        f_out = os.path.join(OUT, f"holdout_ablation_slide_predictions_round{k}.csv")
        if os.path.exists(f_out):
            log(f"round {k}: already saved, skipped"); continue
        z = np.load(os.path.join(RUNS, f"fold{k}", "omics", "holdout_omics_embeddings.npz"), allow_pickle=False)
        row = pd.Series(np.arange(len(z["patient_id"])), index=z["patient_id"].astype(str)); E = torch.tensor(z["observed"]).float()
        models = {}
        for v in a.variants:
            m = abl.DeepMultimodalModel(use_omics=True, **abl.VARIANTS[v]); m.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "ablation_" + v, "best_final.pth"), map_location="cpu")); m.eval(); models[v] = m
        rows = []
        for n, (slide, pid) in enumerate(zip(S.slide, S.patient_id), 1):
            x = torch.from_numpy(np.load(os.path.join(FULL, slide + ".npy"))).float().unsqueeze(0); om = E[row[pid]].unsqueeze(0)
            for v, m in models.items():
                with torch.no_grad():
                    p = m(x, om)["final_logits"].float().exp().squeeze(0).numpy()
                rows.append([k, v, pid, slide, hold.WHO2021_class[pid], x.shape[1]] + list(p / p.sum()))
            del x
            if n % 25 == 0 or n == len(S):
                log(f"round {k}: {n}/{len(S)} slides")
        pd.DataFrame(rows, columns=["fold", "variant", "patient_id", "slide", "true_class", "n_patches"] + ["p_" + c for c in SIX]).to_csv(f_out, index=False)
        log(f"round {k}: saved {f_out}")
        del models

    files = [os.path.join(OUT, f"holdout_ablation_slide_predictions_round{k}.csv") for k in range(5)]
    if not all(os.path.exists(f) for f in files):
        log("not all five rounds are saved yet; the summary is written when they are"); return
    D = pd.concat([pd.read_csv(f) for f in files]); PC = ["p_" + c for c in SIX]
    per_fold = D.groupby(["variant", "fold", "patient_id"]).agg({**{c: "mean" for c in PC}, "true_class": "first"}).reset_index()
    pat = per_fold.groupby(["variant", "patient_id"]).agg({**{c: "mean" for c in PC}, "true_class": "first"}).reset_index()
    pat.to_csv(os.path.join(OUT, "holdout_ablation_patient_predictions.csv"), index=False)
    res = []
    for v, g in pat.groupby("variant"):
        y = g.true_class.map(SIX.index).values; P = g[PC].values; pr = P.argmax(1); ag, og = SUB[y] == 0, SUB[y] == 2
        res.append({"variant": v, "patients": len(g), "six_class_accuracy": (pr == y).mean(), "subtype_accuracy": (SUB[pr] == SUB[y]).mean(),
                    "astro_grade_accuracy": (P[ag][:, :3].argmax(1) == y[ag]).mean(), "oligo_grade_accuracy": (P[og][:, 4:].argmax(1) + 4 == y[og]).mean()})
    res = pd.DataFrame(res); res.to_csv(os.path.join(OUT, "holdout_ablation_accuracy.csv"), index=False)
    log("\nhold-out accuracy of the variants, mean probability of five models (patient level):\n" + res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    log(f"Done. Output folder: {OUT}")


if __name__ == "__main__":
    main()
