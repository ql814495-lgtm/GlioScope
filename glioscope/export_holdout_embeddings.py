# -*- coding: utf-8 -*-
"""
export_holdout_embeddings.py
Slide-level representations of the hold-out slides from GlioScope-I and GlioScope-F (no training).

For every hold-out slide the vector that enters the classification heads is saved (1,024 values:
the attention-pooled patch stream, 512, followed by the omics token after fusion, 512).
  GlioScope-I   image model, omics input set to zero
  GlioScope-F   fusion model with the omics embedding of the patient
The class probabilities of the same forward pass are saved as a check against the earlier hold-out test.

Needs, all already produced:
  external\\TCGA_holdout\\patch_cache\\full\\<slide>.npy
  glioscope\\runs\\fold{k}\\image\\best_final.pth, fusion\\best_final.pth
  glioscope\\runs\\fold{k}\\omics\\holdout_omics_embeddings.npz

Output: external\\TCGA_holdout\\analysis\\embeddings\\holdout_slide_embeddings_round{k}.npz

Run (CPU by default; a round that is already saved is skipped):
  python <project folder>\\glioscope\\export_holdout_embeddings.py
Options: --folds 0 1 2 3 4   (default: 0)      --device cuda   (default: cpu)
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
OUT = os.path.join(HOLD, "analysis", "embeddings")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = ap.parse_args()
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    spec = importlib.util.spec_from_file_location("tff", os.path.join(HERE, "train_fusion_fold.py")); tff = importlib.util.module_from_spec(spec); spec.loader.exec_module(tff)
    hold = pd.read_csv(os.path.join(HOLD, "TCGA_holdout_246_patients.csv")).set_index("patient_id")
    slides = sorted(f[:-4] for f in os.listdir(FULL) if f.endswith(".npy") and not f.endswith("_idx.npy"))
    S = pd.DataFrame({"slide": slides}); S["patient_id"] = S.slide.str[:12]; S = S[S.patient_id.isin(hold.index)].reset_index(drop=True)
    log(f"device {dev} | hold-out slides with features {len(S)} | patients {S.patient_id.nunique()} | rounds {a.folds}")

    for k in a.folds:
        f_out = os.path.join(OUT, f"holdout_slide_embeddings_round{k}.npz")
        if os.path.exists(f_out):
            log(f"round {k}: already saved, skipped"); continue
        z = np.load(os.path.join(RUNS, f"fold{k}", "omics", "holdout_omics_embeddings.npz"), allow_pickle=False)
        row = pd.Series(np.arange(len(z["patient_id"])), index=z["patient_id"].astype(str)); E = torch.tensor(z["observed"]).float()
        models = {}
        for name, sub, use in (("image", "image", False), ("fusion", "fusion", True)):
            m = tff.DeepMultimodalModel(use_omics=use).to(dev); m.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", sub, "best_final.pth"), map_location=dev)); m.eval()
            store = {}
            m.heads.register_forward_pre_hook(lambda mod, inp, store=store: store.__setitem__("x", inp[0].detach().float().cpu().numpy()[0]))
            models[name] = (m, store)
        emb = {"image": [], "fusion": []}; prob = {"image": [], "fusion": []}; npatch = []
        for n, (slide, pid) in enumerate(zip(S.slide, S.patient_id), 1):
            x = torch.from_numpy(np.load(os.path.join(FULL, slide + ".npy"))).float().unsqueeze(0).to(dev); npatch.append(x.shape[1])
            for name, (m, store) in models.items():
                om = (E[row[pid]] if name == "fusion" else torch.zeros(128)).unsqueeze(0).to(dev)
                with torch.no_grad():
                    o = m(x, om)
                p = o["final_logits"].float().exp().squeeze(0).cpu().numpy()
                emb[name].append(store["x"].copy()); prob[name].append(p / p.sum())
            del x
            if n % 25 == 0 or n == len(S):
                log(f"round {k}: {n}/{len(S)} slides")
        np.savez_compressed(f_out, slide=S.slide.values.astype(str), patient_id=S.patient_id.values.astype(str), n_patches=np.array(npatch),
                            image_embedding=np.stack(emb["image"]).astype(np.float32), fusion_embedding=np.stack(emb["fusion"]).astype(np.float32),
                            image_prob=np.stack(prob["image"]).astype(np.float32), fusion_prob=np.stack(prob["fusion"]).astype(np.float32),
                            true_class=hold.WHO2021_class.reindex(S.patient_id).values.astype(str))
        log(f"round {k}: saved {f_out}")
        del models
    log(f"Done. Output folder: {OUT}")


if __name__ == "__main__":
    main()
