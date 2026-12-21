"""
Export the attention weight of every patch for the test slides of each cross-validation fold.

For GlioScope-I (image model) and GlioScope-F (cross-attention fusion model) the script loads the final
checkpoint of the fold, runs every test slide with all of its patches and saves the attention-pooling
weight of each patch, in the patch order of the feature file. Patch coordinates are in the .h5 feature
files in the same order, so the weights can be drawn on the slide afterwards.

Everything runs on the CPU, so it does not use GPU memory. A slide that is already exported is skipped,
so the command can be repeated after an interruption.

Run from <project folder>\\glioscope :
    python export_attention.py

Output: runs\\attention\\image\\<slide>.npy, runs\\attention\\fusion\\<slide>.npy (float32, one weight per patch)
        runs\\attention\\attention_summary.csv (one row per slide and model)
"""
import os, time
import torch
import numpy as np
import pandas as pd
import train_fusion_fold as T          # model definition and folder settings of the training script

OUT = os.path.join(T.RUNS, "attention")
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def run_slide(model, x, om):
    """Forward pass that also returns the attention-pooling weights (same steps as DeepMultimodalModel.forward in eval mode)."""
    with torch.no_grad():
        if not model.use_omics:
            om = torch.zeros_like(om)
        o_emb = model.omics_proj(om).unsqueeze(1)
        i_emb = model.img_norm(x)
        for layer in model.fusion_layers:
            i_emb, o_emb = layer(i_emb, o_emb)
        A = torch.softmax(model.pool(i_emb).float() / 0.5, dim=1)
        i_global = torch.sum(i_emb.float() * A, dim=1)
        out = model.heads(torch.cat([i_global, o_emb.squeeze(1).float()], dim=1))
        p = out["final_logits"].float().exp().squeeze(0).numpy()
    return A.squeeze(0).squeeze(-1).numpy().astype(np.float32), p / p.sum()


def main():
    rows = []
    for mode in ("image", "fusion"):
        os.makedirs(os.path.join(OUT, mode), exist_ok=True)
    for k in range(5):
        z = np.load(os.path.join(T.RUNS, f"fold{k}", "omics", "omics_embeddings.npz"), allow_pickle=False)
        meta = pd.DataFrame({"slide_id": z["slide_id"], "patient_id": z["patient_id"], "split": z["split"], "y": z["label6"]})
        meta["short"] = meta.slide_id.map(T.short)
        E = torch.tensor(z["observed"]).float()
        test = [i for i in meta.index[meta.split == "test"] if os.path.exists(os.path.join(T.FULL_DIR, meta.short[i] + ".npy"))]
        for mode in ("image", "fusion"):
            ck = os.path.join(T.RUNS, f"fold{k}", mode, "best_final.pth")
            model = T.DeepMultimodalModel(use_omics=(mode == "fusion"))
            model.load_state_dict(torch.load(ck, map_location="cpu")); model.float().eval()
            ref = pd.read_csv(os.path.join(T.RUNS, f"fold{k}", mode, "test_predictions_per_slide.csv"))
            ref = ref[ref.input == ("observed" if mode == "fusion" else "image_only")].set_index("slide_id")
            worst = 0.0
            log(f"===== fold {k} | {mode} | {len(test)} test slides =====")
            for n, i in enumerate(test, 1):
                f = os.path.join(OUT, mode, meta.short[i] + ".npy")
                x = None
                if os.path.exists(f):
                    A = np.load(f); p = None
                else:
                    x = torch.from_numpy(np.load(os.path.join(T.FULL_DIR, meta.short[i] + ".npy"))).float().unsqueeze(0)
                    A, p = run_slide(model, x, E[i].unsqueeze(0))
                    tmp = f + ".tmp"
                    with open(tmp, "wb") as fh:
                        np.save(fh, A)
                    os.replace(tmp, f)
                    if meta.slide_id[i] in ref.index:           # same prediction as in the test run of the fold
                        r = ref.loc[meta.slide_id[i], ["p_" + c for c in T.SIX]].values.astype(float)
                        if int(ref.loc[meta.slide_id[i], "n_patches"]) == x.shape[1]:
                            worst = max(worst, float(np.abs(r - p).max()))
                s = np.sort(A)[::-1]; top = max(1, int(round(0.01 * len(A))))
                rows.append({"fold": k, "model": mode, "slide_id": meta.slide_id[i], "patient_id": meta.patient_id[i], "true_class": T.SIX[int(meta.y[i])],
                             "n_patches": len(A), "attention_share_top_1_percent": float(s[:top].sum()), "largest_weight_times_n": float(s[0] * len(A)),
                             "entropy_relative": float(-(A * np.log(A + 1e-12)).sum() / np.log(len(A))) if len(A) > 1 else 1.0,
                             "predicted_class": T.SIX[int(p.argmax())] if p is not None else ""})
                if n % 25 == 0 or n == len(test):
                    log(f"  {n}/{len(test)} slides | {(time.time() - T0) / 60:.0f} min")
            log(f"  largest difference from the stored test probabilities: {worst:.4f}")
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "attention_summary.csv"), index=False)
    log(f"\nDone in {(time.time() - T0) / 60:.0f} min. Output folder: {OUT}")


if __name__ == "__main__":
    main()
