"""
Attention maps of GlioScope-I for hold-out slides.

For each of the six classes the script picks hold-out patients that GlioScope-I classified correctly with the
highest probability, runs the five cross-validation image models on one slide of the patient with all patches,
averages the attention-pooling weights of the five models, and writes for every slide

    thumbnail.jpg        the slide at low magnification
    attention.npz        patch coordinates (level 0), attention weight of each patch, slide size, patch size
    overlay.jpg          quick look: attention drawn on the thumbnail
    top_patches.jpg      the eight patches with the highest attention
    low_patches.jpg      the eight patches with the lowest attention

Everything runs on the CPU. Run from <project folder>\\glioscope with the environment used for feature extraction
(it needs torch, openslide, h5py, numpy and Pillow):

    python holdout_attention_maps.py

Output folder: <project folder>\\external\\TCGA_holdout\\analysis\\attention_maps
"""
import os, sys, csv, glob, time
import torch
import torch.nn as nn
import numpy as np
import h5py
from PIL import Image

BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(BASE, "glioscope", "runs")
HOLD = os.path.join(BASE, "external", "TCGA_holdout")
FULL = os.path.join(HOLD, "patch_cache", "full")
OUT = os.path.join(HOLD, "analysis", "attention_maps")
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
PER_CLASS = int(os.environ.get("MAPS_PER_CLASS", 2))      # patients per class
PATCH = 256                                                # patch edge at level 0, as in feature extraction
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def short(s):
    return os.path.basename(str(s)).split(".")[0]


class DualCrossFusionLayer(nn.Module):
    def __init__(self, dim=512, nhead=8, dropout=0.1):
        super().__init__()
        self.attn_o2i = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm_o = nn.LayerNorm(dim)
        self.ffn_o = nn.Sequential(nn.Linear(dim, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, dim))
        self.norm_o_ffn = nn.LayerNorm(dim)
        self.attn_i2o = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm_i = nn.LayerNorm(dim)
        self.ffn_i = nn.Sequential(nn.Linear(dim, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, dim))
        self.norm_i_ffn = nn.LayerNorm(dim)

    def forward(self, img_feat, omics_feat):
        o_res = omics_feat
        o_out, _ = self.attn_o2i(query=omics_feat, key=img_feat, value=img_feat, need_weights=False)
        omics_feat = self.norm_o(o_res + o_out)
        omics_feat = self.norm_o_ffn(omics_feat + self.ffn_o(omics_feat))
        i_res = img_feat
        i_out, _ = self.attn_i2o(query=img_feat, key=o_res, value=o_res, need_weights=False)
        img_feat = self.norm_i(i_res + i_out)
        img_feat = self.norm_i_ffn(img_feat + self.ffn_i(img_feat))
        return img_feat, omics_feat


class CascadeTaskHeads(nn.Module):
    def __init__(self, input_dim, dropout=0.5):
        super().__init__()
        self.subtype = nn.Sequential(nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 3))
        self.grade_bottleneck = nn.Sequential(nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.astro_grade = nn.Linear(256, 3)
        self.oligo_grade = nn.Linear(256, 2)

    def forward(self, x):
        sub_logits = self.subtype(x)
        g = self.grade_bottleneck(x)
        a_logits, o_logits = self.astro_grade(g), self.oligo_grade(g)
        s, a, o = torch.softmax(sub_logits.float(), 1), torch.softmax(a_logits.float(), 1), torch.softmax(o_logits.float(), 1)
        final = torch.cat([s[:, 0:1] * a, s[:, 1:2], s[:, 2:3] * o], dim=1)
        return {"subtype_logits": sub_logits, "astro_grade_logits": a_logits, "oligo_grade_logits": o_logits,
                "final_logits": torch.log(final + 1e-9)}


class DeepMultimodalModel(nn.Module):
    def __init__(self, omics_input_dim=128, img_dim=512, dropout=0.3, num_fusion_layers=2, use_omics=True):
        super().__init__()
        self.use_omics = use_omics
        self.omics_proj = nn.Sequential(nn.Linear(omics_input_dim, img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.img_norm = nn.LayerNorm(img_dim)
        self.fusion_layers = nn.ModuleList([DualCrossFusionLayer(dim=img_dim, dropout=dropout) for _ in range(num_fusion_layers)])
        self.pool = nn.Sequential(nn.Linear(img_dim, 256), nn.Tanh(), nn.Linear(256, 1))
        self.heads = CascadeTaskHeads(input_dim=img_dim * 2, dropout=dropout)

    def forward(self, img_feat, omics_feat):
        if not self.use_omics:
            omics_feat = torch.zeros_like(omics_feat)
        elif self.training:
            keep = (torch.rand(omics_feat.size(0), 1, device=omics_feat.device) >= 0.3).to(omics_feat.dtype)   # omics pathway closed for 30% of slides
            omics_feat = (omics_feat + torch.randn_like(omics_feat) * 0.01) * keep
        o_emb = self.omics_proj(omics_feat).unsqueeze(1)
        i_emb = self.img_norm(img_feat)
        for layer in self.fusion_layers:
            i_emb, o_emb = layer(i_emb, o_emb)
        A = torch.softmax(self.pool(i_emb).float() / 0.5, dim=1)
        i_global = torch.sum(i_emb.float() * A, dim=1)
        return self.heads(torch.cat([i_global, o_emb.squeeze(1).float()], dim=1))


def attention(models, x):
    """Mean attention-pooling weight over the image models (omics input is a zero vector, as in GlioScope-I)."""
    out = []
    with torch.no_grad():
        for m in models:
            om = torch.zeros(1, 128)
            o_emb = m.omics_proj(om).unsqueeze(1)
            i_emb = m.img_norm(x)
            for layer in m.fusion_layers:
                i_emb, o_emb = layer(i_emb, o_emb)
            A = torch.softmax(m.pool(i_emb).float() / 0.5, dim=1)
            out.append(A.squeeze(0).squeeze(-1).numpy())
    return np.mean(out, axis=0).astype(np.float32)


def tiles(slide, coords, order, path):
    """Eight patches side by side, read at level 0."""
    sheet = Image.new("RGB", (8 * 232 - 8, 224), "white")
    for j, i in enumerate(order[:8]):
        x, y = int(coords[i][0]), int(coords[i][1])
        im = slide.read_region((x, y), 0, (PATCH, PATCH)).convert("RGB").resize((224, 224), Image.LANCZOS)
        sheet.paste(im, (j * 232, 0))
    sheet.save(path, quality=92)


def main():
    try:
        import openslide
    except Exception as e:
        raise SystemExit("openslide could not be imported in this environment: " + repr(e))
    os.makedirs(OUT, exist_ok=True)
    # image models of the five folds
    models = []
    for k in range(5):
        m = DeepMultimodalModel(use_omics=False)
        m.load_state_dict(torch.load(os.path.join(RUNS, f"fold{k}", "image", "best_final.pth"), map_location="cpu")); m.float().eval(); models.append(m)
    # patients that GlioScope-I classified correctly, highest probability first
    pick = {c: [] for c in SIX}
    with open(os.path.join(HOLD, "analysis", "holdout_all_models_predictions.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            p = [float(r["p_image_model_" + c]) for c in SIX]
            if SIX[int(np.argmax(p))] == r["true_class"]:
                pick[r["true_class"]].append((max(p), r["patient_id"]))
    svs = {short(p): p for p in glob.glob(os.path.join(HOLD, "svs", "**", "*.svs"), recursive=True)}
    h5 = {short(p): p for p in glob.glob(os.path.join(HOLD, "features_h5", "*.h5"))}
    rows = []
    for c in SIX:
        done = 0
        for prob, pid in sorted(pick[c], reverse=True):
            if done >= PER_CLASS:
                break
            cand = sorted(s for s in h5 if s.startswith(pid) and s in svs and os.path.exists(os.path.join(FULL, s + ".npy")))
            cand = [s for s in cand if 3000 <= np.load(os.path.join(FULL, s + ".npy"), mmap_mode="r").shape[0] <= 60000]
            if not cand:
                continue
            s = cand[0]; d = os.path.join(OUT, f"{c}_{s}"); os.makedirs(d, exist_ok=True)
            x = torch.from_numpy(np.load(os.path.join(FULL, s + ".npy"))).float().unsqueeze(0)
            with h5py.File(h5[s], "r") as h:
                coords = h["coords"][:]
            if len(coords) != x.shape[1]:
                log(f"  {s}: {len(coords)} coordinates but {x.shape[1]} feature rows, skipped"); continue
            A = attention(models, x)
            slide = openslide.OpenSlide(svs[s]); W, H = slide.dimensions
            scale = 1600.0 / max(W, H); thumb = slide.get_thumbnail((int(W * scale), int(H * scale))).convert("RGB")
            thumb.save(os.path.join(d, "thumbnail.jpg"), quality=92)
            np.savez(os.path.join(d, "attention.npz"), coords=coords.astype(np.int32), attention=A, slide_width=W, slide_height=H, patch=PATCH,
                     thumb_width=thumb.size[0], thumb_height=thumb.size[1])
            # quick look: rank of the attention weight (0 to 1) as a red overlay
            rank = np.argsort(np.argsort(A)) / max(1, len(A) - 1)
            ov = np.asarray(thumb).astype(np.float32); sx, sy = thumb.size[0] / W, thumb.size[1] / H
            for (px, py), r in zip(coords, rank):
                x0, y0, x1, y1 = int(px * sx), int(py * sy), int((px + PATCH) * sx) + 1, int((py + PATCH) * sy) + 1
                a = 0.65 * r
                ov[y0:y1, x0:x1] = (1 - a) * ov[y0:y1, x0:x1] + a * np.array([214, 39, 40], dtype=np.float32) * r + a * np.array([49, 104, 189], dtype=np.float32) * (1 - r)
            Image.fromarray(ov.clip(0, 255).astype(np.uint8)).save(os.path.join(d, "overlay.jpg"), quality=90)
            order = np.argsort(-A)
            tiles(slide, coords, order, os.path.join(d, "top_patches.jpg")); tiles(slide, coords, order[::-1], os.path.join(d, "low_patches.jpg"))
            slide.close(); done += 1
            top = max(1, int(round(0.01 * len(A))))
            rows.append([c, pid, s, f"{prob:.3f}", len(A), W, H, f"{np.sort(A)[::-1][:top].sum():.3f}"])
            log(f"{c} | {s} | P(true class) {prob:.3f} | {len(A)} patches | {(time.time() - T0) / 60:.1f} min")
    with open(os.path.join(OUT, "attention_maps_slides.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["true_class", "patient_id", "slide", "probability_true_class", "n_patches", "slide_width", "slide_height", "attention_share_top_1_percent"]); w.writerows(rows)
    log(f"\nDone: {len(rows)} slides in {(time.time() - T0) / 60:.1f} min. Output folder: {OUT}")


if __name__ == "__main__":
    main()
