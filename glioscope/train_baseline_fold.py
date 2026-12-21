# -*- coding: utf-8 -*-
"""
train_baseline_fold.py
Image-only baselines for one cross-validation fold, trained on the same cached CONCH patch features,
the same folds, the same patch sampling, the same cascaded output heads and the same five training
stages as train_fusion_fold.py. Only the part that turns the patches of a slide into one slide vector differs.

  --mode abmil      attention-based multiple instance learning (Ilse et al., 2018)
  --mode clam       CLAM-SB, gated attention with instance-level clustering (Lu et al., 2021)
  --mode transmil   TransMIL, two Nystrom-attention layers with a convolutional position encoding (Shao et al., 2021)
                    needs:  pip install "nystrom-attention==0.0.11"

Training : every epoch draws N_TRAIN (4,096) patches per slide at random from the cached pool.
Testing  : all patches of the slide, once, with the checkpoint chosen on validation slides.
Output   : glioscope\\runs\\fold{k}\\{mode}\\  (same file layout as the image model)

Run one fold:
  python <project folder>\\glioscope\\train_baseline_fold.py --fold 0 --mode abmil
Quick speed check only:
  ... train_baseline_fold.py --fold 0 --mode abmil --speed_test
"""
import os, argparse, random, time, json
import torch                       # keep torch first: on Windows it must load its libraries before pandas / pyarrow
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix

BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
RUNS = os.environ.get("GLIOSCOPE_RUNS", os.path.join(BASE, "glioscope", "runs"))
CACHE = os.environ.get("GLIOSCOPE_CACHE", os.path.join(BASE, "glioscope", "patch_cache"))
POOL_DIR, FULL_DIR = os.path.join(CACHE, "pool16384"), os.path.join(CACHE, "full")
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB_M = [0, 0, 0, 1, 2, 2]          # six-class index -> subtype index used by the heads (0 Astro, 1 GBM, 2 Oligo)
ASTRO_M = [0, 1, 2, -1, -1, -1]     # grade index inside astrocytoma
OLIGO_M = [-1, -1, -1, -1, 0, 1]    # grade index inside oligodendroglioma
N_TRAIN = int(os.environ.get("GLIOSCOPE_N_TRAIN", 4096))                      # patches drawn per slide in every training step
P_HIDE = 0.3                        # chance that a patient with expression + methylation is shown without them
SEED = 2026
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def short(s):
    return os.path.basename(str(s)).split(".")[0]


# ----------------------------------------------------------------------------- model (unchanged architecture)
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


class ABMIL(nn.Module):
    """Attention-based MIL: one attention weight per patch, weighted mean of patch features."""
    def __init__(self, dim=512, dropout=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.attn = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x, y=None):
        h = self.fc(x)
        A = torch.softmax(self.attn(h).float(), dim=1)
        return torch.sum(h.float() * A, dim=1), None


class CLAM_SB(nn.Module):
    """CLAM single-branch: gated attention plus instance-level clustering on the highest and lowest attention patches."""
    def __init__(self, dim=512, dropout=0.25, k_sample=8, n_classes=6):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.att_a = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Dropout(dropout))
        self.att_b = nn.Sequential(nn.Linear(dim, 256), nn.Sigmoid(), nn.Dropout(dropout))
        self.att_c = nn.Linear(256, 1)
        self.inst = nn.ModuleList([nn.Linear(dim, 2) for _ in range(n_classes)])
        self.k, self.n_classes = k_sample, n_classes

    def forward(self, x, y=None):
        h = self.fc(x)
        a = self.att_c(self.att_a(h) * self.att_b(h)).float().squeeze(-1)          # B x N
        A = torch.softmax(a, dim=1)
        slide = torch.sum(h.float() * A.unsqueeze(-1), dim=1)
        inst_loss = None
        if y is not None and self.training:
            k = min(self.k, h.size(1) // 2)
            top, bot = torch.topk(a, k, dim=1).indices, torch.topk(-a, k, dim=1).indices
            losses = []
            for b in range(h.size(0)):
                hb = h[b].float()
                for c in range(self.n_classes):
                    if c == int(y[b]):                                              # in-the-class: top = positive, bottom = negative
                        feats = torch.cat([hb[top[b]], hb[bot[b]]]); tgt = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(hb.device)
                    else:                                                           # out-of-the-class: top patches are negatives
                        feats = hb[top[b]]; tgt = torch.zeros(k).long().to(hb.device)
                    losses.append(F.cross_entropy(self.inst[c](feats), tgt))
            inst_loss = torch.stack(losses).mean()
        return slide, inst_loss


class TransLayer(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        from nystrom_attention import NystromAttention
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim=dim, dim_head=dim // 8, heads=8, num_landmarks=dim // 2, pinv_iterations=6, residual=True, dropout=0.1)

    def forward(self, x):
        return x + self.attn(self.norm(x))


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        cls, feat = x[:, :1], x[:, 1:].transpose(1, 2).reshape(B, C, H, W)
        feat = self.proj(feat) + feat + self.proj1(feat) + self.proj2(feat)
        return torch.cat([cls, feat.flatten(2).transpose(1, 2)], dim=1)


class TransMIL(nn.Module):
    """TransMIL: class token, Nystrom attention, convolutional position encoding, Nystrom attention."""
    def __init__(self, dim=512):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.cls = nn.Parameter(torch.randn(1, 1, dim))
        self.layer1, self.pos, self.layer2, self.norm = TransLayer(dim), PPEG(dim), TransLayer(dim), nn.LayerNorm(dim)

    def forward(self, x, y=None):
        with torch.autocast(x.device.type, enabled=False):                          # Nystrom pseudo-inverse is unstable in half precision
            h = self.fc(x.float())
            N = h.size(1); side = int(np.ceil(np.sqrt(N))); add = side * side - N
            if add: h = torch.cat([h, h[:, :add]], dim=1)
            h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], dim=1)
            h = self.layer2(self.pos(self.layer1(h), side, side))
            return self.norm(h)[:, 0], None


class BaselineModel(nn.Module):
    def __init__(self, mode, dim=512, dropout=0.3):
        super().__init__()
        self.agg = {"abmil": ABMIL, "clam": CLAM_SB, "transmil": TransMIL}[mode](dim)
        self.heads = CascadeTaskHeads(input_dim=dim, dropout=dropout)

    def forward(self, img_feat, omics_feat=None, y=None):
        slide, inst_loss = self.agg(img_feat, y)
        out = self.heads(slide.float())
        if inst_loss is not None:
            out["inst_loss"] = inst_loss
        return out


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma, label_smoothing):
        super().__init__()
        self.alpha, self.gamma, self.smoothing = alpha, gamma, label_smoothing

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs.float(), targets, reduction="none", weight=self.alpha, label_smoothing=self.smoothing)
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--mode", choices=["abmil", "clam", "transmil"], required=True)
    ap.add_argument("--max_epochs", type=int, default=100, help="upper limit of epochs per stage (early stopping still applies)")
    ap.add_argument("--batch", type=int, default=8, help="slides per step")
    ap.add_argument("--accum", type=int, default=4, help="steps per weight update (batch x accum = 32 slides)")
    ap.add_argument("--speed_test", action="store_true", help="time a few training steps and stop")
    ap.add_argument("--skip_test", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip training stages that already finished in an earlier run")
    a = ap.parse_args()
    k = a.fold
    random.seed(SEED + k); np.random.seed(SEED + k); torch.manual_seed(SEED + k); torch.cuda.manual_seed_all(SEED + k)
    out = os.path.join(RUNS, f"fold{k}", a.mode)
    os.makedirs(out, exist_ok=True)

    z = np.load(os.path.join(RUNS, f"fold{k}", "omics", "omics_embeddings.npz"), allow_pickle=False)
    meta = pd.DataFrame({"slide_id": z["slide_id"], "patient_id": z["patient_id"], "split": z["split"], "y": z["label6"], "has_em": z["has_expr_meth"]})
    meta["short"] = meta.slide_id.map(short)
    E_obs, E_hid = torch.tensor(z["observed"]), torch.tensor(z["without_expr_meth"])
    ok = meta.short.map(lambda s: os.path.exists(os.path.join(POOL_DIR, s + ".npy")))
    if (~ok).any():
        log(f"slides without cached patches, left out: {int((~ok).sum())}")
    meta = meta[ok]
    idx = {s: meta.index[meta.split == s].values for s in ("train", "val", "test")}
    y_all = torch.tensor(meta.y.reindex(range(len(z["slide_id"])), fill_value=0).values, dtype=torch.long)
    log(f"===== fold {k} | mode {a.mode} | device {DEVICE} | slides train {len(idx['train'])} / val {len(idx['val'])} / test {len(idx['test'])} =====")

    # pools of training and validation slides in memory (float16)
    t = time.time()
    pool = {i: np.load(os.path.join(POOL_DIR, meta.short[i] + ".npy")) for i in np.concatenate([idx["train"], idx["val"]])}
    log(f"patch pools loaded: {len(pool)} slides, {sum(v.nbytes for v in pool.values()) / 1e9:.1f} GB in memory, {time.time() - t:.0f}s")
    rng = np.random.default_rng(SEED + k)
    val_pick = {i: np.random.default_rng(i).choice(len(pool[i]), N_TRAIN, replace=len(pool[i]) < N_TRAIN) for i in idx["val"]}  # fixed draw for validation

    def make_batch(ids, train):
        xs = []
        for i in ids:
            p = pool[i]
            pick = rng.choice(len(p), N_TRAIN, replace=len(p) < N_TRAIN) if train else val_pick[i]
            xs.append(torch.from_numpy(p[np.sort(pick)]))
        x = torch.stack(xs).to(DEVICE).float()
        ii = torch.as_tensor(ids)
        om = E_obs[ii].clone()
        if train and a.mode == "fusion":
            hide = (torch.rand(len(ids)) < P_HIDE) & torch.as_tensor(meta.has_em[ids].values)
            om[hide] = E_hid[ii][hide]
        return x, om.to(DEVICE), y_all[ii].to(DEVICE)

    sub_m, astro_m, oligo_m = (torch.tensor(v, device=DEVICE) for v in (SUB_M, ASTRO_M, OLIGO_M))
    ytr = meta.y[idx["train"]].values

    def class_w(labels, n):
        labels = labels[labels >= 0]
        return torch.tensor([np.sqrt(len(labels) / (n * max((labels == c).sum(), 1e-6))) for c in range(n)], dtype=torch.float, device=DEVICE)

    l_sub = FocalLoss(class_w(np.array(SUB_M)[ytr], 3), 2.0, 0.05)
    l_astro = FocalLoss(class_w(np.array(ASTRO_M)[ytr], 3), 3.0, 0.1)
    l_oligo = FocalLoss(class_w(np.array(OLIGO_M)[ytr], 2), 3.0, 0.1)
    l_final = FocalLoss(class_w(ytr, 6), 2.0, 0.05)

    def loss_fn(o, y, stage):
        if stage == "subtype":
            return l_sub(o["subtype_logits"], sub_m[y])
        if stage in ("astro_grade", "oligo_grade"):
            tgt = (astro_m if stage == "astro_grade" else oligo_m)[y]
            m = tgt != -1
            if m.sum() == 0:
                return None
            return (l_astro if stage == "astro_grade" else l_oligo)(o[stage + "_logits"][m], tgt[m])
        return l_final(o["final_logits"], y) + 0.5 * l_sub(o["subtype_logits"], sub_m[y])

    def stage_pred(o, y, stage):
        if stage == "subtype":
            return o["subtype_logits"].argmax(1), sub_m[y]
        if stage in ("astro_grade", "oligo_grade"):
            tgt = (astro_m if stage == "astro_grade" else oligo_m)[y]
            m = tgt != -1
            return o[stage + "_logits"].argmax(1)[m], tgt[m]
        return o["final_logits"].argmax(1), y

    model = BaselineModel(a.mode).to(DEVICE)
    log(f"trainable parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} million")
    scaler = torch.amp.GradScaler(DEVICE, enabled=AMP)

    def subset(ids, subs):
        return ids if subs is None else ids[np.isin(np.array(SUB_M)[meta.y[ids].values], subs)]

    def validate(ids, stage):
        model.eval(); P, T = [], []
        with torch.no_grad(), torch.autocast(DEVICE, enabled=AMP):
            for b in range(0, len(ids), a.batch):
                x, om, y = make_batch(ids[b:b + a.batch], False)
                p, t_ = stage_pred(model(x, om), y, stage)
                P += p.cpu().tolist(); T += t_.cpu().tolist()
        return f1_score(T, P, average="macro", zero_division=0) if T else 0.0

    def run_stage(name, stage, lr, patience, subs=None):
        tr_ids, va_ids = subset(idx["train"], subs), subset(idx["val"], subs)
        lab = meta.y[tr_ids].values
        w = 1.0 / np.bincount(lab, minlength=6)[lab]                      # class-balanced sampling
        omics_p = [p for n, p in model.named_parameters() if "omics_proj" in n]
        other_p = [p for n, p in model.named_parameters() if "omics_proj" not in n]
        opt = torch.optim.AdamW([{"params": other_p, "lr": lr}], weight_decay=1e-2)
        sch = CosineAnnealingLR(opt, T_max=a.max_epochs, eta_min=1e-7)
        best, wait, path = -1.0, 0, os.path.join(out, f"best_{name}.pth")
        done_f, n_oom = os.path.join(out, f"done_{name}.json"), 0
        if a.resume and os.path.exists(done_f) and os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            best = json.load(open(done_f))["best_val_macro_F1"]
            log(f"  {name:<14} already finished (best val macro-F1 {best:.3f}), loaded")
            return best
        for ep in range(a.max_epochs):
            t_ep = time.time(); model.train(); tot, nb = 0.0, 0
            order = rng.choice(tr_ids, size=len(tr_ids), replace=True, p=w / w.sum())
            opt.zero_grad()
            for s, b in enumerate(range(0, len(order), a.batch)):
                try:
                    x, om, y = make_batch(order[b:b + a.batch], True)
                    with torch.autocast(DEVICE, enabled=AMP):
                        o = model(x, om, y)
                        loss = loss_fn(o, y, stage)
                        if loss is not None and "inst_loss" in o:
                            loss = 0.7 * loss + 0.3 * o["inst_loss"]              # CLAM: bag loss 0.7, instance clustering loss 0.3
                    if loss is not None:
                        scaler.scale(loss / a.accum).backward(); tot += loss.item(); nb += 1
                except Exception as e:                     # GPU memory briefly taken by another program: wait and go on
                    if "out of memory" not in str(e).lower() or n_oom >= 30:
                        raise
                    n_oom += 1
                    x = om = y = loss = None
                    opt.zero_grad(); torch.cuda.empty_cache(); time.sleep(15)
                    log(f"  GPU memory was full for a moment (time {n_oom}); this step is skipped and training goes on")
                    continue
                if (s + 1) % a.accum == 0 or b + a.batch >= len(order):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad()
                if a.speed_test and s == 9:
                    per = (time.time() - t_ep) / (10 * a.batch)
                    log(f"speed test: {per:.2f} s per slide -> about {per * len(idx['train']) / 60:.1f} min per epoch on all training slides")
                    if DEVICE == "cuda":
                        log(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                    raise SystemExit
            sch.step()
            f1 = validate(va_ids, stage)
            if f1 > best:
                best, wait = f1, 0; torch.save(model.state_dict(), path)
            else:
                wait += 1
            log(f"  {name:<14} epoch {ep + 1:3d} | loss {tot / max(nb, 1):.4f} | val macro-F1 {f1:.3f} (best {best:.3f}) | {time.time() - t_ep:.0f}s")
            if wait >= patience:
                break
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        json.dump({"best_val_macro_F1": best, "epochs_run": ep + 1}, open(done_f, "w"))
        return best

    hist = {}
    hist["subtype_astro_oligo"] = run_stage("subtype_ao", "subtype", 3e-5, 20, [0, 2])
    hist["subtype"] = run_stage("subtype", "subtype", 1e-5, 20)
    hist["astro_grade"] = run_stage("astro_grade", "astro_grade", 1e-5, 25, [0])
    hist["oligo_grade"] = run_stage("oligo_grade", "oligo_grade", 1e-5, 25, [2])
    hist["final"] = run_stage("final", "final", 5e-6, 30)
    json.dump(hist, open(os.path.join(out, "validation_macro_F1_by_stage.json"), "w"), indent=1)
    log(f"training finished in {(time.time() - T0) / 60:.0f} min | best validation macro-F1 by stage: {hist}")
    if a.skip_test:
        return

    # ------------------------------------------------------------------------- test once, all patches
    # Slides are tested on the GPU. A slide with more patches than the GPU can hold (TransMIL) is tested on the CPU with the
    # same weights and all of its patches, so every slide is still evaluated on all patches. The cached pool is used only if
    # the CPU run fails as well.
    import gc, copy
    del pool
    gc.collect()
    model.eval()
    cpu_model = copy.deepcopy(model).to("cpu").float().eval()
    gpu_max = int(os.environ.get("TEST_GPU_MAX_PATCHES", "80000" if a.mode == "transmil" else "1000000000"))
    conds = [("observed", E_obs, True), ("without_expr_meth", E_hid, True), ("image_only", E_obs, False)] if a.mode == "fusion" else [("image_only", E_obs, False)]

    def forward_gpu(xc, om):
        x = xc.to(DEVICE)
        x = (x.half() if AMP else x.float()).unsqueeze(0)
        with torch.no_grad(), torch.autocast(DEVICE, enabled=AMP):
            o = model(x.float() if not AMP else x, om.to(DEVICE))
        return o["final_logits"].float().exp().squeeze(0).cpu().numpy()

    def forward_cpu(xc, om):
        with torch.no_grad():
            o = cpu_model(xc.float().unsqueeze(0), om.float().cpu())
        return o["final_logits"].float().exp().squeeze(0).numpy()

    rows = []; n_pool_test = 0; cpu_slides = set(); gpu_ok = True
    for n, i in enumerate(idx["test"], 1):
        f = os.path.join(FULL_DIR, meta.short[i] + ".npy")
        xc = torch.from_numpy(np.load(f if os.path.exists(f) else os.path.join(POOL_DIR, meta.short[i] + ".npy")))
        for cname, E, use in conds:
            om = (E[i] if use else torch.zeros(128)).unsqueeze(0)
            p = None; used = xc.shape[0]
            if gpu_ok and xc.shape[0] <= gpu_max:
                try:
                    p = forward_gpu(xc, om)
                except Exception as e:
                    if "out of memory" not in str(e).lower():
                        raise
                if p is None:                                   # GPU memory exhausted: release it, then use the CPU from this size on
                    gc.collect()
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        gpu_ok = False
                    gpu_max = min(gpu_max, xc.shape[0] - 1)
                    log(f"  GPU memory exhausted at {xc.shape[0]} patches, larger slides go to the CPU from here")
            if p is None:
                try:
                    p = forward_cpu(xc, om); cpu_slides.add(i)
                except (MemoryError, RuntimeError):
                    gc.collect()
                    xp = torch.from_numpy(np.load(os.path.join(POOL_DIR, meta.short[i] + ".npy")))
                    p = forward_cpu(xp, om); used = xp.shape[0]; n_pool_test += 1
            rows.append([k, a.mode, cname, meta.patient_id[i], meta.slide_id[i], SIX[meta.y[i]], bool(meta.has_em[i]), used] + list(p / p.sum()))
        if n % 25 == 0:
            log(f"  tested {n}/{len(idx['test'])} slides")
    cols = ["fold", "model", "input", "patient_id", "slide_id", "true_class", "has_expr_meth", "n_patches"] + ["p_" + c for c in SIX]
    pred = pd.DataFrame(rows, columns=cols)
    pred.to_csv(os.path.join(out, "test_predictions_per_slide.csv"), index=False)
    if cpu_slides:
        log(f"test slides run on the CPU with all patches (too large for GPU memory): {len(cpu_slides)}")
    if n_pool_test:
        log(f"test slides too large for GPU memory with all patches, tested on their cached pool instead: {n_pool_test}")

    res = []
    for cname, d in pred.groupby("input", sort=False):
        pt = d.groupby("patient_id").agg({**{"p_" + c: "mean" for c in SIX}, "true_class": "first", "has_expr_meth": "first"})
        P = pt[["p_" + c for c in SIX]].values; yt = pt.true_class.map(SIX.index).values; pr = P.argmax(1)
        sub_t, sub_p = np.array(SUB_M)[yt], np.array(SUB_M)[pr]
        for grp, sel in (("all test patients", np.ones(len(pt), bool)), ("with expression", pt.has_expr_meth.values), ("expression missing", ~pt.has_expr_meth.values)):
            if sel.sum() == 0:
                continue
            r = {"fold": k, "model": a.mode, "input": cname, "group": grp, "n": int(sel.sum()), "accuracy": accuracy_score(yt[sel], pr[sel]),
                 "macro_F1": f1_score(yt[sel], pr[sel], average="macro", labels=sorted(set(yt[sel])), zero_division=0),
                 "subtype_accuracy": accuracy_score(sub_t[sel], sub_p[sel])}
            for nm, s_idx, gcols in (("astro_grade_accuracy", 0, [0, 1, 2]), ("oligo_grade_accuracy", 2, [4, 5])):
                m = sel & (sub_t == s_idx)                                  # grade read inside the true subtype
                r[nm] = accuracy_score(yt[m], np.array(gcols)[P[m][:, gcols].argmax(1)]) if m.sum() else np.nan
            if grp == "all test patients" and len(set(yt)) == 6:
                r["balanced_accuracy"] = balanced_accuracy_score(yt, pr)
                r["macro_AUC"] = roc_auc_score(yt, P / P.sum(1, keepdims=True), multi_class="ovr", average="macro")
            res.append(r)
        if cname == conds[0][0]:
            cm = pd.DataFrame(confusion_matrix(yt, pr, labels=range(6)), index=["true " + c for c in SIX], columns=SIX)
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(out, "test_metrics.csv"), index=False)
    log(f"\ntest results, fold {k}, {a.mode} model (patient level):")
    log(res.drop(columns=["fold", "model"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"\nconfusion matrix, input '{conds[0][0]}':\n" + cm.to_string())
    log(f"\nDone in {(time.time() - T0) / 60:.0f} min. Output folder: {out}")


if __name__ == "__main__":
    main()
