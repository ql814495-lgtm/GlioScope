# -*- coding: utf-8 -*-
"""
extract_conch_features.py
Patch coordinates (CLAM, TCGA preset) and CONCH features for whole-slide images, with these settings:

  tissue segmentation   CLAM, preset tcga (sthresh 8, mthresh 7, close 4, a_t 16, a_h 4, max 8 holes)
  patch grid            256-pixel step at level 0, contour test four_pt, padding on (no further patch filtering)
  image sent to CONCH   the 224 x 224 pixels at the top-left corner of each grid position, level 0
  normalisation         OpenAI mean / std
  model                 CONCH ViT-B/16 with 224-pixel input, output before the projection head (512-d)

Optional check against reference feature files of the same slides (compares coordinates and features):
  python <project folder>\\glioscope\\extract_conch_features.py --check
Then all hold-out slides (can be stopped and started again; finished slides are skipped):
  python <project folder>\\glioscope\\extract_conch_features.py
"""
import os, sys, glob, time, argparse, zlib
import torch                       # keep torch first on Windows
import numpy as np
import h5py
import openslide
from torch.utils.data import Dataset, DataLoader

BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLAM_DIR = os.environ.get("CLAM_DIR", os.path.join(BASE, "tools", "CLAM"))
WEIGHTS = os.path.join(BASE, "weights", "conch", "pytorch_model.bin")
REF_H5 = os.path.join(BASE, "h5_files", "h5_files")
VERIFY = os.path.join(BASE, "external", "verify_slides")
HOLD = os.path.join(BASE, "external", "TCGA_holdout")
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
POOL_N = 16384
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def short(s):
    return os.path.basename(str(s)).split(".")[0]


class Patches(Dataset):
    """224 x 224 pixels at the top-left corner of every grid position, read at level 0."""
    def __init__(self, slide_path, coords):
        self.path, self.coords, self.wsi = slide_path, coords, None
        self.mean = torch.tensor(MEAN).view(3, 1, 1); self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.wsi is None:
            self.wsi = openslide.OpenSlide(self.path)
        x, y = self.coords[i]
        img = np.asarray(self.wsi.read_region((int(x), int(y)), 0, (224, 224)).convert("RGB"))
        t = torch.from_numpy(img.copy()).permute(2, 0, 1).float().div(255.0)
        return (t - self.mean) / self.std


def clam_coords(slide_path, out_dir):
    from wsi_core.WholeSlideImage import WholeSlideImage
    W = WholeSlideImage(slide_path)
    wsi = W.getOpenSlide()
    seg_level = 0 if len(W.level_dim) == 1 else wsi.get_best_level_for_downsample(64)
    W.segmentTissue(seg_level=seg_level, sthresh=8, mthresh=7, close=4, use_otsu=False,
                    filter_params={"a_t": 16, "a_h": 4, "max_n_holes": 8}, ref_patch_size=512, exclude_ids=[], keep_ids=[])
    f = os.path.join(out_dir, os.path.basename(slide_path)[:-4] + ".h5")
    if os.path.exists(f):
        os.remove(f)                                   # CLAM appends to an existing file
    W.process_contours(out_dir, patch_level=0, patch_size=256, step_size=256, use_padding=True, contour_fn="four_pt")
    if not os.path.exists(f):
        return np.zeros((0, 2), dtype=np.int64)
    with h5py.File(f, "r") as h:
        return h["coords"][:]


def quality_filter(slide_path, coords):
    """Patch quality check: the central 96 x 96 pixels of the 256-pixel patch
    must show colour variation; patches whose mean per-channel standard deviation is below 10 are dropped."""
    wsi = openslide.OpenSlide(slide_path)
    keep = np.ones(len(coords), dtype=bool)
    for i, (x, y) in enumerate(coords):
        px = np.asarray(wsi.read_region((int(x) + 80, int(y) + 80), 0, (96, 96)).convert("RGB")).astype(np.float64)
        keep[i] = px.reshape(-1, 3).std(axis=0).mean() >= 10
    return coords[keep]


@torch.inference_mode()
def encode(model, slide_path, coords, device, workers, batch):
    dl = DataLoader(Patches(slide_path, coords), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=(device == "cuda"))
    out = []
    for x in dl:
        out.append(model.encode_image(x.to(device, non_blocking=True), proj_contrast=False, normalize=False).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 512), dtype=np.float32)


def save_atomic(path, fn):
    tmp = path + ".part"
    fn(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with existing features on the verification slides and stop")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    if not os.path.isdir(os.path.join(CLAM_DIR, "wsi_core")):
        raise SystemExit("CLAM code not found at " + CLAM_DIR + "  (the folder must contain wsi_core)")
    sys.path.insert(0, CLAM_DIR)
    from conch.open_clip_custom import create_model_from_pretrained
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=WEIGHTS, force_image_size=224)
    model = model.to(device).eval()
    log("torch", torch.__version__, "| device", device)

    if a.check:
        old = {os.path.basename(p)[:-3]: p for p in glob.glob(os.path.join(REF_H5, "**", "*.h5"), recursive=True)}
        tmp = os.path.join(VERIFY, "_coords_check"); os.makedirs(tmp, exist_ok=True)
        ok_all = True
        for sp in sorted(glob.glob(os.path.join(VERIFY, "**", "*.svs"), recursive=True)):
            stem = os.path.basename(sp)[:-4]
            if stem not in old:
                continue
            c0 = clam_coords(sp, tmp)
            with h5py.File(old[stem], "r") as h:
                rc, rf = h["coords"][:], h["features"][:]
            B = {tuple(v) for v in rc.tolist()}
            A = {tuple(v) for v in c0.tolist()}
            log(f"\n{stem[:23]} | CLAM grid: new {len(c0)}, stored {len(rc)}, shared {len(A & B)} ({100 * len(A & B) / len(B):.1f}% of stored), only new {len(A - B)}, only stored {len(B - A)}")
            f = encode(model, sp, rc, device, a.workers, a.batch)                 # features at the stored coordinates
            cos = (f * rf).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(rf, axis=1) + 1e-9)
            log(f"  features at the stored coordinates, all {len(rc)} patches: mean cosine {cos.mean():.5f}, lowest {cos.min():.5f}, largest difference {np.abs(f - rf).max():.4f}")
            ok_all &= (len(A & B) >= 0.98 * len(B)) and (len(A - B) <= 0.03 * len(B)) and cos.mean() > 0.999
        log("\nCHECK " + ("PASSED: coordinates and features match the reference files." if ok_all else "NOT PASSED."))
        return

    svs = sorted(glob.glob(os.path.join(HOLD, "svs", "**", "*.svs"), recursive=True))
    d_h5, d_co = os.path.join(HOLD, "features_h5"), os.path.join(HOLD, "coords_h5")
    d_full, d_pool = os.path.join(HOLD, "patch_cache", "full"), os.path.join(HOLD, "patch_cache", "pool%d" % POOL_N)
    for d in (d_h5, d_co, d_full, d_pool):
        os.makedirs(d, exist_ok=True)
    todo = [s for s in svs if not os.path.exists(os.path.join(d_h5, os.path.basename(s)[:-4] + ".h5"))]
    log(f"slides found: {len(svs)} | already done: {len(svs) - len(todo)} | to do now: {len(todo)}")
    n_patch, n_fail, t_loop = 0, 0, time.time()
    for i, sp in enumerate(todo, 1):
        stem = os.path.basename(sp)[:-4]; t = time.time()
        try:
            c = clam_coords(sp, d_co)          # CLAM grid
            if len(c) == 0:
                raise RuntimeError("no tissue patches found")
            f = encode(model, sp, c, device, a.workers, a.batch)
            if not np.isfinite(f).all():
                raise RuntimeError("non-finite features")
            f16 = f.astype(np.float16)
            rng = np.random.default_rng(zlib.crc32(short(stem).encode("utf-8")))   # the same slide always gets the same pool
            idx = np.arange(len(c)) if len(c) <= POOL_N else np.sort(rng.choice(len(c), POOL_N, replace=False))
            save_atomic(os.path.join(d_full, short(stem) + ".npy"), lambda p: np.save(open(p, "wb"), f16))
            save_atomic(os.path.join(d_pool, short(stem) + ".npy"), lambda p: np.save(open(p, "wb"), f16[idx]))

            def write_h5(p):
                with h5py.File(p, "w") as h:
                    h.create_dataset("coords", data=c.astype(np.int32)); h.create_dataset("features", data=f.astype(np.float32))
            save_atomic(os.path.join(d_h5, stem + ".h5"), write_h5)          # written last: marks the slide as finished
            n_patch += len(c)
            per = (time.time() - t_loop) / i
            log(f"[{i}/{len(todo)}] {stem[:23]} patches={len(c)} {time.time() - t:.0f}s | about {per * (len(todo) - i) / 3600:.1f} h left")
        except Exception as e:
            n_fail += 1
            log(f"[{i}/{len(todo)}] {stem[:23]} FAILED: {e!r}")
    done = len(glob.glob(os.path.join(d_h5, "*.h5")))
    log(f"\nfinished slides: {done} of {len(svs)} | failed this run: {n_fail} | patches this run: {n_patch}")
    log(f"Done in {(time.time() - T0) / 3600:.1f} h. Features: {d_h5}")


if __name__ == "__main__":
    main()
