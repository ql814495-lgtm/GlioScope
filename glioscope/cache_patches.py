# -*- coding: utf-8 -*-
"""
cache_patches.py
One pass over the CONCH patch-feature files (.h5) of the cohort slides. For every slide it writes

  patch_cache\\pool16384\\<slide>.npy   up to 16,384 randomly chosen patches (float16), used for training:
                                       each epoch draws 4,096 patches from this pool
  patch_cache\\pool16384\\<slide>_idx.npy   row numbers of the chosen patches in the original file
  patch_cache\\full\\<slide>.npy        all patches (float16), used for testing and attention maps

The .npy files read in well under a second, so training no longer waits for the .h5 files.
The script can be stopped and started again; slides already done are skipped.

Run:
  python <project folder>\\glioscope\\cache_patches.py
"""
import os, sys, glob, time, zlib, shutil
import numpy as np
import pandas as pd
import h5py

BASE = os.environ.get("GLIOSCOPE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
IMG_DIR = os.environ.get("GLIOSCOPE_H5", os.path.join(BASE, "h5_files", "h5_files"))
SLIDES = os.path.join(BASE, "glioscope", "dataset_v2", "fold0", "slide_split_summary.csv")
CACHE = os.environ.get("GLIOSCOPE_CACHE", os.path.join(BASE, "glioscope", "patch_cache"))
POOL_N = 16384
SAVE_FULL = os.environ.get("GLIOSCOPE_SAVE_FULL", "1") == "1"
NEED_GB = (60 if SAVE_FULL else 15) if os.environ.get("GLIOSCOPE_TEST") != "1" else 0
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def short(s):
    return os.path.basename(str(s)).split(".")[0]


def read_img(path):
    with h5py.File(path, "r") as f:
        for k in ["features", "feats", "resnet_features"]:
            if k in f.keys():
                return np.asarray(f[k][:], dtype=np.float32)
        for k in f.keys():
            if len(f[k].shape) == 2 and f[k].shape[1] > 2:
                return np.asarray(f[k][:], dtype=np.float32)
    raise RuntimeError("no 2-D feature dataset in " + path)


def save_npy(path, arr):
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)          # a file with its final name is always complete


if not os.path.exists(SLIDES):
    raise SystemExit("missing " + SLIDES + "  (run build_dataset.py first)")
pool_dir, full_dir = os.path.join(CACHE, "pool%d" % POOL_N), os.path.join(CACHE, "full")
os.makedirs(pool_dir, exist_ok=True)
if SAVE_FULL:
    os.makedirs(full_dir, exist_ok=True)
free_gb = shutil.disk_usage(CACHE).free / 1e9
if free_gb < NEED_GB:
    raise SystemExit("only %.0f GB free where the cache goes (%s); about %d GB are needed" % (free_gb, CACHE, NEED_GB))

slides = sorted(set(short(s) for s in pd.read_csv(SLIDES).slide_id))
img_map = {short(p): p for p in glob.glob(os.path.join(IMG_DIR, "**", "*.h5"), recursive=True)}
missing = [s for s in slides if s not in img_map]
log("cohort slides: %d | feature files found: %d | without a feature file: %d" % (len(slides), len(slides) - len(missing), len(missing)))


def done(s):
    ok = os.path.exists(os.path.join(pool_dir, s + ".npy")) and os.path.exists(os.path.join(pool_dir, s + "_idx.npy"))
    return ok and (not SAVE_FULL or os.path.exists(os.path.join(full_dir, s + ".npy")))


todo = [s for s in slides if s in img_map and not done(s)]
log("already cached: %d | to do now: %d | cache folder: %s" % (len(slides) - len(missing) - len(todo), len(todo), CACHE))

rows, n_fail, t_loop = [], 0, time.time()
for i, s in enumerate(todo, 1):
    t = time.time()
    try:
        x = read_img(img_map[s])
        if not np.isfinite(x).all():
            raise RuntimeError("non-finite values in the feature file")
        n = x.shape[0]
        rng = np.random.default_rng(zlib.crc32(s.encode("utf-8")))      # the same slide always gets the same pool
        idx = np.arange(n) if n <= POOL_N else np.sort(rng.choice(n, POOL_N, replace=False))
        x16 = x.astype(np.float16)
        if SAVE_FULL:
            save_npy(os.path.join(full_dir, s + ".npy"), x16)
        save_npy(os.path.join(pool_dir, s + "_idx.npy"), idx.astype(np.int32))
        save_npy(os.path.join(pool_dir, s + ".npy"), x16[idx])
        err = float(np.abs(x16[idx].astype(np.float32) - x[idx]).max())
        per = (time.time() - t_loop) / i
        log("[%d/%d] %s patches=%d pool=%d dim=%d  %.0fs  float16 max error %.1e  | about %.1f h left"
            % (i, len(todo), s, n, len(idx), x.shape[1], time.time() - t, err, per * (len(todo) - i) / 3600))
    except Exception as e:
        n_fail += 1
        log("[%d/%d] %s FAILED: %r" % (i, len(todo), s, e))

# manifest of everything cached so far
for s in slides:
    p = os.path.join(pool_dir, s + ".npy")
    if os.path.exists(p) and os.path.exists(os.path.join(pool_dir, s + "_idx.npy")):
        a = np.load(p, mmap_mode="r")
        row = {"slide": s, "pool_patches": a.shape[0], "dim": a.shape[1], "total_patches": np.nan}
        f = os.path.join(full_dir, s + ".npy")
        if os.path.exists(f):
            row["total_patches"] = np.load(f, mmap_mode="r").shape[0]
        rows.append(row)
man = pd.DataFrame(rows)
man.to_csv(os.path.join(CACHE, "cache_manifest.csv"), index=False)
log("\ncached slides: %d of %d | failed this run: %d | no feature file: %d" % (len(man), len(slides), n_fail, len(missing)))
if len(man):
    log("patches per slide: median %d, smallest %d, largest %d | slides with fewer than %d patches: %d"
        % (man.total_patches.median(), man.total_patches.min(), man.total_patches.max(), POOL_N, int((man.total_patches < POOL_N).sum())))
if missing:
    pd.Series(missing, name="slide").to_csv(os.path.join(CACHE, "slides_without_feature_file.csv"), index=False)
    log("slides without a feature file are listed in slides_without_feature_file.csv")
log("Done in %.0fs. Cache folder: %s" % (time.time() - T0, CACHE))
