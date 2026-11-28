"""Degrade FG and/or BG crops inside their masks (see PLAN.md, "Degradations").

Reads <crops_dir>/{fg,bg}/<id>.png and the masks written by make_fg_bg_crops_yolo.py --save_masks
(<crops_dir>/masks/{fg,bg}/<id>.png, 255 = image content), and writes degraded crops to
<out_dir>/{fg,bg}/<id>.png (lossless PNG) plus <out_dir>/condition.json.

Only pixels inside the mask change; pixels outside stay black (checked for every image):
  blur   Gaussian, masked normalized convolution blur(img*m)/blur(m), so the black area
         isn't smeared into the content. Parameter: sigma in pixels.
  noise  additive Gaussian noise on 0-255, inside the mask, clipped. Parameter: std.
  warp   smooth random displacement field (Gaussian-filtered noise) applied to the crop and its
         mask together, reflecting at the frame edges; the warped mask is written to
         <out_dir>/masks/<side>/. Parameter: max displacement along each axis (x or y), as a
         fraction of the shorter side; a pixel can move up to sqrt(2) times that diagonally.

Seeds: each image's seed comes from (id, side, degradation, level), not from which sides a
condition degrades. So a degraded FG crop is the same in "FG only" and "both", and its caption
can be reused: each degradation x level needs one degraded FG set and one degraded BG set, and the
FG-only / BG-only / both conditions are pairings of these with the clean crops at scoring time.

Usage:
    python scripts/degrade_crops.py --crops_dir crops/all --out_dir degraded/all/blur_2 \
        --degradation blur --level 2 [--sides fg bg] [--param 2.5] [--ids_file pilot_ids.txt | --limit 200]
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np

# Starting points from PLAN.md, to be tuned in the pilot (--param overrides a level's value)
LEVELS = {
    "blur": {1: 1.0, 2: 2.0, 3: 4.0},      # sigma (px)
    "noise": {1: 10.0, 2: 25.0, 3: 50.0},  # std on 0-255
    "warp": {1: 0.02, 2: 0.05, 3: 0.10},   # max displacement per axis / shorter side
}
WARP_SMOOTH_FRAC = 0.1  # smoothing sigma of the warp field, as a fraction of the shorter side


def image_seed(iid, side, degradation, level):
    key = f"{iid}|{side}|{degradation}|{level}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def blur(img, m, sigma):
    mf = m.astype(np.float32)[..., None]
    num = cv2.GaussianBlur(img.astype(np.float32) * mf, (0, 0), sigma)
    den = cv2.GaussianBlur(mf[..., 0], (0, 0), sigma)[..., None]
    out = np.where(mf > 0, num / np.maximum(den, 1e-6), 0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), m


def noise(img, m, std, rng):
    out = img.astype(np.float32) + rng.normal(0.0, std, img.shape).astype(np.float32)
    out = np.where(m[..., None], np.clip(np.rint(out), 0, 255), 0)
    return out.astype(np.uint8), m


def warp(img, m, amp_frac, rng):
    h, w = m.shape
    short = min(h, w)
    smooth = max(1.0, WARP_SMOOTH_FRAC * short)
    field = [cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), smooth) for _ in range(2)]
    peak = max(float(np.abs(field[0]).max()), float(np.abs(field[1]).max()), 1e-6)
    dx, dy = (f * (amp_frac * short / peak) for f in field)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + dx, gy + dy
    # Reflect at the frame edges (image and mask alike): a constant border would pull black strips
    # into the crop along its edges, a side effect a captioner could describe
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m2 = cv2.remap(m.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101) > 0
    out[~m2] = 0
    return out, m2


def main():
    ap = argparse.ArgumentParser(description="Degrade FG/BG crops inside their masks")
    ap.add_argument("--crops_dir", required=True, help="Folder with fg/, bg/ and masks/{fg,bg}/")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--degradation", required=True, choices=sorted(LEVELS))
    ap.add_argument("--level", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--param", type=float, default=None, help="Override the level's parameter value")
    ap.add_argument("--sides", nargs="+", default=["fg", "bg"], choices=["fg", "bg"])
    ap.add_argument("--ids_file", default=None,
                    help="Only these ids (one per line), e.g. the pilot sample shared by all conditions")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only a random sample of N ids (fixed --sample_seed), for quick tests. Not the first N: "
                         "sorted ids group by class (DGM4plus origin ids all start with 100)")
    ap.add_argument("--sample_seed", type=int, default=0)
    args = ap.parse_args()

    crops = Path(args.crops_dir); out = Path(args.out_dir)
    param = args.param if args.param is not None else LEVELS[args.degradation][args.level]
    ids = sorted(p.stem for p in (crops / "fg").glob("*.png"))
    if args.ids_file:
        wanted = {l.strip() for l in open(args.ids_file, encoding="utf-8") if l.strip()}
        missing = wanted - set(ids)
        if missing:
            raise SystemExit(f"[ERR] {len(missing)} ids from {args.ids_file} have no crop, e.g. {sorted(missing)[:3]}")
        ids = sorted(wanted)
    if args.limit:
        ids = sorted(random.Random(args.sample_seed).sample(ids, min(args.limit, len(ids))))

    for side in args.sides:
        (out / side).mkdir(parents=True, exist_ok=True)
        if args.degradation == "warp":
            (out / "masks" / side).mkdir(parents=True, exist_ok=True)
        for iid in ids:
            img = cv2.imread(str(crops / side / f"{iid}.png"), cv2.IMREAD_COLOR)
            m = cv2.imread(str(crops / "masks" / side / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
            if img is None or m is None:
                raise SystemExit(f"[ERR] missing crop or mask for {side}/{iid}")
            m = m > 0
            if img[~m].any():
                raise SystemExit(f"[ERR] {side}/{iid}: crop has content outside its mask")
            rng = np.random.default_rng(image_seed(iid, side, args.degradation, args.level))
            if args.degradation == "blur":
                res, m_out = blur(img, m, param)
            elif args.degradation == "noise":
                res, m_out = noise(img, m, param, rng)
            else:
                res, m_out = warp(img, m, param, rng)
            if res[~m_out].any():
                raise SystemExit(f"[ERR] {side}/{iid}: degraded crop has content outside its mask")
            cv2.imwrite(str(out / side / f"{iid}.png"), res)
            if args.degradation == "warp":
                cv2.imwrite(str(out / "masks" / side / f"{iid}.png"), m_out.astype(np.uint8) * 255)

    cond = {
        "degradation": args.degradation, "level": args.level, "param": param,
        "param_meaning": {"blur": "sigma (px)", "noise": "std (0-255)",
                          "warp": "max displacement per axis / shorter side"}[args.degradation],
        "warp_smooth_frac": WARP_SMOOTH_FRAC if args.degradation == "warp" else None,
        "sides": args.sides, "n_ids": len(ids), "crops_dir": str(crops),
        "ids_file": args.ids_file, "limit": args.limit, "sample_seed": args.sample_seed if args.limit else None,
        "seed": "sha256(id|side|degradation|level)",
    }
    with open(out / "condition.json", "w", encoding="utf-8") as f:
        json.dump(cond, f, indent=2)
    print(f"[done] {args.degradation} level {args.level} (param {param}) on {args.sides}: {len(ids)} ids -> {out}")


if __name__ == "__main__":
    main()
