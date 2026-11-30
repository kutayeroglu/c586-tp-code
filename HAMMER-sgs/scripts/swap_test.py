"""Swap test: can SGS's score tell a real FG/BG pairing from a deliberately wrong one? (see RESULTS.md)

Takes captions of consistent images (a semantic_fg_bg_blip.py CSV: id, fg_text, bg_text, sts01, label;
e.g. clean DGM4 pristine) and, for each shuffle, pairs the FG caption of every image with the BG caption
of a different, randomly chosen image (a random permutation with no fixed points). Both sets of pairs
come from the same images, so the test is free of domain differences (DGM4plus is synthetic, DGM4 real).

For each shuffle, the swapped pairs (label 1, inconsistent) and the real pairs (label 0, consistent) are
pooled, and AUROC measures how well s separates them: sklearn's roc_auc_score(labels, -s), with -s
because a low similarity should mean inconsistent. 0.5 = no separation, 1 = perfect.
Scores are computed as semantic_fg_bg_blip.py does (MiniLM embeddings, normalized, cosine, negative
cosines mapped to (cos + 1) / 2); the real pairs' recomputed scores are checked against the CSV.
Shuffle k uses the random seed --seed + k.

Usage:
  python scripts/swap_test.py results/<jobid>/semantic_blip_dgm4_pristine.csv --n_shuffles 3 --out swap.md
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def s01(cos):
    """SGS's mapping of a cosine to [0, 1] (semantic_fg_bg_blip.py)."""
    return np.where(cos < 0, (cos + 1) / 2, np.minimum(cos, 1.0))


def derangement(n, rng):
    """Random permutation with no fixed points (no image keeps its own background)."""
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def main():
    ap = argparse.ArgumentParser(description="SGS swap test on captions of consistent images")
    ap.add_argument("csv", help="semantic_fg_bg_blip.py CSV of consistent pairs")
    ap.add_argument("--n_shuffles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.55, help="Threshold for the %% Mismatch columns")
    ap.add_argument("--sts_model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default=None, help="Also write the table to this file")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype={"id": str}, keep_default_na=False)
    n_err = int(df["label"].str.startswith("ERROR").sum())
    df = df[~df["label"].str.startswith("ERROR")].reset_index(drop=True)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.sts_model, device="cpu")
    fg = model.encode(df.fg_text.tolist(), normalize_embeddings=True, batch_size=256)
    bg = model.encode(df.bg_text.tolist(), normalize_embeddings=True, batch_size=256)
    real = s01((fg * bg).sum(1))
    max_diff = float(np.max(np.abs(real - df.sts01.astype(float).to_numpy())))
    if max_diff > 1e-3:
        raise SystemExit(f"[ERR] recomputed real scores differ from the CSV's sts01 by up to {max_diff:.4f}")

    n = len(df)
    lines = [f"CSV: {args.csv} ({n} pairs, {n_err} error rows dropped); recomputed real scores match sts01 "
             f"(max difference {max_diff:.1e})",
             f"real pairs: mean s {real.mean():.3f}, % s < {args.tau}: {100 * (real < args.tau).mean():.1f}", "",
             f"| shuffle (seed) | AUROC, swapped vs real | mean s swapped | % swapped with s < {args.tau} |",
             "|---|---|---|---|"]
    aucs = []
    for k in range(args.n_shuffles):
        perm = derangement(n, np.random.default_rng(args.seed + k))
        swap = s01((fg * bg[perm]).sum(1))
        y = np.r_[np.ones(n), np.zeros(n)]           # 1 = swapped (inconsistent), 0 = real (consistent)
        auc = roc_auc_score(y, -np.r_[swap, real])   # -s: higher = more inconsistent
        aucs.append(auc)
        lines.append(f"| {k} ({args.seed + k}) | {auc:.3f} | {swap.mean():.3f} | {100 * (swap < args.tau).mean():.1f} |")
    lines += ["", f"AUROC over {args.n_shuffles} shuffles: mean {np.mean(aucs):.3f}, range {min(aucs):.3f}-{max(aucs):.3f}"]
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
