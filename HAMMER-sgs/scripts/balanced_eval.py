"""SGS on balanced data: how well does s separate inconsistent from consistent pairs? (see RESULTS.md)

Takes two semantic_fg_bg_blip.py CSVs (or degrade.sh <dataset>/clean.csv files): positives (inconsistent,
e.g. DGM4plus) and negatives (consistent, e.g. DGM4 pristine). Reports, per class, N, s mean±sd, median
and % labelled Mismatch at tau; then AUROC of -s (low similarity = inconsistent) with a bootstrap 95% CI
(each class resampled with replacement; --n_boot resamples, --seed), the rates at tau, and the best
balanced accuracy and F1 over all thresholds on this same data (in-sample, so optimistic).

Usage:
  python scripts/balanced_eval.py --pos results/49469599/semantic_blip_all.csv \
      --neg results/49539350/semantic_blip_dgm4_pristine.csv [--out balanced.md]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def read_scores(path):
    df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    err = df["label"].str.startswith("ERROR")
    return df.loc[~err, "sts01"].astype(float).to_numpy(), int(err.sum())


def auroc(pos, neg):
    """AUROC of -score with positives = label 1 (low score = positive)."""
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], -np.r_[pos, neg])


def auroc_ci(pos, neg, n_boot=2000, seed=0):
    """Percentile 95% CI; each class resampled with replacement (positives first, then negatives)."""
    rng = np.random.default_rng(seed)
    b = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    return np.percentile(b, [2.5, 97.5])


def best_thresholds(pos, neg):
    """Best balanced accuracy and F1 of (s < t) over all thresholds t (midpoints between sorted scores)."""
    v = np.unique(np.r_[pos, neg])
    t = np.concatenate([[v[0] - 1e-6], (v[:-1] + v[1:]) / 2, [v[-1] + 1e-6]])
    tp = np.searchsorted(np.sort(pos), t)          # positives with s < t
    fp = np.searchsorted(np.sort(neg), t)          # negatives with s < t
    fn = len(pos) - tp
    bal = (tp / len(pos) + 1 - fp / len(neg)) / 2
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return (bal.max(), t[bal.argmax()]), (f1.max(), t[f1.argmax()])


def main():
    ap = argparse.ArgumentParser(description="SGS on balanced data: positives vs negatives")
    ap.add_argument("--pos", required=True, help="CSV of inconsistent pairs")
    ap.add_argument("--neg", required=True, help="CSV of consistent pairs")
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pos, pe = read_scores(args.pos)
    neg, ne = read_scores(args.neg)
    a = auroc(pos, neg)
    lo, hi = auroc_ci(pos, neg, args.n_boot, args.seed)
    tpr, fpr = (pos < args.tau).mean(), (neg < args.tau).mean()
    tp, fp, fn = (pos < args.tau).sum(), (neg < args.tau).sum(), (pos >= args.tau).sum()
    (bal, tb), (f1b, tf) = best_thresholds(pos, neg)
    L = [f"positives: {args.pos} ({pe} error rows dropped)", f"negatives: {args.neg} ({ne} error rows dropped)", "",
         f"| | N | s mean±sd | median | % Mismatch at τ = {args.tau} |", "|---|---|---|---|---|"]
    for name, s in (("positives (inconsistent)", pos), ("negatives (consistent)", neg)):
        L.append(f"| {name} | {len(s)} | {s.mean():.3f}±{s.std(ddof=1):.3f} | {np.median(s):.3f} | {100 * (s < args.tau).mean():.1f} |")
    L += ["",
          f"AUROC {a:.3f}, 95% CI [{lo:.3f}, {hi:.3f}] (bootstrap, {args.n_boot} resamples, seed {args.seed})",
          f"at τ = {args.tau}: TPR {tpr:.3f}, FPR {fpr:.3f}, precision {tp / max(tp + fp, 1):.3f}, "
          f"balanced accuracy {(tpr + 1 - fpr) / 2:.3f}, F1 {2 * tp / (2 * tp + fp + fn):.3f}",
          f"best over all thresholds (in-sample): balanced accuracy {bal:.3f} at τ = {tb:.3f}; F1 {f1b:.3f} at τ = {tf:.3f}"]
    text = "\n".join(L)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
