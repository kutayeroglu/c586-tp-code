"""Evaluate vqa_consistency.py results: AUROC of each yes/no question (see RESULTS.md).

Reads vqa_<pos>.csv and vqa_<neg>.csv from a vqa.sh job folder. The score is p_yes (high = consistent),
so AUROC is computed on -p_yes with the positives (inconsistent) as label 1, like SGS's s; below 0.5
means the question points the wrong way. Ids are split into calibration / evaluation parts exactly as
eval_degradation.py does (calib_split: --calib_frac of each dataset's ids, --seed), so a question can
be chosen on the calibration part and reported on the evaluation part, and the numbers are comparable
with the degradation pilot. CIs: bootstrap as in balanced_eval.py.

--compare takes eval_degradation.py output folders (with pairs.csv) and adds SGS's clean AUROC on the
same evaluation pairs.

Usage:
  python scripts/eval_vqa.py results/<vqa jobid> [--compare eval/C0 eval/C2 ...] [--out vqa.md]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from balanced_eval import auroc, auroc_ci
from eval_degradation import calib_split


def main():
    ap = argparse.ArgumentParser(description="AUROC of the BLIP2 yes/no questions")
    ap.add_argument("job_dir", help="vqa.sh results folder (vqa_<pos>.csv, vqa_<neg>.csv)")
    ap.add_argument("--pos", default="all")
    ap.add_argument("--neg", default="dgm4_pristine")
    ap.add_argument("--calib_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0, help="Calibration split and bootstrap")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--compare", nargs="*", default=[], help="eval_degradation.py output folders")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.job_dir)
    parts = []
    for ds, label in ((args.pos, 1), (args.neg, 0)):
        df = pd.read_csv(d / f"vqa_{ds}.csv", dtype={"id": str})
        df["dataset"], df["label"] = ds, label
        parts.append(df)
    v = pd.concat(parts, ignore_index=True)
    calib = calib_split(v[["dataset", "id"]].drop_duplicates(), args.calib_frac, args.seed)
    v["is_eval"] = [(a, b) not in calib for a, b in zip(v.dataset, v.id)]
    prompts = __import__("json").load(open(d / f"vqa_{args.pos}.csv.json", encoding="utf-8"))["prompts"]

    n_cal = (~v[v.prompt_id == v.prompt_id.min()].is_eval).sum()
    L = [f"VQA results: {d}; calibration {n_cal} pairs, evaluation {len(v[v.prompt_id == v.prompt_id.min()]) - n_cal} "
         f"pairs (calib_frac {args.calib_frac}, seed {args.seed}); AUROC of -p_yes, 95% CI ({args.n_boot} resamples)", "",
         "| question | prompt | calibration AUROC | evaluation AUROC [CI] | mean p_yes pos / neg | answers 'no' pos / neg |",
         "|---|---|---|---|---|---|"]
    for pid, g in v.groupby("prompt_id"):
        c, e = g[~g.is_eval], g[g.is_eval]
        cp, cn = c[c.label == 1].p_yes.to_numpy(), c[c.label == 0].p_yes.to_numpy()
        ep, en = e[e.label == 1].p_yes.to_numpy(), e[e.label == 0].p_yes.to_numpy()
        lo, hi = auroc_ci(ep, en, args.n_boot, args.seed)
        no_p = 100 * (e[e.label == 1].answer == "no").mean(); no_n = 100 * (e[e.label == 0].answer == "no").mean()
        L.append(f"| Q{pid} | {prompts[str(pid)]} | {auroc(cp, cn):.3f} | {auroc(ep, en):.3f} [{lo:.3f}, {hi:.3f}] "
                 f"| {ep.mean():.3f} / {en.mean():.3f} | {no_p:.0f}% / {no_n:.0f}% |")
    if args.compare:
        L += ["", "SGS on the same evaluation pairs (clean):", "", "| captioner | evaluation AUROC [CI] |", "|---|---|"]
        keys = set(zip(v[v.is_eval].dataset, v[v.is_eval].id))
        for f in args.compare:
            p = pd.read_csv(Path(f) / "pairs.csv", dtype={"id": str})
            p = p[p.condition == "clean"]
            p = p[[k in keys for k in zip(p.dataset, p.id)]]
            sp, sn = p[p.label == 1].s.to_numpy(), p[p.label == 0].s.to_numpy()
            lo, hi = auroc_ci(sp, sn, args.n_boot, args.seed)
            L.append(f"| {p.captioner.iloc[0]} ({f}) | {auroc(sp, sn):.3f} [{lo:.3f}, {hi:.3f}] |")
    text = "\n".join(L)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
