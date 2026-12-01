"""Evaluate llm_judge.py (or train_cross_encoder.py score) results against SGS's cosine on the same pairs (see RESULTS.md).

Takes the judge CSVs of a positive set (inconsistent, e.g. DGM4plus) and a negative set (consistent,
e.g. DGM4 pristine; with swapped versions if llm_judge.py was run with --swap_shuffles). Per prompt:
  - balanced AUROC, positives vs real negatives, with a bootstrap 95% CI (as balanced_eval.py);
    SGS's cosine s on the same pairs is reported alongside;
  - with --calib: AUROC on the calibration and evaluation parts of eval_degradation.py's split
    (--calib_frac, --seed), so a prompt can be chosen on calibration pairs only;
  - swap test: AUROC of the real negatives vs each swapped version (as swap_test.py; swap k uses seed k).
AUROC is computed on -p_yes (and -s) with the inconsistent pairs as label 1: 0.5 = no separation.

Usage:
  python scripts/eval_judge.py --pos judge_C0pilot_pos.csv --neg judge_C0pilot_neg.csv --calib [--out x.md]
"""
import argparse

import numpy as np
import pandas as pd

from balanced_eval import auroc, auroc_ci
from eval_degradation import calib_split


def main():
    ap = argparse.ArgumentParser(description="Evaluate a caption judge (llm_judge.py or train_cross_encoder.py) vs SGS's cosine")
    ap.add_argument("--pos", required=True)
    ap.add_argument("--neg", required=True)
    ap.add_argument("--calib", action="store_true", help="Also report calibration / evaluation AUROC")
    ap.add_argument("--calib_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default="FlanT5 p_yes", help="Row label of the judge (e.g. 'cross-encoder p')")
    ap.add_argument("--prompt_label", default="P{pid}", help="Prompt column; '{pid}' is the prompt id")
    args = ap.parse_args()

    pos = pd.read_csv(args.pos, dtype={"id": str, "bg_id": str}); pos["dataset"] = "all"
    neg = pd.read_csv(args.neg, dtype={"id": str, "bg_id": str}); neg["dataset"] = "dgm4_pristine"
    real_p, real_n = pos[pos.set == "real"], neg[neg.set == "real"]
    swaps = sorted(s for s in neg.set.unique() if s != "real")
    if args.calib:
        keys = pd.concat([real_p, real_n])[["dataset", "id"]].drop_duplicates()
        calib = calib_split(keys, args.calib_frac, args.seed)

    def part(df, ev):
        m = np.array([((d, i) not in calib) == ev for d, i in zip(df.dataset, df.id)])
        return df[m]

    head = "| score | prompt | balanced AUROC [CI] |"
    if args.calib:
        head += " calibration AUROC | evaluation AUROC [CI] |"
    head += "".join(f" swap AUROC {s} |" for s in swaps)
    L = [f"positives: {args.pos} ({real_p.id.nunique()} pairs); negatives: {args.neg} ({real_n.id.nunique()} pairs, "
         f"{len(swaps)} swapped versions); AUROC of -score, inconsistent = 1; CIs: bootstrap {args.n_boot}", "",
         head, "|" + "---|" * (head.count("|") - 1)]

    def row(name, prompt, sp, sn, col, sw):
        a = auroc(sp[col].to_numpy(), sn[col].to_numpy()); lo, hi = auroc_ci(sp[col].to_numpy(), sn[col].to_numpy(), args.n_boot, args.seed)
        r = f"| {name} | {prompt} | {a:.3f} [{lo:.3f}, {hi:.3f}] |"
        if args.calib:
            cp, cn, ep, en = part(sp, False), part(sn, False), part(sp, True), part(sn, True)
            elo, ehi = auroc_ci(ep[col].to_numpy(), en[col].to_numpy(), args.n_boot, args.seed)
            r += f" {auroc(cp[col].to_numpy(), cn[col].to_numpy()):.3f} | {auroc(ep[col].to_numpy(), en[col].to_numpy()):.3f} [{elo:.3f}, {ehi:.3f}] |"
        r += "".join(f" {v} |" for v in sw)
        return r

    p0 = real_p[real_p.prompt_id == real_p.prompt_id.min()]; n0 = real_n[real_n.prompt_id == real_n.prompt_id.min()]
    L.append(row("SGS cosine s", "–", p0, n0, "s", ["see swap_test.py"] * len(swaps)))
    for pid in sorted(real_p.prompt_id.unique()):
        sp, sn = real_p[real_p.prompt_id == pid], real_n[real_n.prompt_id == pid]
        sw = []
        for s in swaps:
            ss = neg[(neg.set == s) & (neg.prompt_id == pid)]
            sw.append(f"{auroc(ss.p_yes.to_numpy(), sn.p_yes.to_numpy()):.3f}")
        L.append(row(args.name, args.prompt_label.format(pid=pid), sp, sn, "p_yes", sw))
    text = "\n".join(L)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
