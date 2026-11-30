"""Evaluate the degradation grid for one captioner (see PLAN.md, "Metrics" and "Progress" 9a-9g).

Reads the results of slurm_scripts/mn5/degrade.sh: one or more job folders, each with manifest.json and
<dataset>/<condition>.csv (semantic_fg_bg_blip.py's columns: id, fg_path, bg_path, fg_text, bg_text,
sts01, label). The grid of one captioner may be spread over several jobs (e.g. one per dataset); a
(dataset, condition) found in two jobs is an error, as is a mix of captioner settings.

9a, load and pair: every row of a condition is joined by id with the same dataset's clean row, and gets
the true label: 1 for the positives (DGM4plus, every pair inconsistent), 0 for the negatives (DGM4
pristine). SGS predicts 1 (inconsistent) when s < tau. Rows with an ERROR label (no score) are dropped
and counted, and so is a row whose clean row is an error, since every comparison against clean is paired.

9b, detection, per condition on the pooled set (positives + negatives):
  - AUROC of -s (lower similarity = inconsistent); threshold-free.
  - Acc / F1 at tau = 0.55 (the paper's threshold), on all pairs.
  - Acc / F1 at tau*: the ids of each dataset are split 20 / 80 (calibration / evaluation, fixed seed);
    tau* maximises F1 on the clean calibration pairs (ties: the lowest tau), then is frozen and every
    condition is scored on the evaluation pairs.
  - One-class Table 1 numbers on the positives alone (as scripts/score_sgs.py, but without error rows).
9c, paired bootstrap 95% CIs (percentile, --n_boot resamples, ids resampled within each dataset, the same
    resampled ids for the condition and clean): delta AUROC, delta F1 at 0.55 and at tau*, mean delta s
    per class.
9d, decisions and scores, against the same captioner on clean data:
  - flip rate overall, per class and per direction (Match->Mismatch, Mismatch->Match), at 0.55 and tau*;
  - exact McNemar test on correctness (pairs right on clean and wrong degraded vs the reverse), at tau*;
  - score shift delta s = s(degraded) - s(clean): mean per class (CI from 9c), and box plots per
    degradation (score_shift_<degradation>.png).
9e, leakage: share of captions with a quality word or a mask word (fixed lists below, whole words,
    case-insensitive, plural "s" allowed), per side and class; flip rate at tau* by where the quality
    words are in the degraded captions: neither, one, or both captions.

Writes to --out_dir: pairs.csv (9a), load_report.txt, metrics.csv (one row per condition, every
number), leakage.csv (per condition and class), metrics.md (the main tables), score_shift_*.png.

Usage:
  python scripts/eval_degradation.py --results results/<jobid> [results/<jobid> ...] --out_dir eval/C0
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

COND_RE = re.compile(r"^(blur|noise|warp)([123])_(fg|bg|both)$")

# PLAN.md, "Quality-term leakage"
QUALITY_TERMS = ["blurry", "blur", "blurred", "out of focus", "fuzzy", "noisy", "noise", "grainy", "grain",
                 "static", "pixelated", "distorted", "warped", "wavy", "low quality", "low resolution",
                 "poor quality", "artifact"]
MASK_TERMS = ["black background", "dark background", "silhouette", "silhouetted", "shadow"]


def term_regex(terms):
    return re.compile(r"\b(?:" + "|".join(re.escape(t) + "s?" for t in terms) + r")\b", re.IGNORECASE)


QUALITY_RE, MASK_RE = term_regex(QUALITY_TERMS), term_regex(MASK_TERMS)


# ---------------------------------------------------------------- 9a: load and pair
def parse_condition(cond):
    """'clean' -> ('clean', 0, 'none'); 'blur2_fg' -> ('blur', 2, 'fg')."""
    if cond == "clean":
        return "clean", 0, "none"
    m = COND_RE.match(cond)
    if not m:
        raise ValueError(f"unknown condition name: {cond}")
    return m.group(1), int(m.group(2)), m.group(3)


def load_jobs(job_dirs):
    """Manifests and CSV paths of the given degrade.sh job folders, for one captioner."""
    manifests, files = [], {}
    for d in map(Path, job_dirs):
        man = json.load(open(d / "manifest.json", encoding="utf-8"))
        manifests.append((d, man))
        for ds in man["datasets"]:
            for cond in man["conditions"]:
                key = (ds, cond)
                if key in files:
                    raise SystemExit(f"[ERR] {ds}/{cond} is in both {files[key].parent.parent} and {d}")
                p = d / ds / f"{cond}.csv"
                if not p.exists():
                    raise SystemExit(f"[ERR] {p} is listed in the manifest but missing")
                files[key] = p
    caps = {(m["captioner"], tuple(m["caption_args"])) for _, m in manifests}
    if len(caps) != 1:
        raise SystemExit(f"[ERR] the jobs used different captioner settings: {caps}")
    return manifests, files


def read_condition(path):
    df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    err = df["label"].str.startswith("ERROR")
    df = df[~err].copy()
    df["s"] = df["sts01"].astype(float)
    df["pred"] = (df["label"] == "Mismatch").astype(int)
    return df[["id", "s", "pred", "fg_text", "bg_text"]], int(err.sum())


def build_pairs(files, pos, neg):
    """Long table: one row per (dataset, condition, id), joined with the clean row of that id."""
    label_of = {pos: 1, neg: 0}
    rows, report = [], []
    for ds in (pos, neg):
        conds = sorted(c for d, c in files if d == ds)
        if "clean" not in conds:
            raise SystemExit(f"[ERR] no clean condition for {ds}")
        clean, _ = read_condition(files[(ds, "clean")])
        clean = clean.rename(columns={c: f"{c}_clean" for c in ("s", "pred", "fg_text", "bg_text")})
        for cond in conds:
            df, n_err = read_condition(files[(ds, cond)])
            n_rows = len(df) + n_err
            df = df.merge(clean, on="id", how="inner")  # drops ids whose clean row is an error
            deg, lvl, tgt = parse_condition(cond)
            df.insert(0, "dataset", ds)
            df.insert(1, "label", label_of[ds])
            df.insert(2, "condition", cond)
            df.insert(3, "degradation", deg)
            df.insert(4, "level", lvl)
            df.insert(5, "target", tgt)
            rows.append(df)
            report.append((ds, cond, n_rows, n_err, n_rows - n_err - len(df), len(df)))
    pairs = pd.concat(rows, ignore_index=True)
    for ds in (pos, neg):  # every condition of a dataset should cover the same ids
        sizes = pairs[pairs.dataset == ds].groupby("condition")["id"].nunique()
        if sizes.nunique() > 1:
            print(f"[warn] {ds}: conditions cover different numbers of ids: {sizes.to_dict()}")
    return pairs, report


def condition_order(conds):
    def key(c):
        deg, lvl, tgt = parse_condition(c)
        return (deg != "clean", deg, lvl, ["none", "fg", "bg", "both"].index(tgt))
    return sorted(conds, key=key)


# ---------------------------------------------------------------- 9b: detection
def auroc(y, s):
    """AUROC of -s for label 1 (Mann-Whitney U with average ranks for ties)."""
    r = rankdata(-s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def acc_f1(y, pred):
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return float(np.mean(pred == y)), float(f1)


def choose_tau(y, s):
    """tau maximising F1 of (s < tau); candidates are midpoints between sorted scores (ties: lowest)."""
    v = np.unique(s)
    cands = np.concatenate([[v[0] - 1e-6], (v[:-1] + v[1:]) / 2, [v[-1] + 1e-6]])
    f1s = [acc_f1(y, (s < t).astype(int))[1] for t in cands]
    return float(cands[int(np.argmax(f1s))])


def calib_split(pairs, frac, seed):
    """Set of (dataset, id) in the calibration part: frac of each dataset's ids, fixed seed."""
    calib = set()
    rng = np.random.default_rng(seed)
    for ds in sorted(pairs.dataset.unique()):
        ids = np.array(sorted(pairs.loc[pairs.dataset == ds, "id"].unique()))
        calib |= {(ds, i) for i in rng.choice(ids, size=int(round(frac * len(ids))), replace=False)}
    return calib


def one_class(s, pred):
    acc = float(np.mean(pred)); f1 = 2 * acc / (1 + acc) if acc > 0 else 0.0
    return {"oc_n": len(s), "oc_s_mean": float(np.mean(s)), "oc_s_sd": float(np.std(s, ddof=1)),
            "oc_s_median": float(np.median(s)), "oc_acc": acc, "oc_f1": f1}


# ---------------------------------------------------------------- 9c: bootstrap
def bootstrap(c, n_boot, tau, tau_star, seed):
    """Percentile 95% CIs of condition - clean, ids resampled within each dataset (paired)."""
    rng = np.random.default_rng(seed)
    y = c["label"].to_numpy(); s = c["s"].to_numpy(); s0 = c["s_clean"].to_numpy(); ev = c["is_eval"].to_numpy()
    groups = [np.flatnonzero(y == 1), np.flatnonzero(y == 0)]
    stats = {k: [] for k in ("d_auroc", "d_f1_tau", "d_f1_tau_star", "d_s_pos", "d_s_neg")}
    for _ in range(n_boot):
        g1, g0 = (rng.choice(g, size=len(g), replace=True) for g in groups)
        idx = np.concatenate([g1, g0])
        yy, ss, s00 = y[idx], s[idx], s0[idx]
        stats["d_auroc"].append(auroc(yy, ss) - auroc(yy, s00))
        stats["d_f1_tau"].append(acc_f1(yy, (ss < tau).astype(int))[1] - acc_f1(yy, (s00 < tau).astype(int))[1])
        e = ev[idx]
        stats["d_f1_tau_star"].append(acc_f1(yy[e], (ss[e] < tau_star).astype(int))[1]
                                      - acc_f1(yy[e], (s00[e] < tau_star).astype(int))[1])
        stats["d_s_pos"].append(np.mean(s[g1] - s0[g1]))
        stats["d_s_neg"].append(np.mean(s[g0] - s0[g0]))
    out = {}
    for k, v in stats.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[f"{k}_lo"], out[f"{k}_hi"] = float(lo), float(hi)
    return out


# ---------------------------------------------------------------- 9d: flips, McNemar
def flips(y, pred, pred0):
    out = {"flip": float(np.mean(pred != pred0))}
    for cls, name in ((1, "pos"), (0, "neg")):
        m = y == cls
        out[f"flip_{name}"] = float(np.mean(pred[m] != pred0[m]))
        out[f"flip_{name}_to_mismatch"] = float(np.mean((pred0[m] == 0) & (pred[m] == 1)))
        out[f"flip_{name}_to_match"] = float(np.mean((pred0[m] == 1) & (pred[m] == 0)))
    return out


def mcnemar(y, pred, pred0):
    ok, ok0 = pred == y, pred0 == y
    b = int(np.sum(ok0 & ~ok)); c = int(np.sum(~ok0 & ok))  # broken by degradation, fixed by it
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"mcnemar_broken": b, "mcnemar_fixed": c, "mcnemar_p": float(p)}


# ---------------------------------------------------------------- 9e: leakage
def leakage(pairs, tau_star):
    rows = []
    for (cond, label), g in pairs.groupby(["condition", "label"], sort=False):
        qf = g.fg_text.str.contains(QUALITY_RE); qb = g.bg_text.str.contains(QUALITY_RE)
        mf = g.fg_text.str.contains(MASK_RE); mb = g.bg_text.str.contains(MASK_RE)
        n_q = qf.astype(int) + qb.astype(int)
        flip = (g.s < tau_star) != (g.s_clean < tau_star)
        r = {"condition": cond, "label": label, "n": len(g),
             "quality_fg": qf.mean(), "quality_bg": qb.mean(), "quality_any": (qf | qb).mean(),
             "mask_fg": mf.mean(), "mask_bg": mb.mean(), "mask_any": (mf | mb).mean()}
        for k, name in ((0, "neither"), (1, "one"), (2, "both")):
            sel = n_q == k
            r[f"n_quality_{name}"] = int(sel.sum())
            r[f"flip_quality_{name}"] = float(flip[sel].mean()) if sel.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- output
def plot_shift(pairs, out, captioner):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    deg_rows = pairs[pairs.degradation != "clean"]
    for deg, g in deg_rows.groupby("degradation"):
        conds = condition_order(g.condition.unique())
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for ax, (label, name) in zip(axes, ((1, "positives (DGM4plus)"), (0, "negatives (DGM4 pristine)"))):
            data = [(g[(g.condition == c) & (g.label == label)].eval("s - s_clean")).to_numpy() for c in conds]
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(conds) + 1), [c.replace(deg, "L") for c in conds], rotation=60, fontsize=8)
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(f"{captioner}, {deg}: {name}")
        axes[0].set_ylabel("Δs = s(degraded) − s(clean)")
        fig.tight_layout()
        fig.savefig(out / f"score_shift_{deg}.png", dpi=120)
        plt.close(fig)


def fmt_ci(v, lo, hi, digits=3):
    return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def markdown(m, leak, captioner, tau, tau_star, n_calib, n_eval):
    L = [f"# {captioner}: degradation grid", "",
         f"tau = {tau} (paper); tau* = {tau_star:.4f} (max F1 on {n_calib} clean calibration pairs; "
         f"tau* metrics on the {n_eval} evaluation pairs). CIs: paired bootstrap, 95%.", "",
         "## Detection (pooled positives + negatives)", "",
         "| condition | AUROC | ΔAUROC [CI] | Acc / F1 @ τ | ΔF1 @ τ [CI] | Acc / F1 @ τ* | ΔF1 @ τ* [CI] |",
         "|---|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        clean = r.condition == "clean"
        L.append(f"| {r.condition} | {r.auroc:.3f} | {'' if clean else fmt_ci(r.d_auroc, r.d_auroc_lo, r.d_auroc_hi)} "
                 f"| {r.acc_tau:.3f} / {r.f1_tau:.3f} | {'' if clean else fmt_ci(r.d_f1_tau, r.d_f1_tau_lo, r.d_f1_tau_hi)} "
                 f"| {r.acc_tau_star:.3f} / {r.f1_tau_star:.3f} "
                 f"| {'' if clean else fmt_ci(r.d_f1_tau_star, r.d_f1_tau_star_lo, r.d_f1_tau_star_hi)} |")
    L += ["", "## One-class (DGM4plus alone, as the paper's Table 1)", "",
          "| condition | N | s mean±sd | median | % Mismatch | Acc / F1 |", "|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        L.append(f"| {r.condition} | {r.oc_n} | {r.oc_s_mean:.3f}±{r.oc_s_sd:.3f} | {r.oc_s_median:.3f} "
                 f"| {100 * r.oc_acc:.1f} | {r.oc_acc:.3f} / {r.oc_f1:.3f} |")
    L += ["", "## Decisions and scores vs clean (flips at τ*, evaluation pairs)", "",
          "| condition | flips | pos: →Match / →Mismatch | neg: →Mismatch / →Match | McNemar broken / fixed (p) "
          "| mean Δs pos [CI] | mean Δs neg [CI] |", "|---|---|---|---|---|---|---|"]
    for _, r in m[m.condition != "clean"].iterrows():
        L.append(f"| {r.condition} | {r.flip_star:.3f} | {r.flip_star_pos_to_match:.3f} / {r.flip_star_pos_to_mismatch:.3f} "
                 f"| {r.flip_star_neg_to_mismatch:.3f} / {r.flip_star_neg_to_match:.3f} "
                 f"| {int(r.mcnemar_broken)} / {int(r.mcnemar_fixed)} ({r.mcnemar_p:.3g}) "
                 f"| {fmt_ci(r.d_s_pos, r.d_s_pos_lo, r.d_s_pos_hi)} | {fmt_ci(r.d_s_neg, r.d_s_neg_lo, r.d_s_neg_hi)} |")
    L += ["", "## Leakage (share of captions; flips at τ* by quality words in the degraded captions)", "",
          "| condition | class | quality FG / BG | mask FG / BG | flips: no quality word (n) | in one caption (n) | in both (n) |",
          "|---|---|---|---|---|---|---|"]
    for _, r in leak.iterrows():
        f = lambda k: "–" if pd.isna(r[f"flip_quality_{k}"]) else f"{r[f'flip_quality_{k}']:.3f}"
        L.append(f"| {r.condition} | {'pos' if r.label == 1 else 'neg'} | {r.quality_fg:.3f} / {r.quality_bg:.3f} "
                 f"| {r.mask_fg:.3f} / {r.mask_bg:.3f} | {f('neither')} ({r.n_quality_neither}) "
                 f"| {f('one')} ({r.n_quality_one}) | {f('both')} ({r.n_quality_both}) |")
    L += ["", "Quality words: " + ", ".join(QUALITY_TERMS) + ". Mask words: " + ", ".join(MASK_TERMS)
          + ". Whole words, case-insensitive, plural s allowed."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Evaluate degrade.sh results for one captioner")
    ap.add_argument("--results", nargs="+", required=True, help="degrade.sh job folders (results/<jobid>)")
    ap.add_argument("--pos", default="all", help="Positive dataset (inconsistent pairs), default DGM4plus 'all'")
    ap.add_argument("--neg", default="dgm4_pristine", help="Negative dataset (consistent pairs)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tau", type=float, default=0.55, help="The paper's threshold")
    ap.add_argument("--calib_frac", type=float, default=0.2)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="Calibration split and bootstrap")
    args = ap.parse_args()

    manifests, files = load_jobs(args.results)
    captioner = manifests[0][1]["captioner"]
    for ds in (args.pos, args.neg):
        if not any(d == ds for d, _ in files):
            raise SystemExit(f"[ERR] no results for dataset {ds} in {args.results}")
    pairs, report = build_pairs(files, args.pos, args.neg)
    pairs.insert(0, "captioner", captioner)
    calib = calib_split(pairs, args.calib_frac, args.seed)
    pairs["is_eval"] = [(d, i) not in calib for d, i in zip(pairs.dataset, pairs.id)]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "pairs.csv", index=False)
    lines = [f"captioner: {captioner}",
             "jobs: " + ", ".join(f"{d} (commit {m['git_commit']}, ids {m['ids_tag'] or 'all'})" for d, m in manifests),
             f"positives: {args.pos}, negatives: {args.neg}", "",
             "| dataset | condition | rows | errors dropped | dropped, clean row is an error | pairs kept |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {ds} | {c} | {n} | {e} | {ce} | {k} |" for ds, c, n, e, ce, k in report]
    (out / "load_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # tau* on the clean calibration pairs
    cl = pairs[(pairs.condition == "clean") & ~pairs["is_eval"]]
    tau_star = choose_tau(cl.label.to_numpy(), cl.s.to_numpy())
    n_calib, n_eval = int((~pairs.loc[pairs.condition == "clean", "is_eval"]).sum()), int(pairs.loc[pairs.condition == "clean", "is_eval"].sum())

    rows = []
    for cond in condition_order(pairs.condition.unique()):
        c = pairs[pairs.condition == cond]
        y, s, s0 = c.label.to_numpy(), c.s.to_numpy(), c.s_clean.to_numpy()
        ev = c["is_eval"].to_numpy()
        deg, lvl, tgt = parse_condition(cond)
        r = {"captioner": captioner, "condition": cond, "degradation": deg, "level": lvl, "target": tgt,
             "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "tau": args.tau, "tau_star": tau_star,
             "auroc": auroc(y, s)}
        pred, pred0 = (s < args.tau).astype(int), (s0 < args.tau).astype(int)
        r["acc_tau"], r["f1_tau"] = acc_f1(y, pred)
        ps, ps0 = (s[ev] < tau_star).astype(int), (s0[ev] < tau_star).astype(int)
        r["acc_tau_star"], r["f1_tau_star"] = acc_f1(y[ev], ps)
        r.update(one_class(s[y == 1], pred[y == 1]))
        if cond != "clean":
            r["d_auroc"] = r["auroc"] - auroc(y, s0)
            r["d_f1_tau"] = r["f1_tau"] - acc_f1(y, pred0)[1]
            r["d_f1_tau_star"] = r["f1_tau_star"] - acc_f1(y[ev], ps0)[1]
            r["d_s_pos"] = float(np.mean(s[y == 1] - s0[y == 1]))
            r["d_s_neg"] = float(np.mean(s[y == 0] - s0[y == 0]))
            r.update(bootstrap(c, args.n_boot, args.tau, tau_star, args.seed))
            r.update({f"flip_tau_{k[5:]}" if k != "flip" else "flip_tau": v for k, v in flips(y, pred, pred0).items()})
            r.update({f"flip_star_{k[5:]}" if k != "flip" else "flip_star": v
                      for k, v in flips(y[ev], ps, ps0).items()})
            r.update(mcnemar(y[ev], ps, ps0))
        rows.append(r)
    m = pd.DataFrame(rows)
    m.to_csv(out / "metrics.csv", index=False)

    leak = leakage(pairs[pairs["is_eval"]], tau_star)
    leak["order"] = leak.condition.map({c: i for i, c in enumerate(condition_order(leak.condition.unique()))})
    leak = leak.sort_values(["order", "label"], ascending=[True, False]).drop(columns="order")
    leak.insert(0, "captioner", captioner)
    leak.to_csv(out / "leakage.csv", index=False)

    plot_shift(pairs, out, captioner)
    md = markdown(m, leak, captioner, args.tau, tau_star, n_calib, n_eval)
    (out / "metrics.md").write_text(md, encoding="utf-8")
    print(f"\n[done] tau* = {tau_star:.4f}; {len(pairs)} pairs; wrote pairs.csv, load_report.txt, metrics.csv, "
          f"leakage.csv, metrics.md and score_shift_*.png to {out}")


if __name__ == "__main__":
    main()
