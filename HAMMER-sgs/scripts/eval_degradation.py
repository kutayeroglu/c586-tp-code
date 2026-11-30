"""Evaluate the degradation grid for one captioner (see PLAN.md, "Metrics" and "Progress" 9a-9g).

Reads the results of slurm_scripts/mn5/degrade.sh: one or more job folders, each with manifest.json and
<dataset>/<condition>.csv (semantic_fg_bg_blip.py's columns: id, fg_path, bg_path, fg_text, bg_text,
sts01, label). The grid of one captioner may be spread over several jobs (e.g. one per dataset); a
(dataset, condition) found in two jobs is an error, as is a mix of captioner settings.

9a (this step): load and pair. Every row of a degraded condition is joined by id with the same
dataset's clean row, and gets the true label: 1 for the positives (DGM4plus, every pair inconsistent),
0 for the negatives (DGM4 pristine). SGS predicts 1 (inconsistent) when it labels a pair Mismatch.
Rows with an ERROR label (no score) are dropped and counted, and so is a degraded row whose clean row
is an error, since every comparison against clean is paired.

Writes to --out_dir:
  pairs.csv        one row per (dataset, condition, id): label, condition parts, s, pred, captions,
                   and the clean s, pred and captions of the same id
  load_report.txt  per dataset and condition: rows, errors dropped, pairs kept

Usage:
  python scripts/eval_degradation.py --results results/<jobid> [results/<jobid> ...] --out_dir eval/C0
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

COND_RE = re.compile(r"^(blur|noise|warp)([123])_(fg|bg|both)$")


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
        clean, clean_err = read_condition(files[(ds, "clean")])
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
    # every condition of a dataset should cover the same ids
    for ds in (pos, neg):
        sizes = pairs[pairs.dataset == ds].groupby("condition")["id"].nunique()
        if sizes.nunique() > 1:
            print(f"[warn] {ds}: conditions cover different numbers of ids: {sizes.to_dict()}")
    return pairs, report


def main():
    ap = argparse.ArgumentParser(description="Evaluate degrade.sh results for one captioner")
    ap.add_argument("--results", nargs="+", required=True, help="degrade.sh job folders (results/<jobid>)")
    ap.add_argument("--pos", default="all", help="Positive dataset (inconsistent pairs), default DGM4plus 'all'")
    ap.add_argument("--neg", default="dgm4_pristine", help="Negative dataset (consistent pairs)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    manifests, files = load_jobs(args.results)
    captioner = manifests[0][1]["captioner"]
    for ds in (args.pos, args.neg):
        if not any(d == ds for d, _ in files):
            raise SystemExit(f"[ERR] no results for dataset {ds} in {args.results}")
    pairs, report = build_pairs(files, args.pos, args.neg)
    pairs.insert(0, "captioner", captioner)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "pairs.csv", index=False)
    lines = [f"captioner: {captioner}",
             "jobs: " + ", ".join(f"{d} (commit {m['git_commit']}, ids {m['ids_tag'] or 'all'})" for d, m in manifests),
             f"positives: {args.pos}, negatives: {args.neg}",
             "",
             "| dataset | condition | rows | errors dropped | dropped, clean row is an error | pairs kept |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {ds} | {c} | {n} | {e} | {ce} | {k} |" for ds, c, n, e, ce, k in report]
    text = "\n".join(lines)
    (out / "load_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n[done] {len(pairs)} rows -> {out / 'pairs.csv'}")


if __name__ == "__main__":
    main()
