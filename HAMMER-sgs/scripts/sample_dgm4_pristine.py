"""Sample the DGM4 pristine negatives from the candidate pool (see PLAN.md, "Negatives").

Picks N images whose YOLO person counts (n_persons in the crops' masks/meta.csv) follow DGM4plus's
counts, so positives and negatives have the same 1/2/3-person mix. Within each person count, images
are spread over the four news sources in proportion to the pool's source mix. Images where YOLO
found no person (center-square fallback) are never picked. If a person count has too few images,
all of them are taken and the shortfall is reported (nothing is filled in from other counts).

Writes <out_dir>/<out_dir name>.json and <out_dir>/images/ (copies), the layout sgs.sh expects for
SPLIT=dgm4_pristine, plus <out_dir name>_report.txt and <out_dir name>_ids.txt (one id per line)
next to the folder. With --no_copy, the images aren't copied and the pool folder only needs its
JSON; the images can then be taken straight from the pool tar with the ids list. This is how it
runs on MN5 (plain python3, standard library only), without unpacking the whole pool.

Usage:
    python scripts/sample_dgm4_pristine.py --pool_dir <dir>/dgm4_pool --pool_meta pool_meta.csv \
        --target_meta dgm4plus_meta.csv --out_dir <dir>/dgm4_pristine [--seed 0] [--no_copy]
"""
import argparse
import collections
import csv
import json
import random
import shutil
from pathlib import Path


def read_meta(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def allocate(total, weights, caps):
    """Split total over keys in proportion to weights (largest remainder), never above caps."""
    alloc = {k: 0 for k in weights}
    left = total
    keys = [k for k in weights if caps[k] > 0]
    while left > 0 and keys:
        wsum = sum(weights[k] for k in keys)
        share = {k: left * weights[k] / wsum for k in keys}
        add = {k: min(int(share[k]), caps[k] - alloc[k]) for k in keys}
        # hand out the remainder one by one, largest fractional part first
        rest = left - sum(add.values())
        for k in sorted(keys, key=lambda k: share[k] - int(share[k]), reverse=True):
            if rest <= 0:
                break
            if alloc[k] + add[k] < caps[k]:
                add[k] += 1; rest -= 1
        if sum(add.values()) == 0:
            break
        for k in keys:
            alloc[k] += add[k]
        left = total - sum(alloc.values())
        keys = [k for k in keys if alloc[k] < caps[k]]
    return alloc


def main():
    ap = argparse.ArgumentParser(description="Sample DGM4 pristine negatives matching DGM4plus's person mix")
    ap.add_argument("--pool_dir", required=True, help="Folder with <name>.json and images/ (build_dgm4_pristine.py)")
    ap.add_argument("--pool_meta", required=True, help="masks/meta.csv from the crops run on the pool")
    ap.add_argument("--target_meta", required=True, help="masks/meta.csv from DGM4plus (SPLIT=all) crops")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=None, help="Number to pick (default: same as DGM4plus)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_copy", action="store_true",
                    help="Don't copy images; write the JSON, report and ids list only")
    args = ap.parse_args()

    pool_dir = Path(args.pool_dir)
    pool = json.load(open(pool_dir / f"{pool_dir.resolve().name}.json", encoding="utf-8"))
    by_id = {str(r["id"]): r for r in pool}
    pool_meta = {m["id"]: m for m in read_meta(args.pool_meta) if m["fallback"] == "none"}
    target = collections.Counter(m["n_persons"] for m in read_meta(args.target_meta))
    n = args.n or sum(target.values())
    # scale the target counts to n if n differs from DGM4plus's size
    tgt = allocate(n, target, {k: n for k in target})

    # candidates per (n_persons, source), in pool order
    cells = collections.defaultdict(list)
    for r in pool:
        m = pool_meta.get(str(r["id"]))
        if m is not None:
            cells[(m["n_persons"], r["source"])].append(str(r["id"]))
    sources = sorted({r["source"] for r in pool})
    src_weight = collections.Counter(r["source"] for r in pool)

    rng = random.Random(args.seed)
    picked, lines = [], []
    for k in sorted(tgt):
        caps = {s: len(cells[(k, s)]) for s in sources}
        alloc = allocate(tgt[k], {s: src_weight[s] for s in sources}, caps)
        got = sum(alloc.values())
        lines.append(f"n_persons={k}: target {tgt[k]}, available {sum(caps.values())}, picked {got}"
                     + (f"  (SHORT by {tgt[k] - got})" if got < tgt[k] else "")
                     + "  | by source: " + ", ".join(f"{s} {alloc[s]}/{caps[s]}" for s in sources))
        for s in sources:
            picked += rng.sample(cells[(k, s)], alloc[s])

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    picked_set = set(picked)
    records = [r for r in pool if str(r["id"]) in picked_set]  # keep pool order
    if not args.no_copy:
        (out / "images").mkdir(exist_ok=True)
        for r in records:
            shutil.copy2(pool_dir / "images" / r["image"], out / "images" / r["image"])
    name = out.resolve().name
    json_path = out / f"{name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f)
    (out.parent / f"{name}_ids.txt").write_text("".join(f"{r['id']}\n" for r in records), encoding="utf-8")

    lines = [f"pool: {len(pool)} images, {len(pool_meta)} with a YOLO person (no fallback)",
             f"target (DGM4plus n_persons): {dict(sorted(target.items()))}; n = {n}; seed = {args.seed}"] + lines + [
             f"picked {len(records)}; by source: {dict(collections.Counter(r['source'] for r in records))}",
             f"wrote {json_path}, {name}_ids.txt"
             + ("" if args.no_copy else f" and {len(records)} images")]
    report = "\n".join(lines)
    print(report)
    (out.parent / f"{name}_report.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
