"""Train a cross-encoder to judge whether an FG caption and a BG caption belong together (PLAN.md, step 2).

SGS embeds the two captions separately and takes their cosine, which measures shared topic. A
cross-encoder reads both in one input, "person: {fg} [SEP] place: {bg}", and outputs one logit; here it
is trained for exactly the question "do these belong to the same real photo?":
  - "fits" (label 1): each real photo's own FG and BG captions;
  - "doesn't fit" (label 0): swapped pairs, the FG caption of one photo with the BG caption of another
    (a random permutation with no fixed points, drawn anew every epoch, 1:1 with the real pairs).
Both classes use exactly the same captions, so caption length or style can't be a shortcut.

The model starts from all-MiniLM-L6-v2 (SGS's own similarity model) with a new 1-output head, so the
comparison with SGS isolates "trained to judge fit" vs "cosine of separate embeddings".

Two modes:
  train  pool captions (a semantic_fg_bg_blip.py CSV) minus --exclude_ids (the test negatives) and minus
         images where YOLO found no person (--pool_meta, fallback != none); split by image into train /
         validation (--val_frac, --seed). Each epoch is validated by AUROC of real vs swapped validation
         pairs (fixed swap); the best epoch is saved to <out_dir>/model, with train_log.json.
  score  a trained model on a semantic_fg_bg_blip.py CSV, real pairs and --swap_shuffles swapped versions
         (swap k = swap_test.derangement with seed k), written in llm_judge.py's CSV format (p_yes =
         sigmoid of the logit, prompt_id 0), so scripts/eval_judge.py evaluates it unchanged.

Usage:
  python scripts/train_cross_encoder.py train --captions pool.csv --exclude_ids test_neg_ids.txt \
      --pool_meta meta.csv --out_dir results/<jobid>
  python scripts/train_cross_encoder.py score --model_dir results/<jobid>/model --csv test.csv \
      --out_csv judge.csv [--swap_shuffles 3]
"""
import os
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")  # see semantic_fg_bg_blip.py

import argparse
import csv
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from swap_test import derangement

BASE = "sentence-transformers/all-MiniLM-L6-v2"


def clean(t):
    return str(t).strip().rstrip(".")


def read_captions(path):
    df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    n_err = int(df["label"].str.startswith("ERROR").sum())
    df = df[~df["label"].str.startswith("ERROR")].reset_index(drop=True)
    df["fg"] = [clean(t) for t in df.fg_text]
    df["bg"] = [clean(t) for t in df.bg_text]
    return df, n_err


@torch.inference_mode()
def predict(model, tok, fg, bg, device, batch_size=256, max_len=64):
    model.eval()
    out = []
    for i in range(0, len(fg), batch_size):
        enc = tok([f"person: {x}" for x in fg[i:i + batch_size]], [f"place: {x}" for x in bg[i:i + batch_size]],
                  padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out.append(model(**enc).logits[:, 0].float().cpu())
    return torch.cat(out).numpy()


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    df, n_err = read_captions(args.captions)
    n_all = len(df)
    excl = {l.strip() for l in open(args.exclude_ids, encoding="utf-8") if l.strip()} if args.exclude_ids else set()
    df = df[~df.id.isin(excl)]
    n_test = n_all - len(df)
    n_fb = 0
    if args.pool_meta:
        meta = pd.read_csv(args.pool_meta, dtype={"id": str})
        fb = set(meta.loc[meta.fallback != "none", "id"])
        n_fb = int(df.id.isin(fb).sum())
        df = df[~df.id.isin(fb)]
    if args.max_rows:
        df = df.sample(n=min(args.max_rows, len(df)), random_state=args.seed)
    df = df.sort_values("id").reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    is_val = np.zeros(len(df), bool)
    is_val[rng.choice(len(df), size=int(round(args.val_frac * len(df))), replace=False)] = True
    tr, va = df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
    print(f"[info] captions {n_all} ({n_err} error rows dropped); excluded {n_test} test ids and {n_fb} YOLO "
          f"fallback images; train {len(tr)} images, validation {len(va)}")

    device = args.device
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(2 * len(tr) / args.batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps)))
                                              * max(0.0, (steps - s) / steps))
    loss_fn = torch.nn.BCEWithLogitsLoss()

    vperm = derangement(len(va), np.random.default_rng(10_000 + args.seed))  # fixed validation swap
    vfg = va.fg.tolist() * 2
    vbg = va.bg.tolist() + [va.bg[j] for j in vperm]
    vy = np.r_[np.ones(len(va)), np.zeros(len(va))]

    def val_auroc():
        return float(roc_auc_score(vy, predict(model, tok, vfg, vbg, device)))

    log = {"args": vars(args), "n_train": len(tr), "n_val": len(va), "excluded_test": n_test,
           "excluded_fallback": n_fb, "epochs": []}
    best, a0 = -1.0, val_auroc()
    print(f"[info] validation AUROC before training (random head): {a0:.4f}")
    log["val_auroc_init"] = a0
    for ep in range(args.epochs):
        model.train()
        perm = derangement(len(tr), np.random.default_rng(args.seed * 1000 + ep))  # new swaps each epoch
        fg = tr.fg.tolist() * 2
        bg = tr.bg.tolist() + [tr.bg[j] for j in perm]
        y = np.r_[np.ones(len(tr)), np.zeros(len(tr))]
        order = np.random.default_rng(args.seed * 1000 + ep + 500).permutation(len(y))
        t0, tot = time.time(), 0.0
        for i in range(0, len(order), args.batch_size):
            b = order[i:i + args.batch_size]
            enc = tok([f"person: {fg[k]}" for k in b], [f"place: {bg[k]}" for k in b], padding=True,
                      truncation=True, max_length=64, return_tensors="pt").to(device)
            loss = loss_fn(model(**enc).logits[:, 0], torch.tensor(y[b], dtype=torch.float32, device=device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        a = val_auroc()
        log["epochs"].append({"epoch": ep, "train_loss": tot / len(order), "val_auroc": a, "seconds": time.time() - t0})
        print(f"[info] epoch {ep}: train loss {tot / len(order):.4f}, validation AUROC {a:.4f} ({time.time() - t0:.0f} s)")
        if a > best:
            best = a
            model.save_pretrained(os.path.join(args.out_dir, "model")); tok.save_pretrained(os.path.join(args.out_dir, "model"))
            log["best_epoch"], log["best_val_auroc"] = ep, a
    with open(os.path.join(args.out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"[done] best epoch {log['best_epoch']} (validation AUROC {best:.4f}) -> {args.out_dir}/model")


def score(args):
    df, n_err = read_captions(args.csv)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(args.device)
    ids, fg, bg = df.id.tolist(), df.fg.tolist(), df.bg.tolist()
    sets = [("real", ids, fg, bg, df.sts01.tolist())]
    for k in range(args.swap_shuffles):
        p = derangement(len(df), np.random.default_rng(k))
        sets.append((f"swap{k}", [ids[j] for j in p], fg, [bg[j] for j in p], [""] * len(df)))
    rows = []
    for name, bg_ids, f, b, s in sets:
        p = 1 / (1 + np.exp(-predict(model, tok, f, b, args.device)))
        for i, bi, pv, sv in zip(ids, bg_ids, p, s):
            rows.append({"set": name, "id": i, "bg_id": bi, "prompt_id": 0, "p_yes": f"{pv:.6f}",
                         "p_yes_raw": f"{pv:.6f}", "p_no_raw": f"{1 - pv:.6f}", "s": sv})
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(args.out_csv + ".json", "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "n_pairs": len(df), "error_rows_dropped": n_err}, fh, indent=2)
    print(f"[done] {len(df)} pairs, {args.swap_shuffles} swaps -> {args.out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Cross-encoder judge for FG/BG captions")
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    t.add_argument("--captions", required=True, help="semantic_fg_bg_blip.py CSV of the training pool")
    t.add_argument("--exclude_ids", default=None, help="Ids never used for training (the test negatives)")
    t.add_argument("--pool_meta", default=None, help="masks/meta.csv of the pool; drops YOLO fallback images")
    t.add_argument("--out_dir", required=True)
    t.add_argument("--val_frac", type=float, default=0.1)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch_size", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max_rows", type=int, default=None, help="Random subset of the pool (tests)")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--git_commit", default=None)
    s = sub.add_parser("score")
    s.add_argument("--model_dir", required=True)
    s.add_argument("--csv", required=True)
    s.add_argument("--out_csv", required=True)
    s.add_argument("--swap_shuffles", type=int, default=0)
    s.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = ap.parse_args()
    if args.mode == "train":
        os.makedirs(args.out_dir, exist_ok=True)
        train(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
