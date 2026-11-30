"""Judge FG/BG caption pairs with a text-only language model instead of SGS's cosine (see PLAN.md).

SGS compares the FG caption and the BG caption with MiniLM cosine similarity, which measures shared
topic, not whether the person fits the place (RESULTS.md: AUROC 0.56 on balanced data, ~0.63 on the
swap test). Here FlanT5-XL reads both captions in one question and the score is

    p_yes = P(yes) / (P(yes) + P(no))     (first answer token)

High p_yes means consistent, like s. Only the language model is used: FlanT5-XL is loaded from the
BLIP2-FlanT5-XL checkpoint (BLIP2 keeps its language model frozen, so it is the original FlanT5-XL); the
vision encoder and Q-Former are not run, and no image is involved.

Input: a semantic_fg_bg_blip.py CSV (id, fg_text, bg_text, sts01, label). Error rows are dropped.
Scores the real pairs and, with --swap_shuffles N, N swapped versions (the FG caption of each image
with the BG caption of another; shuffle k uses swap_test.derangement with seed k, so the swaps are the
same as in swap_test.py).

Writes --out_csv: set (real | swap<k>), id, bg_id, prompt_id, p_yes, p_yes_raw, p_no_raw, s (SGS's
cosine for real pairs), plus <out_csv>.json with the prompts and options.

Usage:
  python scripts/llm_judge.py results/<jobid>/semantic_blip_dgm4_pristine.csv --out_csv judge_neg.csv \
      [--swap_shuffles 3] [--prompt "...{fg}...{bg}..." ...]
"""
import os
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")  # see semantic_fg_bg_blip.py

import argparse
import csv
import json

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, Blip2ForConditionalGeneration

from swap_test import derangement

DEFAULT_PROMPTS = [
    "Person: {fg}. Place: {bg}. Question: Is it plausible that this person is in this place? Answer:",
    "Question: One part of a photo shows {fg}. The rest of the photo shows {bg}. "
    "Do these two parts belong to the same real photo? Answer:",
    "Question: Would you expect to see {fg} in {bg}? Answer:",
]


def clean(t):
    return str(t).strip().rstrip(".")


def load_lm(model_name, dtype, device):
    """FlanT5 from a BLIP2-FlanT5 checkpoint (the vision parts are loaded but not used)."""
    blip2 = Blip2ForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    lm = blip2.language_model.to(device).eval()
    if not lm.config.is_encoder_decoder:
        raise SystemExit("[ERR] expected an encoder-decoder (FlanT5) language model")
    del blip2.vision_model, blip2.qformer
    return lm, AutoTokenizer.from_pretrained(model_name)


@torch.inference_mode()
def score(lm, tok, texts, yes_id, no_id, device, batch_size):
    out = []
    start = lm.config.decoder_start_token_id
    for i in tqdm(range(0, len(texts), batch_size), leave=False):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        dec = torch.full((enc.input_ids.shape[0], 1), start, dtype=torch.long, device=device)
        probs = torch.softmax(lm(**enc, decoder_input_ids=dec).logits[:, -1, :].float(), dim=-1)
        py, pn = probs[:, yes_id], probs[:, no_id]
        out += list(zip((py / (py + pn)).tolist(), py.tolist(), pn.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser(description="FlanT5 yes/no judge on FG/BG caption pairs")
    ap.add_argument("csv", help="semantic_fg_bg_blip.py CSV")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--swap_shuffles", type=int, default=0, help="Also score N swapped versions")
    ap.add_argument("--prompt", nargs="+", default=DEFAULT_PROMPTS, help="Templates with {fg} and {bg}")
    ap.add_argument("--model", default="Salesforce/blip2-flan-t5-xl")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="bfloat16", choices=["fp32", "fp16", "bfloat16"],
                    help="T5 overflows in fp16; bfloat16 or fp32")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_rows", type=int, default=None, help="Only the first N pairs (tests)")
    ap.add_argument("--git_commit", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype={"id": str}, keep_default_na=False)
    n_err = int(df["label"].str.startswith("ERROR").sum())
    df = df[~df["label"].str.startswith("ERROR")].reset_index(drop=True)
    if args.max_rows:
        df = df.iloc[:args.max_rows]
    fg, bg, ids = [clean(t) for t in df.fg_text], [clean(t) for t in df.bg_text], df.id.tolist()

    # (set, id, bg_id, fg, bg, s) for the real pairs and each swapped version
    pairs = [("real", i, i, f, b, s) for i, f, b, s in zip(ids, fg, bg, df.sts01)]
    for k in range(args.swap_shuffles):
        perm = derangement(len(df), np.random.default_rng(k))
        pairs += [(f"swap{k}", ids[j], ids[perm[j]], fg[j], bg[perm[j]], "") for j in range(len(df))]

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    lm, tok = load_lm(args.model, dtype, args.device)
    yes_id, no_id = (tok(w, add_special_tokens=False).input_ids for w in ("yes", "no"))
    if len(yes_id) != 1 or len(no_id) != 1:
        raise SystemExit(f"[ERR] yes/no are not single tokens: {yes_id} {no_id}")
    yes_id, no_id = yes_id[0], no_id[0]

    rows = []
    for pi, tmpl in enumerate(args.prompt):
        texts = [tmpl.format(fg=p[3], bg=p[4]) for p in pairs]
        for p, (a, b, c) in zip(pairs, score(lm, tok, texts, yes_id, no_id, args.device, args.batch_size)):
            rows.append({"set": p[0], "id": p[1], "bg_id": p[2], "prompt_id": pi, "p_yes": f"{a:.6f}",
                         "p_yes_raw": f"{b:.6f}", "p_no_raw": f"{c:.6f}", "s": p[5]})
        print(f"[info] prompt {pi}: {len(texts)} pairs scored, e.g. {texts[0]!r}")

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(args.out_csv + ".json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "prompts": dict(enumerate(args.prompt)), "n_pairs": len(df),
                   "error_rows_dropped": n_err, "yes_no_token_ids": [yes_id, no_id]}, f, indent=2)
    print(f"[done] {len(df)} pairs, {args.swap_shuffles} swaps, {len(args.prompt)} prompts -> {args.out_csv}")


if __name__ == "__main__":
    main()
