"""Ask BLIP2 whether the people in a full image fit its setting (an alternative to SGS; see PLAN.md).

SGS captions the person crop and the background crop separately and compares the two captions, which
barely separates consistent from inconsistent images (RESULTS.md). Here the captioner sees the whole
image and answers a yes/no question about it. The score is the model's probability of "yes" against
"no" for the first answer token:

    p_yes = P(yes) / (P(yes) + P(no))

High p_yes means consistent, like SGS's similarity s, so the same thresholds and metrics apply.

Images come from dataset JSONs (records with "id" and "image"). Several JSONs can be given in order,
each with its image folder (--data a.json b.json --img_root a/ b/); the image is looked up by its file
name in that folder. An id that appears more than once keeps its first record, as the crops do
(368 DGM4plus ids are shared by two images; see RESULTS.md).

Writes --out_csv with one row per (id, prompt): id, image, prompt_id, p_yes, p_yes_raw, p_no_raw,
answer (the more likely of yes/no), plus <out_csv>.json with the prompts and all options.

Usage:
  python scripts/vqa_consistency.py --data train.json val.json test.json --img_root tr/ va/ te/ \
      --ids_file ids.txt --out_csv results/vqa.csv [--prompt "Question: ... Answer:" ...]
"""
import os
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")  # see semantic_fg_bg_blip.py

import argparse
import csv
import json

import torch
from PIL import Image
from tqdm import tqdm
from transformers import Blip2ForConditionalGeneration, Blip2Processor

DEFAULT_PROMPTS = [
    "Question: Does the person in this image belong in this setting? Answer:",
    "Question: Is the background of this image consistent with the people in it? Answer:",
    "Question: Do the people in this image fit the place they are in? Answer:",
]


def load_records(jsons, roots, ids_file):
    if len(jsons) != len(roots):
        raise SystemExit("[ERR] give one --img_root per --data JSON")
    recs = {}
    for js, root in zip(jsons, roots):
        for r in json.load(open(js, encoding="utf-8")):
            iid = str(r["id"])
            if iid not in recs:  # first record wins, as for the crops
                recs[iid] = os.path.join(root, os.path.basename(r["image"]))
    if ids_file:
        wanted = [l.strip() for l in open(ids_file, encoding="utf-8") if l.strip()]
        missing = [i for i in wanted if i not in recs]
        if missing:
            raise SystemExit(f"[ERR] {len(missing)} ids from {ids_file} not in the JSONs, e.g. {missing[:3]}")
        recs = {i: recs[i] for i in wanted}
    return recs


def yes_no_ids(tokenizer):
    ids = []
    for w in ("yes", "no"):
        t = tokenizer(w, add_special_tokens=False).input_ids
        if len(t) != 1:
            raise SystemExit(f"[ERR] '{w}' is not a single token: {t}")
        ids.append(t[0])
    return ids


@torch.inference_mode()
def score_batch(processor, model, images, prompt, yes_id, no_id, device):
    inputs = processor(images=images, text=[prompt] * len(images), return_tensors="pt", padding=True)
    inputs = {k: (v.to(device, dtype=model.dtype) if v.is_floating_point() else v.to(device))
              for k, v in inputs.items()}
    start = model.config.text_config.decoder_start_token_id
    dec = torch.full((len(images), 1), start, dtype=torch.long, device=device)
    logits = model(**inputs, decoder_input_ids=dec).logits[:, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    py, pn = probs[:, yes_id], probs[:, no_id]
    return (py / (py + pn)).tolist(), py.tolist(), pn.tolist()


def main():
    ap = argparse.ArgumentParser(description="BLIP2 yes/no consistency question on full images")
    ap.add_argument("--data", nargs="+", required=True, help="Dataset JSON(s) with id and image")
    ap.add_argument("--img_root", nargs="+", required=True, help="Image folder for each JSON")
    ap.add_argument("--ids_file", default=None)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--prompt", nargs="+", default=DEFAULT_PROMPTS)
    ap.add_argument("--model", default="Salesforce/blip2-flan-t5-xl")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bfloat16"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--git_commit", default=None)
    args = ap.parse_args()

    recs = load_records(args.data, args.img_root, args.ids_file)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    processor = Blip2Processor.from_pretrained(args.model)
    model = Blip2ForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
    if not model.config.text_config.is_encoder_decoder:
        raise SystemExit("[ERR] this script expects an encoder-decoder (FlanT5) BLIP2")
    yes_id, no_id = yes_no_ids(processor.tokenizer)

    ids = list(recs)
    rows = []
    for pi, prompt in enumerate(args.prompt):
        for i in tqdm(range(0, len(ids), args.batch_size), desc=f"prompt {pi}"):
            chunk = ids[i:i + args.batch_size]
            images = [Image.open(recs[k]).convert("RGB") for k in chunk]
            p, py, pn = score_batch(processor, model, images, prompt, yes_id, no_id, args.device)
            for k, a, b, c in zip(chunk, p, py, pn):
                rows.append({"id": k, "image": recs[k], "prompt_id": pi, "p_yes": f"{a:.6f}",
                             "p_yes_raw": f"{b:.6f}", "p_no_raw": f"{c:.6f}", "answer": "yes" if a >= 0.5 else "no"})

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(args.out_csv + ".json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "prompts": dict(enumerate(args.prompt)), "n_ids": len(ids),
                   "yes_no_token_ids": [yes_id, no_id]}, f, indent=2)
    print(f"[done] {len(ids)} images x {len(args.prompt)} prompts -> {args.out_csv}")


if __name__ == "__main__":
    main()
