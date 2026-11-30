#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Semantic FG-BG checker (upstream HAMMER-sgs script, extended for the degradation experiments).

With default options it behaves exactly as upstream (BLIP-base, CPU, one image at a time, no
prompt); the SGS replication (job 49469599) uses these defaults. The extensions, all opt-in:
  --caption_model           BLIP2 too (detected from the model config), e.g. Salesforce/blip2-flan-t5-xl
  --caption_device cuda     GPU captioning (similarity stays on CPU, as upstream)
  --batch_size N            caption N images at once
  --fg_prompt/--bg_prompt   instruction given to the captioner for FG / BG crops
  --min_new_tokens N        minimum caption length (BLIP2-FlanT5 answers prompts in 1-3 words otherwise)
  --fg_cache/--bg_cache     caption cache per crop set (CSV id,caption + a JSON of its settings):
                            captions already in the cache are reused, new ones are added. The
                            settings must match, or the script stops.
  --ids_file                only these ids
  --git_commit              recorded in <out_csv>.json, with all options and the crop sets'
                            condition.json (degraded sets from degrade_crops.py)
See PLAN.md ("Captioners", "Code changes").
"""

import os
import csv
import sys
import json
import glob
import argparse
from typing import List, Dict, Tuple
from PIL import Image
from tqdm import tqdm

# torch 2.14 routes some GPU ops (e.g. BLIP's batched matmuls) to Triton kernels even in eager mode,
# and Triton needs a C compiler at runtime, which the image doesn't have: every GPU caption failed.
# With this switch torch uses its regular CUDA kernels; GPU captions then match CPU ones (checked on
# 30 DGM4plus pairs, batch 1 and 16). Set before importing torch; no effect on CPU.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import torch
from transformers import (AutoConfig, BlipProcessor, BlipForConditionalGeneration,
                          Blip2Processor, Blip2ForConditionalGeneration)
from sentence_transformers import SentenceTransformer, util


def resolve_path(root: str, maybe_path: str) -> str:
    """If maybe_path is absolute or exists, return it; else join with root."""
    if not maybe_path:
        return ""
    if os.path.isabs(maybe_path) and os.path.exists(maybe_path):
        return maybe_path
    p = os.path.join(root, maybe_path)
    return p if os.path.exists(p) else maybe_path  # return as-is if still missing


def list_images_by_stem(folder: str) -> Dict[str, str]:
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(folder, e)))
    stem_to_path = {}
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        stem_to_path[stem] = p
    return stem_to_path


def load_pairs_from_csv(csv_path: str, fg_dir: str, bg_dir: str) -> List[Tuple[str, str, str]]:
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            _id = str(r.get("id", "")).strip()
            fg = resolve_path(fg_dir, str(r.get("fg", "")).strip())
            bg = resolve_path(bg_dir, str(r.get("bg", "")).strip())
            if not _id or not os.path.exists(fg) or not os.path.exists(bg):
                continue
            rows.append((_id, fg, bg))
    return rows


def load_pairs_from_json(json_path: str, fg_dir: str, bg_dir: str) -> List[Tuple[str, str, str]]:
    items = json.load(open(json_path, "r", encoding="utf-8"))
    if isinstance(items, dict) and "items" in items:
        items = items["items"]
    rows = []
    for it in items:
        _id = str(it.get("id", "")).strip()
        if not _id:
            continue
        # Try any extension
        fg_candidates = glob.glob(os.path.join(fg_dir, _id) + ".*")
        bg_candidates = glob.glob(os.path.join(bg_dir, _id) + ".*")
        if not fg_candidates or not bg_candidates:
            continue
        rows.append((_id, fg_candidates[0], bg_candidates[0]))
    return rows


def load_pairs_auto(fg_dir: str, bg_dir: str) -> List[Tuple[str, str, str]]:
    fg_map = list_images_by_stem(fg_dir)
    bg_map = list_images_by_stem(bg_dir)
    common = sorted(set(fg_map.keys()) & set(bg_map.keys()))
    return [(sid, fg_map[sid], bg_map[sid]) for sid in common]


def make_captioner(model_name: str, device: str = "cpu", dtype: str = "fp32"):
    dtype_map = {"fp32": torch.float32, "bfloat16": torch.bfloat16, "fp16": torch.float16}
    torch_dtype = dtype_map.get(dtype.lower(), torch.float32)

    # BLIP (upstream) or BLIP-2, from the model's config
    if AutoConfig.from_pretrained(model_name).model_type == "blip-2":
        proc_cls, model_cls = Blip2Processor, Blip2ForConditionalGeneration
    else:
        proc_cls, model_cls = BlipProcessor, BlipForConditionalGeneration
    processor = proc_cls.from_pretrained(model_name)
    model = model_cls.from_pretrained(model_name, torch_dtype=torch_dtype)
    model = model.to(device)
    model.eval()
    return processor, model


@torch.inference_mode()
def caption_image(processor, model, image: Image.Image, device: str, max_new_tokens: int = 18) -> str:
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    text = processor.decode(out_ids[0], skip_special_tokens=True).strip()
    return text


@torch.inference_mode()
def caption_batch(processor, model, images: List[Image.Image], device: str, max_new_tokens: int,
                  prompt: str = None, min_new_tokens: int = 0) -> List[str]:
    """Greedy captions for a batch; with a prompt, every image gets the same instruction."""
    if prompt:
        inputs = processor(images=images, text=[prompt] * len(images), return_tensors="pt", padding=True)
    else:
        inputs = processor(images=images, return_tensors="pt")
    # pixel values must match the model's dtype (fp16/bf16 models); a no-op for fp32
    inputs = {k: (v.to(device, dtype=model.dtype) if v.is_floating_point() else v.to(device))
              for k, v in inputs.items()}
    gen = {"min_new_tokens": min_new_tokens} if min_new_tokens else {}
    out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **gen)
    return [t.strip() for t in processor.batch_decode(out_ids, skip_special_tokens=True)]


def crop_set_condition(img_dir: str):
    """condition.json of a degraded crop set (written next to fg/ and bg/), or 'clean'."""
    p = os.path.join(os.path.dirname(os.path.abspath(img_dir)), "condition.json")
    if os.path.exists(p):
        cond = json.load(open(p, encoding="utf-8"))
        # where the clean crops were read from doesn't change the captions
        return {k: v for k, v in cond.items() if k not in ("crops_dir", "ids_file", "limit", "sample_seed", "n_ids")}
    return "clean"


def load_cache(path: str, settings: dict) -> Dict[str, str]:
    """Captions from a cache CSV (id,caption); its JSON settings must match these settings."""
    if not path or not os.path.exists(path):
        return {}
    saved = json.load(open(path + ".json", encoding="utf-8"))
    if saved != settings:
        diff = {k: (saved.get(k), settings.get(k)) for k in set(saved) | set(settings) if saved.get(k) != settings.get(k)}
        raise SystemExit(f"[ERR] cache {path} was made with other settings (cached, now): {diff}")
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r["caption"] for r in csv.DictReader(f)}


def save_cache(path: str, settings: dict, captions: Dict[str, str]):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "caption"])
        for k in sorted(captions):
            w.writerow([k, captions[k]])
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


def open_resized(path: str) -> Image.Image:
    # Small pre-resize helps CPU a bit (BLIP will still resize internally)
    return Image.open(path).convert("RGB").resize((448, 448))


def caption_side(paths: Dict[str, str], cache: Dict[str, str], processor, model, args, prompt, desc):
    """Caption the ids not in the cache; returns id -> caption, or an exception for unreadable images.

    An image that can't be read becomes an ERROR row, as upstream. A failure of the captioner itself
    stops the script: upstream turned it into ERROR rows too, which hid a broken GPU setup."""
    out: Dict[str, object] = {k: v for k, v in cache.items() if k in paths}
    todo = [k for k in paths if k not in out]
    if not todo:
        return out
    if args.batch_size == 1 and not prompt and not args.min_new_tokens and args.caption_dtype == "fp32":
        # upstream path, one image at a time (it doesn't cast inputs, so fp32 only)
        for k in tqdm(todo, desc=desc):
            try:
                img = open_resized(paths[k])
            except Exception as ex:
                out[k] = ex
                continue
            out[k] = caption_image(processor, model, img, device=args.caption_device,
                                   max_new_tokens=args.max_new_tokens)
        return out
    for i in tqdm(range(0, len(todo), args.batch_size), desc=desc):
        ids, imgs = [], []
        for k in todo[i:i + args.batch_size]:
            try:
                imgs.append(open_resized(paths[k])); ids.append(k)
            except Exception as ex:
                out[k] = ex
        if imgs:
            for k, t in zip(ids, caption_batch(processor, model, imgs, args.caption_device,
                                               args.max_new_tokens, prompt, args.min_new_tokens)):
                out[k] = t
    return out


def main():
    ap = argparse.ArgumentParser(description="Lightweight semantic FG–BG checker (CPU)")
    ap.add_argument("--data", type=str, default=None,
                    help="Optional: CSV[id,fg,bg] or JSON list of {id}. If omitted, auto-pair by filename stems.")
    ap.add_argument("--fg_dir", type=str, required=True, help="Folder of foreground crops")
    ap.add_argument("--bg_dir", type=str, required=True, help="Folder of background crops")
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV path")
    ap.add_argument("--caption_model", type=str, default="Salesforce/blip-image-captioning-base",
                    help="BLIP caption model (base recommended for CPU)")
    ap.add_argument("--caption_device", type=str, default="cpu", choices=["cpu", "cuda"],
                    help="Caption device (upstream: CPU only); similarity always runs on CPU")
    ap.add_argument("--caption_dtype", type=str, default="fp32", choices=["fp32", "bfloat16", "fp16"])
    ap.add_argument("--max_new_tokens", type=int, default=16, help="Shorter = faster")
    ap.add_argument("--min_new_tokens", type=int, default=0,
                    help="Minimum caption length in tokens (0 = no minimum, as upstream)")
    ap.add_argument("--sts_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2",
                    help="Sentence-Transformers model for similarity")
    ap.add_argument("--threshold", type=float, default=0.55, help="Decision threshold on cosine similarity (0..1)")
    ap.add_argument("--max_images", type=int, default=None,
                    help="Optional cap on number of pairs (the first N by id; use --ids_file for a fair subset)")
    # Extensions (see the module docstring); the defaults keep upstream behavior
    ap.add_argument("--ids_file", type=str, default=None, help="Only these ids (one per line)")
    ap.add_argument("--batch_size", type=int, default=1, help="Images captioned at once (1 = upstream)")
    ap.add_argument("--fg_prompt", type=str, default=None, help="Instruction for the captioner on FG crops")
    ap.add_argument("--bg_prompt", type=str, default=None, help="Instruction for the captioner on BG crops")
    ap.add_argument("--fg_cache", type=str, default=None, help="Caption cache CSV for the FG crop set")
    ap.add_argument("--bg_cache", type=str, default=None, help="Caption cache CSV for the BG crop set")
    ap.add_argument("--git_commit", type=str, default=None, help="Recorded in <out_csv>.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    # Build pairs
    pairs: List[Tuple[str, str, str]] = []
    if args.data and args.data.lower().endswith(".csv"):
        pairs = load_pairs_from_csv(args.data, args.fg_dir, args.bg_dir)
    elif args.data and args.data.lower().endswith(".json"):
        pairs = load_pairs_from_json(args.data, args.fg_dir, args.bg_dir)
    else:
        pairs = load_pairs_auto(args.fg_dir, args.bg_dir)

    if args.ids_file:
        wanted = {l.strip() for l in open(args.ids_file, encoding="utf-8") if l.strip()}
        missing = wanted - {p[0] for p in pairs}
        if missing:
            print(f"[ERR] {len(missing)} ids from {args.ids_file} have no (fg, bg) pair, e.g. {sorted(missing)[:3]}")
            sys.exit(1)
        pairs = [p for p in pairs if p[0] in wanted]

    if args.max_images:
        pairs = pairs[: int(args.max_images)]

    if not pairs:
        print("[ERR] No (id, fg, bg) pairs found. Check --fg_dir/--bg_dir and --data format.")
        sys.exit(1)

    print(f"[info] pairs: {len(pairs)}")
    print(f"[info] caption model: {args.caption_model} (device={args.caption_device}, dtype={args.caption_dtype})")
    if args.fg_prompt or args.bg_prompt:
        print(f"[info] prompts: fg={args.fg_prompt!r} bg={args.bg_prompt!r}")
    print(f"[info] sts model: {args.sts_model}")
    print(f"[info] writing: {args.out_csv}")

    # Captions, per side, reusing cached ones. A cache is only valid for the same captioner settings
    # and the same crop set (clean, or one degradation x level from degrade_crops.py).
    def side_settings(prompt, img_dir):
        return {"caption_model": args.caption_model, "caption_dtype": args.caption_dtype,
                "caption_device": args.caption_device, "batch_size": args.batch_size,
                "max_new_tokens": args.max_new_tokens, "min_new_tokens": args.min_new_tokens, "prompt": prompt, "resize": [448, 448],
                "crop_set": crop_set_condition(img_dir)}
    fg_set = side_settings(args.fg_prompt, args.fg_dir)
    bg_set = side_settings(args.bg_prompt, args.bg_dir)
    fg_cache = load_cache(args.fg_cache, fg_set)
    bg_cache = load_cache(args.bg_cache, bg_set)
    fg_paths = {_id: fg for _id, fg, _ in pairs}
    bg_paths = {_id: bg for _id, _, bg in pairs}
    n_new = sum(k not in fg_cache for k in fg_paths) + sum(k not in bg_cache for k in bg_paths)
    print(f"[info] captions from cache: fg {sum(k in fg_cache for k in fg_paths)}, bg {sum(k in bg_cache for k in bg_paths)}; to caption: {n_new}")

    fg_caps, bg_caps = dict(fg_cache), dict(bg_cache)
    if n_new:
        processor, blip = make_captioner(args.caption_model, device=args.caption_device, dtype=args.caption_dtype)
        fg_caps = caption_side(fg_paths, fg_cache, processor, blip, args, args.fg_prompt, "caption fg")
        bg_caps = caption_side(bg_paths, bg_cache, processor, blip, args, args.bg_prompt, "caption bg")
        del blip
        if args.caption_device == "cuda":
            torch.cuda.empty_cache()
    for path, settings, caps, old in ((args.fg_cache, fg_set, fg_caps, fg_cache), (args.bg_cache, bg_set, bg_caps, bg_cache)):
        if path:
            good = {**old, **{k: v for k, v in caps.items() if isinstance(v, str)}}
            if len(good) > len(old):
                save_cache(path, settings, good)

    st_model = SentenceTransformer(args.sts_model, device="cpu")

    # Process
    out_rows = []
    for _id, fg_path, bg_path in tqdm(pairs, desc="semantic"):
        try:
            fg_text, bg_text = fg_caps[_id], bg_caps[_id]
            for t in (fg_text, bg_text):
                if isinstance(t, Exception):
                    raise t

            # STS cosine similarity in [0,1]
            embs = st_model.encode([fg_text, bg_text], convert_to_tensor=True, normalize_embeddings=True)
            sim = float(util.cos_sim(embs[0], embs[1]).item())  # already in [-1,1] but near [0,1] due to norm
            # clamp to [0,1]
            sim01 = max(0.0, min(1.0, (sim + 1.0) / 2.0)) if sim < 0 else min(1.0, sim)

            label = "Match" if sim01 >= args.threshold else "Mismatch"

            out_rows.append({
                "id": _id,
                "fg_path": os.path.abspath(fg_path),
                "bg_path": os.path.abspath(bg_path),
                "fg_text": fg_text,
                "bg_text": bg_text,
                "sts01": f"{sim01:.4f}",
                "label": label
            })
        except Exception as ex:
            out_rows.append({
                "id": _id,
                "fg_path": fg_path,
                "bg_path": bg_path,
                "fg_text": "",
                "bg_text": "",
                "sts01": "",
                "label": f"ERROR: {ex}"
            })

    # Write CSV
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fg_path", "bg_path", "fg_text", "bg_text", "sts01", "label"])
        w.writeheader()
        w.writerows(out_rows)

    # Provenance: every option, the commit, and what each crop set was
    with open(args.out_csv + ".json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "git_commit": args.git_commit,
                   "fg_crop_set": fg_set["crop_set"], "bg_crop_set": bg_set["crop_set"],
                   "n_rows": len(out_rows)}, f, indent=2)

    print(f"[done] wrote {len(out_rows)} rows → {args.out_csv}")
    print("[note] Tune --threshold (default 0.55). Lower it for more permissive matches, raise for stricter.")


if __name__ == "__main__":
    main()
