"""Demo: does the person in a photo fit the place? One image in, crops, captions and judge scores out.

Runs the report's pipeline on one photo: YOLOv8-seg crops (make_fg_bg_crops_yolo.py), one caption per crop
(semantic_fg_bg_blip.py), then the judges:
  - SGS cosine: MiniLM cosine of the two captions, "fits" from tau = 0.55 up;
  - trained cross-encoder, with --judge DIR (a model folder written by train_cross_encoder.py);
  - zero-shot FlanT5 (question P1), only with --captioner blip2, whose language model it is.

Command line:  python scripts/demo.py --image photo.jpg
Web page:      python scripts/demo.py --serve            # then open http://localhost:7860
In Docker:     docker run --rm -p 7860:7860 hammer-sgs python scripts/demo.py --serve --host 0.0.0.0

--captioner blip (default) is BLIP-base, the SGS paper's captioner (C0), and runs on a CPU. --captioner blip2 is
BLIP2-FlanT5-XL with the report's C2f instructions, the captions the cross-encoder was trained on; it needs about
16 GB of disk and 10 GB of memory. The scores are research output and often wrong (see RESULTS.md).
"""
import os
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")  # see semantic_fg_bg_blip.py

import argparse
import base64
import html
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from ultralytics import YOLO

from llm_judge import DEFAULT_PROMPTS, clean, score
from make_fg_bg_crops_yolo import center_fallback, mask_to_fg_bg, smooth_mask, union_person_masks
from semantic_fg_bg_blip import caption_batch, make_captioner
from train_cross_encoder import predict

NOQ = "Do not mention image quality, blur, noise or distortion."
FG_PROMPT = f"Question: Describe the person or people in this image in one full sentence. {NOQ} Answer:"
BG_PROMPT = f"Question: Describe the place in this image in one full sentence. {NOQ} Answer:"
TAU = 0.55
MAX_UPLOAD = 20 * 1024 * 1024


class Demo:
    def __init__(self, args):
        self.args, self.dev = args, args.device
        self.yolo = YOLO(args.yolo)
        self.blip2 = args.captioner == "blip2"
        name = "Salesforce/blip2-flan-t5-xl" if self.blip2 else "Salesforce/blip-image-captioning-base"
        self.proc, self.cap = make_captioner(name, self.dev, "bfloat16" if self.blip2 else "fp32")
        self.sts = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=self.dev)
        self.ce = None
        if args.judge:
            self.ce = (AutoModelForSequenceClassification.from_pretrained(args.judge).to(self.dev),
                       AutoTokenizer.from_pretrained(args.judge))

    def crops(self, im):
        """Same selection as make_fg_bg_crops_yolo.py: up to 3 largest people, at least 1% of the image each."""
        res = self.yolo.predict(source=im, verbose=False, imgsz=896, conf=0.25, retina_masks=True, device=self.dev)[0]
        area = im.shape[0] * im.shape[1]
        people = []
        for i, (b, c) in enumerate(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy())):
            x1, y1, x2, y2 = b.astype(int).tolist()
            a = max(1, (x2 - x1) * (y2 - y1))
            if int(c) == 0 and a / area >= 0.01:
                people.append((a, i))
        idx = [i for _, i in sorted(people, reverse=True)[:3]]
        mask = union_person_masks(res, im.shape, idx) if idx else np.zeros(im.shape[:2], np.uint8)
        if not mask.any():
            return (*center_fallback(im), 0)
        return (*mask_to_fg_bg(im, smooth_mask(mask)), len(idx))

    def caption(self, crop, prompt):
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((448, 448))
        kw = {"prompt": prompt, "min_new_tokens": 8} if self.blip2 else {}
        return caption_batch(self.proc, self.cap, [img], self.dev, 16, **kw)[0]

    def run(self, im):
        fg, bg, n = self.crops(im)
        cf, cb = self.caption(fg, FG_PROMPT), self.caption(bg, BG_PROMPT)
        e = self.sts.encode([cf, cb], convert_to_tensor=True, normalize_embeddings=True)
        s = float((e[0] @ e[1]).clamp(0, 1))
        judges = [("SGS cosine", s, TAU)]
        if self.ce:
            z = float(predict(*self.ce, [clean(cf)], [clean(cb)], self.dev)[0])
            judges.append(("Trained cross-encoder", 1 / (1 + np.exp(-z)), 0.5))
        if self.blip2:
            tok = self.proc.tokenizer
            yes, no = (tok(w, add_special_tokens=False).input_ids[0] for w in ("yes", "no"))
            text = DEFAULT_PROMPTS[1].format(fg=clean(cf), bg=clean(cb))
            judges.append(("Zero-shot FlanT5", score(self.cap.language_model, tok, [text], yes, no, self.dev, 1)[0][0], 0.5))
        return {"fg": fg, "bg": bg, "n_people": n, "fg_caption": cf, "bg_caption": cb, "judges": judges}


def verdict(v, t):
    return "fits" if v >= t else "does not fit"


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>SGS demo</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#222}
img{max-height:260px;max-width:100%;background:#000}figure{margin:0}.row{display:flex;gap:1rem;flex-wrap:wrap}
.row figure{flex:1 1 240px}td,th{text-align:left;padding:.3rem 1.2rem .3rem 0;border-bottom:1px solid #ddd}</style>
<h1>Does the person fit the place?</h1>
<p>The photo is split into the people and the background, each part is captioned, and the judges compare the two
captions. This is a research demo: the judges are often wrong.</p>
<p><label>Photo: <input type=file id=f accept="image/*"></label></p><div id=out aria-live=polite></div>
<script>f.onchange=async()=>{if(!f.files[0])return;out.textContent='Working\\u2026';
try{out.innerHTML=await(await fetch('/run',{method:'POST',body:f.files[0]})).text()}
catch(e){out.textContent='The demo server did not answer.'}}</script>"""


def fragment(r):
    def fig(crop, name, text):
        data = base64.b64encode(cv2.imencode(".png", crop)[1].tobytes()).decode()
        return (f'<figure><img alt="{name} crop" src="data:image/png;base64,{data}">'
                f"<figcaption><b>{name}:</b> {html.escape(text)}</figcaption></figure>")
    rows = "".join(f"<tr><td>{n}<td>{v:.2f}<td>{t}<td><b>{verdict(v, t)}</b>" for n, v, t in r["judges"])
    note = "" if r["n_people"] else "<p><b>No person found:</b> the center of the image was used instead.</p>"
    return (f'{note}<div class=row>{fig(r["fg"], "People", r["fg_caption"])}'
            f'{fig(r["bg"], "Background", r["bg_caption"])}</div>'
            f"<table><tr><th>Judge<th>Score<th>Threshold<th>Verdict{rows}</table>")


def serve(demo, host, port):
    class H(BaseHTTPRequestHandler):
        def send(self, code, body):
            b = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.send(200, PAGE) if self.path == "/" else self.send(404, "not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path != "/run" or not 0 < n <= MAX_UPLOAD:
                return self.send(400, "Send one image of at most 20 MB.")
            im = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                return self.send(400, "That file could not be read as an image.")
            self.send(200, fragment(demo.run(im)))

    print(f"[demo] open http://localhost:{port}", flush=True)
    HTTPServer((host, port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description="Does the person in a photo fit the place?")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", help="Score one photo and print the result")
    g.add_argument("--serve", action="store_true", help="Start the web page")
    ap.add_argument("--out_dir", default=None, help="With --image: also save the two crops here")
    ap.add_argument("--judge", default=None, help="Trained cross-encoder folder (optional)")
    ap.add_argument("--captioner", default="blip", choices=["blip", "blip2"])
    ap.add_argument("--yolo", default="yolov8s-seg.pt", help="YOLOv8-seg weights (downloaded if missing)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    demo = Demo(args)
    if args.serve:
        return serve(demo, args.host, args.port)
    im = cv2.imread(args.image)
    if im is None:
        raise SystemExit(f"[ERR] cannot read {args.image}")
    r = demo.run(im)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        for side in ("fg", "bg"):
            cv2.imwrite(os.path.join(args.out_dir, f"{side}.png"), r[side])
    print(f"people found: {r['n_people']}\nperson caption:     {r['fg_caption']}\nbackground caption: {r['bg_caption']}")
    for n, v, t in r["judges"]:
        print(f"{n:22s} {v:.3f}  (fits from {t}): {verdict(v, t)}")


if __name__ == "__main__":
    main()
