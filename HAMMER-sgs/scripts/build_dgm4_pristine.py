"""Build the DGM4 pristine candidate pool used as negatives (see PLAN.md, "Negatives").

From the extracted dgm4_origin.tar (DGM4/origin/... + DGM4/metadata/*.json):
  1. take pristine records (fake_cls == "orig"), one per image (train lists many twice);
  2. keep images with --min_faces..--max_faces MTCNN boxes (default 2-3: DGM4plus allows 1-3,
     but every DGM4 pristine image has at least 2);
  3. face-aware crop to 400x256 like DGM4plus: scale to cover 400x256, cut a window centered on
     the faces, and drop the image if any face box falls outside it;
  4. write <out_dir>/images/<id>.jpg and <out_dir>/<out_dir name>.json in DGM4plus's metadata format
     (e.g. dgm4_pool/dgm4_pool.json, the layout sgs.sh expects for SPLIT=dgm4_pool).

The person-mix sampling happens later, from YOLO person counts made on MN5.

Usage:
    python scripts/build_dgm4_pristine.py --dgm4_root ~/datasets/dgm4 --out_dir <dir>/dgm4_pool
"""
import argparse
import collections
import json
from pathlib import Path

from PIL import Image

W, H = 400, 256  # DGM4plus resolution


def face_window(w, h, boxes):
    """Scale factor and 400x256 window (x0, y0) centered on the faces; None if a face doesn't fit."""
    s = max(W / w, H / h)
    sw, sh = w * s, h * s
    b = [[v * s for v in box] for box in boxes]
    cx = (min(x[0] for x in b) + max(x[2] for x in b)) / 2
    cy = (min(x[1] for x in b) + max(x[3] for x in b)) / 2
    x0 = min(max(cx - W / 2, 0), sw - W)
    y0 = min(max(cy - H / 2, 0), sh - H)
    if not all(x[0] >= x0 and x[2] <= x0 + W and x[1] >= y0 and x[3] <= y0 + H for x in b):
        return None
    return s, x0, y0


def main():
    ap = argparse.ArgumentParser(description="Build the DGM4 pristine candidate pool (400x256, 2-3 faces)")
    ap.add_argument("--dgm4_root", required=True, help="Folder that contains DGM4/origin and DGM4/metadata")
    ap.add_argument("--out_dir", required=True, help="Writes images/<id>.jpg and <out_dir name>.json here")
    ap.add_argument("--min_faces", type=int, default=2)
    ap.add_argument("--max_faces", type=int, default=3)
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the cropped images")
    args = ap.parse_args()

    root = Path(args.dgm4_root).expanduser()
    out = Path(args.out_dir); (out / "images").mkdir(parents=True, exist_ok=True)

    # 1. pristine records, one per image, in a fixed order (train, val, test, then file order)
    by_img = {}
    for split in ("train", "val", "test"):
        for r in json.load(open(root / "DGM4" / "metadata" / f"{split}.json", encoding="utf-8")):
            if r.get("fake_cls") == "orig" and r["image"] not in by_img:
                by_img[r["image"]] = dict(r, dgm4_split=split)

    stats = collections.Counter(pristine=len(by_img))
    records = []
    for r in by_img.values():
        boxes = r.get("mtcnn_boxes") or []
        # 2. face count
        if not args.min_faces <= len(boxes) <= args.max_faces:
            stats["dropped_face_count"] += 1; continue
        im = Image.open(root / r["image"]).convert("RGB")
        w, h = im.size
        # 3. face-aware crop
        win = face_window(w, h, boxes)
        if win is None:
            stats["dropped_face_outside_window"] += 1; continue
        s, x0, y0 = win
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        x0, y0 = round(x0), round(y0)
        im = im.crop((x0, y0, x0 + W, y0 + H))
        # 4. write image + record (boxes moved to crop coordinates)
        name = f"{r['id']}.jpg"
        im.save(out / "images" / name, "JPEG", quality=args.quality)
        records.append({
            "id": r["id"],
            "image": name,
            "text": r["text"],
            "fake_cls": "orig",
            "fake_image_box": [],
            "fake_text_pos": [],
            "mtcnn_boxes": [[round(b[0] * s) - x0, round(b[1] * s) - y0, round(b[2] * s) - x0, round(b[3] * s) - y0]
                            for b in boxes],
            "source": r["image"].split("/")[2],
            "dgm4_split": r["dgm4_split"],
            "dgm4_image": r["image"],
            "orig_size": [w, h],
        })
        stats["kept"] += 1

    json_path = out / f"{out.resolve().name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f)
    print(dict(stats))
    print("faces:", dict(sorted(collections.Counter(len(r["mtcnn_boxes"]) for r in records).items())))
    print("sources:", dict(collections.Counter(r["source"] for r in records)))
    print(f"wrote {len(records)} images to {out / 'images'} and {json_path}")


if __name__ == "__main__":
    main()
