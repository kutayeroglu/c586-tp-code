"""Ablation study of the trained judge (RESULTS.md, "Ablation of the trained judge").

train_cross_encoder.py changes three things at once compared with SGS's cosine: the model is trained on
real vs swapped pairs, it reads both captions together, and it starts from pre-trained weights. Here each
is changed on its own. Every variant uses the same data, split, swaps, loss, optimizer and number of steps
as train_cross_encoder.py (its functions are imported); only the named part differs:

  cross          the judge of the report: cross-encoder, pre-trained, all pairs
  bi             bi-encoder: each caption is embedded separately (mean pooling, as SGS's MiniLM) and the
                 logit is a * cosine + b with learned a, b: trained, but no joint reading
  cross_scratch  the cross-encoder with random initial weights: no pre-training
  cross_n<k>     the cross-encoder trained on k images, for the same number of steps as the full set
  cross_noppl    the cross-encoder trained and tested on BG captions with the people removed (strip_people)

Each variant is trained with several seeds (initial head, split, swaps, order) and evaluated on
  - the swap test: the 4632 DGM4 pristine test images, real vs swapped pairs (swap_test.derangement,
    seeds 0-2), and
  - DGM4plus (4632) vs the same real pairs.
AUROC with inconsistent = 1, as everywhere. The untrained cosine is evaluated on the same captions.

Also written: per-pair scores of every run (scores_<variant>_s<seed>.csv), for paired bootstrap tests.

Usage:
  python scripts/ablate_judges.py --pool pool.csv --pool_meta meta.csv --test_ids ids.txt --pos dgm4plus.csv \
      --out_dir results/ablation [--variants cross bi ...] [--seeds 0 1 2]
"""
import os
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")  # see semantic_fg_bg_blip.py

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from swap_test import derangement
from train_cross_encoder import BASE, read_captions

# ---------------------------------------------------------------- people in BG captions
PEOPLE = ("man men woman women person persons people boy boys girl girls child children kid kids baby babies "
          "couple couples group groups crowd crowds family families audience figure figures silhouette "
          "silhouettes silhouetted shadow shadows head heads face faces hand hands shoulder shoulders body bodies "
          "he she they him her them his their someone somebody lady ladies guy guys player players fan fans "
          "spectator spectators politician politicians president obama trump protester protesters protestor "
          "protestors demonstrator demonstrators officer officers policeman policemen soldier soldiers worker "
          "workers student students teacher teachers doctor doctors nurse nurses chef chefs cook firefighter "
          "firefighters fireman firemen actor actors actress singer singers musician musicians dancer dancers "
          "judge judges lawyer lawyers reporter reporters journalist journalists photographer photographers "
          "bride groom bishop pope priest queen king prince princess farmer farmers driver drivers passenger "
          "passengers customer customers boxer boxers referee coach team teams others other each suit suits").split()
PEOPLE_RE = re.compile(r"\b(" + "|".join(PEOPLE) + r")(?:'s|')?\b", re.I)
PLACE_PREP_RE = re.compile(r"\b(?:in front of|next to|in|on|at|near|inside|outside|behind|under)\s+(?=\S)", re.I)
FILLER = {"a", "an", "the", "two", "three", "four", "some", "many", "several", "is", "are", "there", "it", "and",
          "of", "with", "in", "on", "at", "to", "other", "young", "old", "large", "small", "dark", "place"}


def mentions_people(t):
    return bool(PEOPLE_RE.search(t))


def _content(t):
    return [w for w in re.findall(r"[a-z']+", t.lower()) if w not in FILLER]


def strip_people(t):
    """Keep the part of a BG caption that describes the place.

    Text before the first person word is kept up to the word that introduces the people ("a room with two
    people in silhouette" -> "a room"). If nothing is left, the first place phrase after the people is used
    ("two men standing in front of a building" -> "a building"). Otherwise "a place".
    """
    m = PEOPLE_RE.search(t)
    if not m:
        return t
    head = t[:m.start()]
    cut = [x for x in re.finditer(r"\b(?:with|of|where|while|as|and|behind|near|beside|around|next to|in front of|in|from)\b|,", head, re.I)]
    head = head[:cut[-1].start()].strip(" ,") if cut else ""
    if _content(head):
        return head
    rest = t[m.end():]
    for p in PLACE_PREP_RE.finditer(rest):
        phrase = rest[p.end():]
        q = PEOPLE_RE.search(phrase)
        if q:
            before = phrase[:q.start()]
            cut = [x for x in re.finditer(r"\b(?:with|of|where|while|as|and|behind|near|next to|in front of|in)\b|,", before, re.I)]
            phrase = before[:cut[-1].start()] if cut else ""
        phrase = phrase.strip(" ,")
        if _content(phrase):
            return phrase
    return "a place"


# ---------------------------------------------------------------- models
class BiEncoder(torch.nn.Module):
    """SGS's scorer made trainable: mean-pooled, normalized caption vectors; logit = a * cosine + b."""

    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(BASE)
        self.a = torch.nn.Parameter(torch.tensor(10.0))
        self.b = torch.nn.Parameter(torch.tensor(-3.0))

    def embed(self, enc):
        h = self.enc(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)


class Judge:
    def __init__(self, variant, device):
        self.device, self.bi = device, variant == "bi"
        self.tok = AutoTokenizer.from_pretrained(BASE)
        if self.bi:
            self.model = BiEncoder()
        elif variant == "cross_scratch":
            cfg = AutoConfig.from_pretrained(BASE, num_labels=1)
            self.model = AutoModelForSequenceClassification.from_config(cfg)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1)
        self.model.to(device)

    def _enc(self, *texts):
        return self.tok(*texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)

    def logits(self, fg, bg):
        fg, bg = [f"person: {x}" for x in fg], [f"place: {x}" for x in bg]
        if self.bi:
            m = self.model
            return m.a * (m.embed(self._enc(fg)) * m.embed(self._enc(bg))).sum(-1) + m.b
        return self.model(**self._enc(fg, bg)).logits[:, 0]

    @torch.inference_mode()
    def predict(self, fg, bg, bs=256):
        self.model.eval()
        return torch.cat([self.logits(fg[i:i + bs], bg[i:i + bs]).float().cpu() for i in range(0, len(fg), bs)]).numpy()


def train(variant, tr, va, seed, args, steps):
    """Same recipe as train_cross_encoder.train; epochs are cut to `steps` in total."""
    torch.manual_seed(seed); np.random.seed(seed)
    j = Judge(variant, args.device)
    opt = torch.optim.AdamW(j.model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps)))
                                              * max(0.0, (steps - s) / steps))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    vperm = derangement(len(va), np.random.default_rng(10_000 + seed))
    vfg, vbg = va.fg.tolist() * 2, va.bg.tolist() + [va.bg[k] for k in vperm]
    vy = np.r_[np.ones(len(va)), np.zeros(len(va))]
    best, state, done, ep, log = -1.0, None, 0, 0, []
    check = max(1, steps // args.epochs)  # validate as often as the full-data run does
    while done < steps:
        j.model.train()
        perm = derangement(len(tr), np.random.default_rng(seed * 1000 + ep))
        fg, bg = tr.fg.tolist() * 2, tr.bg.tolist() + [tr.bg[k] for k in perm]
        y = np.r_[np.ones(len(tr)), np.zeros(len(tr))]
        order = np.random.default_rng(seed * 1000 + ep + 500).permutation(len(y))
        for i in range(0, len(order), args.batch_size):
            if done >= steps:
                break
            b = order[i:i + args.batch_size]
            loss = loss_fn(j.logits([fg[k] for k in b], [bg[k] for k in b]),
                           torch.tensor(y[b], dtype=torch.float32, device=args.device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            done += 1
            if done % check == 0 or done == steps:
                a = float(roc_auc_score(vy, j.predict(vfg, vbg))); j.model.train()
                log.append({"step": done, "val_auroc": a})
                if a > best:
                    best, state = a, {k: v.detach().cpu().clone() for k, v in j.model.state_dict().items()}
        ep += 1
    j.model.load_state_dict(state)
    return j, best, log


def auroc(incons, cons):
    return float(roc_auc_score(np.r_[np.ones(len(incons)), np.zeros(len(cons))], -np.r_[incons, cons]))


def main():
    ap = argparse.ArgumentParser(description="Ablation study of the trained caption judge")
    ap.add_argument("--pool", required=True, help="Captions of the DGM4 pristine pool (training + test negatives)")
    ap.add_argument("--pool_meta", required=True, help="meta.csv of the pool crops (drops YOLO fallback images)")
    ap.add_argument("--test_ids", required=True, help="Ids of the test negatives, never trained on")
    ap.add_argument("--pos", required=True, help="Captions of DGM4plus, by the same captioner")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--variants", nargs="+", default=["cross", "bi", "cross_scratch", "cross_noppl",
                                                       "cross_n1000", "cross_n5000", "cross_n20000"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_swaps", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pool, _ = read_captions(args.pool)
    pos, _ = read_captions(args.pos)
    test_ids = {l.strip() for l in open(args.test_ids, encoding="utf-8") if l.strip()}
    neg = pool[pool.id.isin(test_ids)].reset_index(drop=True)
    meta = pd.read_csv(args.pool_meta, dtype={"id": str})
    fallback = set(meta.loc[meta.fallback != "none", "id"])
    df = pool[~pool.id.isin(test_ids | fallback)].sort_values("id").reset_index(drop=True)
    for d in (df, neg, pos):
        d["bg_orig"] = d["bg"]
    perms = [derangement(len(neg), np.random.default_rng(k)) for k in range(args.n_swaps)]
    print(f"[info] {len(df)} training + validation images, {len(neg)} test negatives, {len(pos)} DGM4plus")

    rows = []
    for variant in args.variants:
        for d in (df, neg, pos):
            d["bg"] = [strip_people(t) for t in d.bg_orig] if variant.endswith("_noppl") else d["bg_orig"]
        for seed in args.seeds:
            t0 = time.time()
            rng = np.random.default_rng(seed)
            is_val = np.zeros(len(df), bool)
            is_val[rng.choice(len(df), size=int(round(args.val_frac * len(df))), replace=False)] = True
            tr, va = df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
            steps = args.epochs * int(np.ceil(2 * len(tr) / args.batch_size))
            m = re.match(r"cross_n(\d+)$", variant)
            if m:
                tr = tr.sample(n=int(m.group(1)), random_state=seed).reset_index(drop=True)
            j, val, log = train(variant, tr, va, seed, args, steps)
            fg, bg = neg.fg.tolist(), neg.bg.tolist()
            real, plus = j.predict(fg, bg), j.predict(pos.fg.tolist(), pos.bg.tolist())
            swaps = [j.predict(fg, [bg[k] for k in p]) for p in perms]
            r = {"variant": variant, "seed": seed, "n_train": len(tr), "steps": steps, "val_auroc": val,
                 "swap_auroc": float(np.mean([auroc(s, real) for s in swaps])), "dgm4plus_auroc": auroc(plus, real),
                 "seconds": time.time() - t0, "log": log}
            rows.append(r)
            out = pd.concat([pd.DataFrame({"set": "neg_real", "id": neg.id, "logit": real}),
                             pd.DataFrame({"set": "pos_real", "id": pos.id, "logit": plus})]
                            + [pd.DataFrame({"set": f"swap{k}", "id": neg.id, "logit": s}) for k, s in enumerate(swaps)])
            out.to_csv(os.path.join(args.out_dir, f"scores_{variant}_s{seed}.csv"), index=False, float_format="%.6f")
            print(f"[run] {variant} seed {seed}: n {len(tr)}, val {val:.4f}, swap {r['swap_auroc']:.4f}, "
                  f"DGM4plus {r['dgm4plus_auroc']:.4f} ({r['seconds']:.0f} s)", flush=True)
            with open(os.path.join(args.out_dir, "runs.json"), "w", encoding="utf-8") as f:
                json.dump({"args": vars(args), "runs": rows}, f, indent=2)
            del j; torch.cuda.empty_cache()

    t = pd.DataFrame(rows).drop(columns="log")
    g = t.groupby("variant", sort=False)[["val_auroc", "swap_auroc", "dgm4plus_auroc"]].agg(["mean", "min", "max"])
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
