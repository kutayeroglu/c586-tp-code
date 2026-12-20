# Judging global scene inconsistencies from captions

Does the person in a photo fit the place they are in? This folder extends Segmentation-Guided Scoring (SGS) for
CmpE 586. SGS cuts a photo into the people and the background, captions both, and compares the two captions by
cosine similarity. We replicate it, test it on real photos as well, and replace the cosine with language judges:
zero-shot FlanT5 and a cross-encoder trained, without manual labels, on caption pairs swapped between real photos.

- [RESULTS.md](RESULTS.md): every result, with the job that produced it
- [PLAN.md](PLAN.md): the degradation study; [PROMPT_TESTS.md](PROMPT_TESTS.md): caption prompt tests

## Setup

Docker (Python 3.11, PyTorch for CUDA 12.6; also runs on a CPU):

```bash
docker build -t hammer-sgs .
```

Or use the published image (same dependencies; mount the current scripts, because it may contain older ones):

```bash
docker pull ghcr.io/kutayeroglu/hammer-sgs:latest
docker run --rm -it -p 7860:7860 -v "$PWD/scripts:/workspace/scripts:ro" ghcr.io/kutayeroglu/hammer-sgs:latest bash
```

Or a virtual environment, with Python 3.11:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Demo

One photo in; the two crops, their captions and the judges' scores out. The first run downloads about 1.1 GB of
models (YOLOv8-seg, BLIP, MiniLM). No GPU is needed.

```bash
# web page: open http://localhost:7860 and choose a photo
docker run --rm -p 7860:7860 hammer-sgs python scripts/demo.py --serve --host 0.0.0.0

# command line
python scripts/demo.py --image photo.jpg --out_dir demo_out
```

| Option | Effect |
|---|---|
| `--judge DIR` | also score with the trained cross-encoder (`DIR` is the `--out_dir` model folder of `train_cross_encoder.py`; the weights are not in git) |
| `--captioner blip2` | use BLIP2-FlanT5-XL with the report's full-sentence instructions (C2f), and add the zero-shot FlanT5 judge; needs about 16 GB of disk and 10 GB of memory |
| `--device cpu` / `cuda` | default: the GPU if there is one |

Example (DGM4plus image of a chef standing outdoors, an inconsistent scene), with `--captioner blip2 --judge DIR`:

```
people found: 1
person caption:     a chef in a white uniform
background caption: a restaurant with a chef in a hat
SGS cosine             0.615  (fits from 0.55): fits
Trained cross-encoder  0.982  (fits from 0.5): fits
Zero-shot FlanT5       0.524  (fits from 0.5): fits
```

All three are wrong here, for the reason the report discusses: the background caption describes the blacked-out chef
and invents a restaurant. The 0.5 thresholds of the two language judges are for display only.

## Scripts

| Step | Script |
|---|---|
| Build and sample the real photos (from DGM4) | `build_dgm4_pristine.py`, `sample_dgm4_pristine.py` |
| Crop people and background | `make_fg_bg_crops_yolo.py` |
| Caption the crops, SGS cosine | `semantic_fg_bg_blip.py` |
| Score against the paper, balanced AUROC, swap test | `score_sgs.py`, `balanced_eval.py`, `swap_test.py` |
| Blur, noise and warp the crops; evaluate | `degrade_crops.py`, `eval_degradation.py` |
| Ask BLIP2 about the whole image | `vqa_consistency.py`, `eval_vqa.py` |
| Zero-shot judge, trained judge, evaluation | `llm_judge.py`, `train_cross_encoder.py`, `eval_judge.py` |
| Ablation of the trained judge | `ablate_judges.py` |
| Demo | `demo.py` |

Each script explains its options with `--help`.

## Running the pipeline

Data: DGM4plus (from its authors) as `<split>.json` plus an `images/` folder, and
[DGM4](https://huggingface.co/datasets/rshaojimmy/DGM4) for the real photos.

```bash
python scripts/make_fg_bg_crops_yolo.py --data dgm4plus/train/train.json --img_root dgm4plus/train/images \
    --out_dir crops --save_masks
python scripts/semantic_fg_bg_blip.py --fg_dir crops/fg --bg_dir crops/bg --out_csv results/dgm4plus.csv \
    --caption_device cuda
python scripts/score_sgs.py results/dgm4plus.csv
python scripts/balanced_eval.py --pos results/dgm4plus.csv --neg results/real_photos.csv
python scripts/swap_test.py results/real_photos.csv
```

The full runs used SLURM on MareNostrum5: `slurm_scripts/mn5/` (`sgs.sh`, `degrade.sh`, `vqa.sh`, `judge.sh`,
`train.sh`). The ablation reads the captions those runs saved:

```bash
python scripts/ablate_judges.py --pool pool.csv --pool_meta meta.csv --test_ids test_ids.txt \
    --pos dgm4plus.csv --out_dir results/ablation
```

## License

MIT, see [LICENSE](LICENSE). Based on the SGS code released with
[SGS: Segmentation-Guided Scoring for Global Scene Inconsistencies](https://arxiv.org/abs/2509.26039).
