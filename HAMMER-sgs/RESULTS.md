# Results

Runs of the SGS pipeline on MareNostrum5 with `slurm_scripts/mn5/sgs.sh`.
Output files are in `/gpfs/projects/etur166/boga222803/hammer-sgs/results/<jobid>/`. Scores use `scripts/score_sgs.py`.

## Replication of the SGS paper's Table 1

Job 49469599 (2026-11-27): `SPLIT=all`, `STAGE=all`, `--qos=acc_ehpc`. It took 37 minutes on 1 H100; most of that is the semantic stage, which runs on CPU.
Files: `semantic_blip_all.csv`, `scores_all.txt`, and `crops_sha256.txt` (one sha256 per crop in `crops/all/{fg,bg}`, recorded 2026-11-28 before any rerun). The crops are now kept as `crops/all.tar` (see "Other runs", 2026-11-30); to check them against it: `mkdir -p /tmp/c && tar -xf /gpfs/projects/etur166/boga222803/hammer-sgs/crops/all.tar -C /tmp/c fg bg && cd /tmp/c && sha256sum -c --quiet /gpfs/projects/etur166/boga222803/hammer-sgs/results/49469599/crops_sha256.txt` (use `$TMPDIR` inside a job).

The evaluation is one-class: every sample is FG–BG inconsistent. So Acc is the fraction labelled Mismatch at τ = 0.55, and F1 = 2·Acc/(1+Acc).

| | N | s~FB mean±sd | median | % Mismatch | Acc / F1 |
|---|---|---|---|---|---|
| Paper (Table 1) | 4632 | 0.264±0.158 | 0.238 | 94.3 | 0.943 / 0.971 |
| Job 49469599 | 4632 | 0.265±0.157 | 0.239 | 94.6 | 0.946 / 0.972 |

N matches exactly, and the score statistics agree to within 0.001. Acc is 0.3 points higher, which is about 14 of 4632 samples. Two likely causes:
- For each shared id (see below), which image is kept depends on record order. Ours is train → val → test, which may differ from the authors' original `metadata.json`.
- Our image has newer packages than the authors probably used (transformers 5.21.0, ultralytics 8.4.190), which can change BLIP captions and YOLO masks slightly.

The paper's numbers were read from the arXiv HTML version (https://arxiv.org/html/2509.26039, Table 1), not the PDF. The paper reports no HAMMER+SGS results, so this table is the only SGS result to compare against.

## Where N = 4632 comes from

The paper's "Extended DGM4" set is DGM4plus: 5000 samples (2000 origin, 1500 text_attribute, 1500 text_swap). Its N = 4632 is the number of distinct `id` values among them.

- Crops are named `<id>.png`, and the upstream crops script skips an id whose crops already exist.
- 368 ids are each shared by two different images, all of them text-manipulated (text_attribute / text_swap). The second image of each is skipped: 5000 − 368 = 4632.
- Running the splits separately gives more pairs, because some shared ids fall in different splits:

| Split | Samples | Distinct ids | Shared ids |
|---|---|---|---|
| train | 3500 | 3314 | 186 |
| val | 750 | 737 | 13 |
| test | 750 | 743 | 7 |
| per split, total | 5000 | 4794 | |
| all at once | 5000 | 4632 | 368 |

Neither paper (SGS, arXiv 2509.26039; DGM4plus, arXiv 2509.26047), nor the HAMMER-sgs repo, nor the DGM4plus site mentions the shared ids.
They likely come from DGM4plus's generator (`src/Datasetgen.py` in `Gaganx0/DGM4plus`):
- It assigns an id from a counter before generating the image.
- It doesn't give the id back when the sample is rejected (face check, text, pHash dedup).
- After a resumed run, it restarts the counter at `1 + len(existing_records)` (line 1644), which is below the highest id already used.

The released ids carry prefixes (`100<n>` origin, `200<n>` text) that the generator doesn't add, so connecting the two is an inference.

To match the paper, `SPLIT=all` merges the three splits into one JSON and one crops folder. It reports `OK:4632 Skipped:368 Missed/failed:0`.

## Other runs

In date order.

- Job 49468337 (2026-11-27): debug run with `SPLIT=val` and `SEMANTIC_ARGS="--max_images 50"`, on `acc_debug`, 1 min 22 s. Crops: `OK:737 Skipped:13`. All 50 rows were labelled Mismatch, which is expected since every sample is inconsistent.
- Job 49494928 (2026-11-28): crops with masks, `STAGE=crops SPLIT=all CROPS_ARGS="--save_masks"`, on `acc_debug`, 1 min 52 s. It reported `OK:4632 Skipped:368`, wrote 4632 mask pairs to `crops/all/masks/`, and needed no center-square fallback.
  - All 9264 crops are byte-identical to job 49469599's (checked against `results/49469599/crops_sha256.txt`). YOLO is reproducible on MN5's H100s, so job 49469599 remains the clean BLIP-base baseline for these crops.
  - The same crops made on a laptop GPU (RTX 4060) differed in 6044 of 9264 files, so crops should always be made on MN5.
  - Files in `results/49494928/`: `masks_sha256.txt` (one sha256 per file in `crops/all/masks/`, including its `meta.csv`) and a copy of `meta.csv` (per image: `n_persons`, `fallback`, `fg_area_frac`). Persons merged per image (1 / 2 / 3): 1033 / 1588 / 2011; the foreground covers 7–77% of the image (median 42%).
  - A backup of the replication crops, `crops/all_49469599/`, was deleted on 2026-11-28 after `crops/all` was rechecked against the checksums.
- Job 49496019 (2026-11-28): crops with masks on the DGM4 pristine candidate pool, `SPLIT=dgm4_pool STAGE=crops CROPS_ARGS="--save_masks"`, on `acc_debug`, 16 min 52 s. `OK:60931`; YOLO found no person in 1321 images (center-square fallback).
  - Its `meta.csv` is kept in `results/49496019/meta.csv`; the pool crops themselves (~244k files) were deleted on 2026-11-30, since only the person counts were needed.
  - YOLO persons per image (0 / 1 / 2 / 3): 1321 / 3081 / 25026 / 31503. DGM4plus needs 1033 / 1588 / 2011, so the negatives can match its person mix exactly.
- DGM4 pristine negatives (2026-11-30): `scripts/sample_dgm4_pristine.py --no_copy` on MN5 (seed 0) picked 4632 images matching DGM4plus's person counts exactly (1033 / 1588 / 2011), by source: Guardian 2512, BBC 866, USA Today 685, Washington Post 569. The chosen images were streamed from `dgm4_pool.tar` into `datasets/dgm4_pristine.tar` (192 MB, sha256 181a5d52…18f9) without unpacking. Report and ids list: `results/dgm4_pristine_sampling/`.
- Job 49530073 (2026-11-30): crops with masks on the negatives, `SPLIT=dgm4_pristine STAGE=crops CROPS_ARGS="--save_masks"`, on `acc_debug`, 1 min 51 s. `OK:4632`, no fallback, and the person counts reproduce the sample exactly (1033 / 1588 / 2011).
  - The foreground covers 1–97% of the image (median 47%), against 7–77% (median 42%) for DGM4plus: same person mix, but a somewhat wider and larger spread of foreground size. Worth checking whether scores depend on `fg_area_frac`.
- GPU captioning checks (2026-11-30), `STAGE=semantic SPLIT=all` on `acc_debug`, with the extended `semantic_fg_bg_blip.py` (commit c0169d2):
  - Job 49533513, BLIP-base on GPU, batch 1 (`SEMANTIC_ARGS="--caption_device cuda"`), 14 min 51 s: all 4632 captions and scores identical to job 49469599's CPU run, no label flips. About 12 captions/s.
  - Job 49533888, BLIP-base on GPU, batch 32 (`--caption_device cuda --batch_size 32`), 3 min 41 s: again identical to job 49469599. About 60 captions/s. This is the C0 setup for the degradation grid.
  - Job 49533964, BLIP2-FlanT5-XL without a prompt (C1), fp16, batch 32, on 1000 random DGM4plus pairs (`ids/dgm4plus_speed1000.txt`, seed 0), 2 min 9 s: 2000 captions in 30 s, about 65 captions/s; no errors. A first look at C1 on these 1000 pairs: s 0.295±0.157 (median 0.272), 93.2% Mismatch at τ = 0.55, against 0.265±0.157 and 94.6% for BLIP-base on all 4632.
- Crops stored as tars (2026-11-30): `crops/all`, `crops/dgm4_pristine` and the old debug `crops/val` were ~38.5k small files on GPFS. `crops/all.tar` (sha256 d47532c6…8b85) and `crops/dgm4_pristine.tar` (sha256 4d9ebf78…d000) hold fg/, bg/ and masks/ (18,529 files each), identical file by file to the folders; `all.tar` also matches `results/49469599/crops_sha256.txt` and `results/49494928/masks_sha256.txt`. The folders were then deleted. `sgs.sh` now writes and reads these tars, tested with:
  - Job 49534844, `STAGE=semantic SPLIT=all`, BLIP-base on GPU, batch 32, crops unpacked from `all.tar`: identical to job 49469599.
  - Job 49534911, `STAGE=all SPLIT=val CROPS_ARGS="--save_masks"`, then BLIP2 with the C2 prompts (`FG_PROMPT`/`BG_PROMPT`) on 50 pairs: `OK:737 Skipped:13`, `crops/val.tar` written (737 fg, 737 bg, 1474 masks, `meta.csv`), prompts passed intact, short C2 answers ("a man with a backpack" / "football field"), no errors. `val.tar` replaces the old `crops/val` from job 49468337.
- `degrade.sh` smoke tests (2026-11-30), `CAPTIONER=C0 IDS_TAG=smoke DEGS="blur3 noise3 warp3"` (20 + 20 random ids, `ids/{all,dgm4_pristine}_smoke.txt`, seed 1), on `acc_debug`, run from a scratch copy of the code (so the manifests say commit `unknown`):
  - Job 49536170, 4 min 17 s: 2 × 10 conditions, each crop set captioned once, FG-only and BG-only served from the caption caches. `eval_degradation.py` (9a) loads it: 400 rows, no errors.
  - Jobs 49536660 (node as02r1b12) and 49536796 (node as01r2b17), the same with `degraded_sha256.txt`: the degraded crops (120 per dataset, plus 40 warped masks) are byte-identical between the two nodes and to the same crops made on a laptop CPU (i5-12450HX) with the same image. Captions and scores are identical in all three jobs. Degradation is reproducible across machines.
