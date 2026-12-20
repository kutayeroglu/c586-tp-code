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
  - First look at captions (job 49536170, C0, strongest levels, 40 pairs only): no caption contains a quality word (blurry, noisy, distorted, …). Instead the degraded captions change content ("a silhouette of a man holding a cross" → "… holding a gun"; animals and objects appear) and mention the mask more ("shadow", "silhouetted"). If this holds in the pilot, BLIP-base's effect works through content changes and mask words rather than quality words (relevant to H1, H2).

## Pilot: degradation grid on 200 + 200 pairs (2026-11-30)

Jobs 49537183 (C0, 13 min), 49537808 (C2, 15.5 min), 49538280 (C2f, 15 min): `degrade.sh` with `IDS_TAG=pilot` (200 DGM4plus + 200 DGM4 pristine ids, seed 0, `ids/{all,dgm4_pristine}_pilot.txt`), all 28 conditions, commit 1aa0728, starting severities. Evaluated with `scripts/eval_degradation.py` (τ\* on a 20% clean calibration split, i.e. 80 pairs; flips on the other 320; the clean AUROC and max \|ΔAUROC\| columns below are on all 400 pairs; 1000 bootstrap resamples). The full tables (`metrics.md`), CSVs and plots per captioner are in `results/pilot_eval_2026-11-30.tar`.

| Captioner | clean AUROC | clean mean s, pos / neg | % Mismatch at 0.55, pos / neg | τ\* | mean flip rate at τ\*, level 1 / 2 / 3 | largest \|ΔAUROC\| | BG captions with mask words, clean → blur3_both | words per caption |
|---|---|---|---|---|---|---|---|---|
| C0 (BLIP-base) | 0.567 | 0.265 / 0.319 | 94.0 / 86.5 | 0.434 | 0.143 / 0.184 / 0.236 | 0.055 | 0.29 → 0.69 | 9.4 |
| C2 (BLIP2, person/place prompts) | 0.558 | 0.151 / 0.196 | 99.0 / 92.5 | 0.478 | 0.049 / 0.067 / 0.091 | 0.048 | 0.01 → 0.04 | 3.4 |
| C2f (C2 + full sentences) | 0.609 | 0.206 / 0.280 | 98.0 / 90.5 | 0.387 | 0.118 / 0.151 / 0.200 | 0.060 | 0.24 → 0.48 | 8.0 |

Flip rates at level 3 by target (FG only / BG only / both):

| Captioner | blur | noise | warp |
|---|---|---|---|
| C0 | 0.225 / 0.234 / 0.319 | 0.216 / 0.247 / 0.275 | 0.134 / 0.222 / 0.250 |
| C2 | 0.059 / 0.091 / 0.119 | 0.075 / 0.075 / 0.109 | 0.075 / 0.087 / 0.128 |
| C2f | 0.122 / 0.237 / 0.253 | 0.131 / 0.228 / 0.241 | 0.131 / 0.216 / 0.237 |

Findings (pilot scale; the full grids will confirm or not):
- **On clean data, SGS separates the classes only slightly better than chance.** Clean AUROC is 0.56–0.61 for all three captioners (C0 0.567 [0.511, 0.622], C2 0.558 [0.503, 0.613], C2f 0.609 [0.551, 0.662]; bootstrap 95% CIs, 2000 resamples; `scripts/balanced_eval.py --pos <jobid>/all/clean.csv --neg <jobid>/dgm4_pristine/clean.csv`), and 86–93% of the pristine (consistent) pairs are also labelled Mismatch at τ = 0.55, so a flagged pair is inconsistent only ~52% of the time. Confirmed for C0 on the full sets (below). Negatives were needed to see this.
- **Degradations change many decisions but not overall detection.** Flips grow with severity (C0: 14% at level 1, 24% at level 3) and are largest when both sides are degraded, but they go both ways, so AUROC and F1 change little (almost every CI includes 0). Degradation mostly reshuffles decisions near the threshold. BG warp is the clearest one-directional effect (C0 warp3_bg/both: Δs −0.03 to −0.05, CIs exclude 0).
- **No quality-word leakage:** at most 1.3% of captions contain a quality word, for every captioner and condition. H1 and H2 as stated (quality words in captions) don't hold for these captioners. What changes instead is content (hallucinated objects) and mask words: with C0, BG captions mentioning a silhouette or shadow go from 29% to 69% under blur3_both.
- **C2 looks robust, but mostly because its answers are short.** C2 cuts flips to about a third of C0's and nearly removes mask words. C2f, the same instruction with full-sentence answers, brings flips back to 12–20% and mask words to 24–48%. So most of C2's robustness comes from answer length (1–3 word answers leave little to change), not from the instruction itself. The C2 vs C2f comparison was added for this.
- **Severities:** level 1 already flips 5–14% of decisions, and effects grow steadily to level 3, so the starting severities give a usable range; keeping them for the full grids is proposed.
- Caveat: a flip rate also depends on how many scores lie near τ\*, which differs between captioners; AUROC and Δs are the threshold-free counterparts.

## SGS on balanced data: clean C0 on the full sets (2026-11-30)

Job 49539350: `STAGE=semantic SPLIT=dgm4_pristine SEMANTIC_ARGS="--caption_device cuda --batch_size 32"` on `acc_debug`, 2 min 47 s: C0 (the paper's setup) on all 4632 DGM4 pristine negatives, no degradation, no errors. Compared with the 4632 DGM4plus positives of job 49469599 (identical to C0 on GPU, see above). Numbers from `scripts/balanced_eval.py --pos results/49469599/semantic_blip_all.csv --neg results/49539350/semantic_blip_dgm4_pristine.csv`.

| | N | s mean±sd | median | % labelled Mismatch at τ = 0.55 |
|---|---|---|---|---|
| DGM4plus (inconsistent) | 4632 | 0.265±0.157 | 0.239 | 94.6 |
| DGM4 pristine (consistent) | 4632 | 0.313±0.198 | 0.281 | 87.9 |

- AUROC 0.563, 95% CI [0.551, 0.575] (bootstrap, 2000 resamples): slightly better than chance (0.5), far from a usable detector.
- At the paper's τ = 0.55: true positive rate 0.946, false positive rate 0.879, precision 0.518 (base rate 0.5), balanced accuracy 0.533, F1 0.670.
- Even the best threshold chosen on this same data (optimistic) reaches only balanced accuracy 0.562 (τ = 0.336) or F1 0.673 (τ = 0.623).
- So the paper's 94.3% (one-class, DGM4plus only) mostly measures that a person crop and a background crop get dissimilar captions, which holds for consistent images too.
- Caveats: the negatives are assumed consistent (unmanipulated news photos), and they're real photos while DGM4plus is synthetic (gpt-image-1), so part of the score difference may come from the domain.

### Swap test: SGS on deliberately mismatched pairs from the same domain (2026-11-30)

DGM4plus (synthetic, gpt-image-1) and DGM4 pristine (real news photos) differ in domain as well as in consistency. To test SGS without that difference, the FG caption of each pristine image is paired with the BG caption of a different, random pristine image (a random permutation with no fixed points), giving clearly inconsistent pairs from the same domain, and the swapped pairs are scored against the real ones with the same MiniLM similarity. No new captions are needed. Script: `scripts/swap_test.py <clean CSV of the negatives> --n_shuffles N` (shuffle k uses seed k).

Each shuffle is one random re-pairing; its AUROC puts the swapped pairs (label inconsistent) and the real pairs (label consistent) in one pool and measures how well s separates them (0.5 = not at all, 1 = perfectly). The real pairs are the same in every shuffle; only the swapped ones change.

| Captions | pairs per group (swapped / real) | shuffles | AUROC per shuffle | mean s, swapped / real |
|---|---|---|---|---|
| C0, full set (`results/49539350/semantic_blip_dgm4_pristine.csv`) | 4632 / 4632 | 3 | 0.636, 0.630, 0.631 | 0.222–0.226 / 0.313 |
| C0, pilot negatives (`results/49537183/dgm4_pristine/clean.csv`) | 200 / 200 | 20 | mean 0.622 (range 0.589–0.657) | |
| C2, pilot negatives (`results/49537808/dgm4_pristine/clean.csv`) | 200 / 200 | 20 | mean 0.546 (range 0.516–0.581) | |
| C2f, pilot negatives (`results/49538280/dgm4_pristine/clean.csv`) | 200 / 200 | 20 | mean 0.610 (range 0.573–0.640) | |

Even a person paired with an unrelated photo's background is separated from the real pairing only at AUROC ≈ 0.6; at τ = 0.55 the real pairs are labelled Mismatch 87.9% of the time and the swapped ones 97.9–98.1% (C0, full set). C2's short answers make it worse. This is the cleanest evidence that the weakness is in the method: captions of a person crop and of a background crop describe different things, so their text similarity is low whether or not the scene is consistent.

### Asking BLIP2 about the full image instead (2026-11-30)

Job 49540488 (`slurm_scripts/mn5/vqa.sh`, `IDS_TAG=pilot`, 1 min 33 s, run from a scratch copy, so commit `unknown`): `scripts/vqa_consistency.py` asks BLIP2-FlanT5-XL a yes/no question about each full pilot image (200 + 200) and scores p_yes = P(yes) / (P(yes) + P(no)) of the first answer token (checked locally: the generated answer agrees with it). AUROC on the same 320 evaluation pairs as the pilot (low p_yes = inconsistent; below 0.5 = the wrong way round), from `scripts/eval_vqa.py results/49540488 --compare <pilot eval_C0, eval_C2, eval_C2f>`:

| Detector | AUROC [95% CI] | answers "no": DGM4plus / pristine |
|---|---|---|
| Q0 "Does the person in this image belong in this setting?" | 0.385 [0.325, 0.450] | 1% / 13% |
| Q1 "Is the background of this image consistent with the people in it?" | 0.217 [0.170, 0.268] | 97% / 99% |
| Q2 "Do the people in this image fit the place they are in?" | 0.528 [0.466, 0.593] | 0% / 7% |
| SGS C0 / C2 / C2f (clean, same pairs) | 0.537 / 0.547 / 0.586 | |

- BLIP2 mostly answers the same way regardless of the image ("yes" for Q0 and Q2, "no" for Q1): answer bias rather than a judgement.
- Where there is a signal, it points the wrong way: the inconsistent DGM4plus images get *more* "yes, it fits" than the real, consistent photos. The likely cause is domain: the synthetic images look clean and well composed, the real ones don't. So with DGM4plus vs DGM4 pristine, a detector can partly succeed or fail on synthetic vs real rather than on consistency; the swap test above avoids this.
- Not pursued further for the progress report (see PLAN.md, "Scope after the pilot").

## A language judge instead of the cosine (2026-11-30)

SGS's last step compares the FG caption and the BG caption with MiniLM cosine similarity, which measures shared topic, not whether the person fits the place. Here only that step changes: `scripts/llm_judge.py` gives both captions to FlanT5-XL (text only: the language model of the BLIP2-FlanT5-XL checkpoint, which BLIP2 keeps frozen; no image) in one yes/no question and scores p_yes = P(yes) / (P(yes) + P(no)) of the first answer token. The captions are the existing ones; nothing is re-captioned.

Questions (`{fg}`, `{bg}` = the captions):
- P0: "Person: {fg}. Place: {bg}. Question: Is it plausible that this person is in this place? Answer:"
- P1: "Question: One part of a photo shows {fg}. The rest of the photo shows {bg}. Do these two parts belong to the same real photo? Answer:"
- P2: "Question: Would you expect to see {fg} in {bg}? Answer:"

Sanity check (local, hand-written pairs): P0 gives 0.97–1.00 for fitting pairs (football player / stadium, surgeon / operating room, suit / office, swimsuits / beach) and 0.01–0.06 for odd ones, except suit / snowy mountain top (0.60); P1 separates them too (0.42–0.73 vs 0.03–0.06).

Job 49541664 (`slurm_scripts/mn5/judge.sh`, 3 min 54 s, run from a scratch copy, so commit `unknown`): all three questions on the full C0 sets (jobs 49469599, 49539350) and the pilot's clean C0, C2 and C2f captions, with 3 swapped versions of each negative set (the same swaps as `swap_test.py`). Evaluated with `scripts/eval_judge.py` (tables in `results/49541664/*.md`). On the pilot, the question is chosen on the 80 calibration pairs only: P1 is best for every captioner (calibration AUROC 0.641 / 0.628 / 0.768 for C0 / C2 / C2f). AUROC (0.5 = chance):

| Captions | Test | SGS cosine | FlanT5 judge, P1 |
|---|---|---|---|
| C0, full sets | DGM4plus vs pristine (4632 + 4632) | 0.563 [0.551, 0.575] | 0.584 [0.573, 0.596] |
| C0, full sets | swap test (3 shuffles) | 0.630–0.636 | 0.653–0.657 |
| C0, pilot | DGM4plus vs pristine, 320 evaluation pairs | 0.537 [0.473, 0.600] | 0.541 [0.479, 0.601] |
| C0, pilot | swap test | 0.622 (20 shuffles) | 0.617–0.636 |
| C2, pilot | DGM4plus vs pristine, evaluation pairs | 0.547 [0.483, 0.611] | 0.678 [0.621, 0.735] |
| C2, pilot | swap test | 0.546 | 0.587–0.600 |
| C2f, pilot | DGM4plus vs pristine, evaluation pairs | 0.586 [0.524, 0.649] | 0.655 [0.594, 0.713] |
| C2f, pilot | swap test | 0.610 | 0.644–0.677 |

- The judge beats the cosine, mainly with the instruction captions (C2, C2f: +0.05 to +0.13 AUROC on both tests). With plain BLIP-base captions (C0) the gain is small (0.00–0.02): those captions don't carry what a plausibility judgement needs. So the combination that helps is instructed captions + a language judge.
- It is still far from a good detector (best ≈ 0.68).
- The wording matters: P0 is at or below chance on DGM4plus vs pristine (full C0: 0.488), P2 in between (all numbers in the tables).
- Next: a cross-encoder trained on real vs swapped caption pairs (PLAN.md, "Step 2").

### Step 2: a cross-encoder trained on real vs swapped captions (2026-12-01)

`scripts/train_cross_encoder.py` (PLAN.md, "Step 2"): all-MiniLM-L6-v2 with a 1-output head reads "person: {fg} [SEP] place: {bg}" and is trained with BCE on real pairs vs swapped pairs (new random swaps each epoch, 1:1) of the DGM4 pristine pool. The test negatives (4632) and YOLO fallback images (1321) are excluded, leaving 49,480 training and 5,498 validation images. All captions are C2f.
- Pool captions: job 49564166 (`sgs.sh` `SPLIT=dgm4_pool STAGE=all CROPS_SAVE=0`, 45 min, 60,931 OK; crops only in `$TMPDIR`).
- DGM4plus C2f captions on the full set: job 49566407 (`STAGE=semantic SPLIT=all`, 4 min).
- Training, scoring and evaluation: job 49566484 (`slurm_scripts/mn5/train.sh`, 2 min 36 s, run from a scratch copy, so commit `unknown`). Validation AUROC 0.507 before training, then 0.817 / 0.833 / 0.837 after epochs 0–2; epoch 2 is kept. Tables in `results/49566484/eval_{full,pilot}.md`; there the cross-encoder row is still labelled "FlanT5 p_yes / P0" (the `--name` option was added afterwards).

AUROC (0.5 = chance), C2f captions:

| Test | SGS cosine | FlanT5 judge, P1 (zero-shot) | Cross-encoder |
|---|---|---|---|
| Swap test, 4632 held-out pristine test images (3 shuffles) | – | – | 0.834–0.835 |
| DGM4plus vs pristine, full sets (4632 + 4632) | 0.582 [0.570, 0.592] | – | 0.604 [0.592, 0.615] |
| Swap test, pilot (3 shuffles) | 0.610 | 0.644–0.677 | 0.767–0.797 |
| DGM4plus vs pristine, pilot's 320 evaluation pairs | 0.586 [0.524, 0.649] | 0.655 [0.594, 0.713] | 0.611 [0.548, 0.671] |

- **On real photos the trained judge works.** It tells a photo's own FG/BG captions from swapped ones at 0.83, against 0.61–0.63 for the cosine (C0 full: 0.63, `swap_test.py`). Whether a person fits a place can be learned from captions.
- **On DGM4plus it barely helps** (0.604 vs 0.582). Mean p on the full sets: DGM4plus 0.61, pristine real 0.69, pristine swapped 0.32, so DGM4plus pairs look almost as "fitting" as real ones. On the pilot it is below the zero-shot judge.
- **Why:** the DGM4plus pairs scored as most plausible (p ≈ 0.98) have BG captions that describe the blacked-out person.
  - 100580 (`train/images/0bc82c6d39.jpg`): FG "a chef in a white chef hat", BG "a restaurant with a chef in a hat". The image shows a chef **outdoors** by a fence and a garden, so the intended inconsistency is lost in the BG caption.
  - 1001042 (`train/images/84196b0f08.jpg`): "two men in firefighter hats" / "a city street with two firefighters in silhouette". The image looks plausible even by eye.
  - The BG captioner sees the person's silhouette and invents a place that fits it, so the caption pair is consistent even when the image is not. Some DGM4plus inconsistencies are also subtle at the level captions can express.
- Next: a BG instruction that excludes people (PLAN.md, item 17).

### BG captions that leave the person out (2026-12-01)

The BG crop shows the blacked-out person's silhouette, and the BG caption often describes it. We counted how often C2f BG captions mention a person (a word list: man, woman, person, people, figure, silhouette, crowd, chef, firefighter, he, she, they, …; computed locally, not yet a script):

| C2f BG captions | mention a person |
|---|---|
| DGM4plus pilot (200) | 68.5% |
| DGM4 pristine pilot (200) | 73.5% |
| DGM4plus full set (4632) | 72.7% |
| DGM4 pool (60,931) | 76.7% |

So the leak is just as common in real photos as in DGM4plus. Two BG instructions were tested on the pilot's clean crops (`degrade.sh` presets, `DEGS=none IDS_TAG=pilot`, run from a scratch copy, so commit `unknown`). Both keep C2f's FG prompt and `--min_new_tokens 8`:
- C2fp (job 49568887): C2f's BG prompt + "Do not mention any people, figures or silhouettes."
- C2fs (job 49568994): "What kind of place is this, judging only from the surroundings? Answer in one full sentence."

Person mentions in BG captions (DGM4plus / pristine pilot): C2f 69% / 74%, C2fp 46% / 54%, C2fs 42% / 42%. C2fp still often keeps the person ("a volcano with a person in front of it"). C2fs repeats itself under the 8-token minimum ("a forest, a forest, a forest").

Zero-shot FlanT5 judge on all three (job 49569087, `judge.sh`), evaluated with `eval_judge.py --calib` (tables in `results/49569087/eval_C2f*.md`); AUROC on the 320 evaluation pairs:

| BG captions | SGS cosine | FlanT5 P0 | FlanT5 P1 | FlanT5 P2 | swap test, P1 |
|---|---|---|---|---|---|
| C2f | 0.586 [0.524, 0.649] | 0.565 | 0.655 [0.594, 0.713] | 0.579 | 0.644–0.677 |
| C2fp | 0.559 [0.493, 0.622] | 0.626 | 0.682 [0.623, 0.741] | 0.653 | 0.649–0.658 |
| C2fs | 0.538 [0.475, 0.603] | 0.630 | 0.661 [0.602, 0.719] | 0.636 | 0.643–0.657 |

- Removing the person helps the judge a little (P1 +0.03; P0 and P2 +0.06–0.07) and hurts the cosine (the captions share fewer words). P1 is still the best question on the calibration pairs for C2f and C2fp.
- The CIs overlap heavily: on 320 pairs this is a hint, not a result. The full sets (C2fp pool captions + retrained cross-encoder) would give about 5× narrower CIs (√(9264/320) ≈ 5.4).
- The swap test doesn't change, so the leak doesn't explain why the judges fail on DGM4plus; subtle inconsistencies that captions can't express remain the likelier cause. (Revised by the ablation below: removing the people at full scale does help on DGM4plus.)


## Ablation of the trained judge (2026-12-20)

`scripts/ablate_judges.py`, run on a laptop (RTX 4060, `hammer-sgs.sif`), not on MN5. Input: the C2f captions recorded on MN5 (pool job 49564166, DGM4plus job 49566407). Every version uses the data, swaps, loss, optimizer settings and number of steps (4641) of `train_cross_encoder.py`; only the named part differs. Test sets: 4632 DGM4plus and 4632 DGM4 pristine images; swap test = mean over 3 shuffles. The laptop runs of the unchanged cross-encoder agree with the MN5 model (0.835 / 0.604) to within 0.007.

| Version | Seed | Val AUROC | Swap test | DGM4plus vs pristine |
|---|---|---|---|---|
| SGS cosine (no training) | – | – | 0.627–0.634 | 0.582 |
| Cross-encoder | 0 | 0.837 | 0.836 | 0.610 [0.598, 0.622] |
| | 1 | 0.836 | 0.834 | 0.606 [0.594, 0.617] |
| Bi-encoder: captions embedded separately, trained | 0 | 0.852 | 0.850 | 0.623 [0.611, 0.634] |
| | 1 | 0.850 | 0.850 | 0.611 [0.599, 0.622] |
| Cross-encoder without pre-training | 0 | 0.514 | 0.515 | 0.428 [0.416, 0.440] |
| Cross-encoder, 1000 training photos | 0 | 0.766 | 0.765 | 0.598 [0.586, 0.609] |
| Cross-encoder, 5000 training photos | 0 | 0.814 | 0.808 | 0.609 [0.597, 0.620] |
| Cross-encoder, people removed from BG captions | 0 | 0.766 | 0.759 | 0.647 [0.636, 0.659] |
| | 1 | 0.769 | 0.758 | 0.649 [0.637, 0.660] |

Difference from the cross-encoder of the same seed (paired bootstrap over images, 300 resamples):

| Version | Seed | Swap test | DGM4plus vs pristine |
|---|---|---|---|
| Bi-encoder | 0 | +0.014 [+0.011, +0.017] | +0.012 [+0.007, +0.018] |
| | 1 | +0.016 [+0.013, +0.020] | +0.005 [-0.000, +0.011] |
| People removed | 0 | -0.077 [-0.083, -0.070] | +0.037 [+0.028, +0.046] |
| | 1 | -0.075 [-0.081, -0.069] | +0.043 [+0.033, +0.053] |

- **Training matters, joint reading does not.** A trained bi-encoder, SGS's own architecture, is at least as good as the cross-encoder.
- **Pre-training is essential**, and 1000 photos already give most of the gain.
- **The person leak costs accuracy on DGM4plus.** People were removed from BG captions by rule (`strip_people`). The script's word list finds people in 73.4% (DGM4plus) and 80.2% (pristine test) of C2f BG captions, a little more than the list used earlier (72.7% for DGM4plus).
  - AUROC by whether the original BG caption mentioned people (seed 0): mentioned 0.587 → 0.638, not mentioned 0.667 → 0.675.
  - The rule falls back to "a place" for 2.3% (DGM4plus) and 10.2% (pristine) of the captions. Without those images: 0.617 → 0.660, so the fallback doesn't cause the gain.
  - The untrained cosine gets worse without the people: 0.565 [0.553, 0.576], swap test 0.556–0.565.
- **Repeated captions don't inflate the swap test.** 9.3% of the real test pairs have the same two captions as a training pair. Without pairs seen in training, the MN5 cross-encoder still gets 0.833–0.834 (from 0.834–0.835); DGM4plus vs pristine goes from 0.604 to 0.593.
- Not finished: a second seed without pre-training, and second seeds for 1000 and 5000 photos (stopped for time).

### Demo (2026-12-20)

`scripts/demo.py`, tested on the command line and as a web page in Docker. On 100580 (the chef outdoors) with BLIP2 captions made on the laptop: cosine 0.615, cross-encoder 0.982, FlanT5 P1 0.524, all "fits". The report's pipeline figure uses the crops and captions recorded on MN5 instead: cosine 0.799, cross-encoder 0.983, and FlanT5 P1 0.789, scored on the laptop with `llm_judge.py`. Laptop crops differ slightly from MN5's, hence the different captions.

### Zero-shot FlanT5 on the full C2f sets (2026-12-20)

`scripts/llm_judge.py` with question P1 only, on the laptop (bfloat16, batch 32), same captions as the ablation. Swap test: range over 3 shuffles, or one shuffle.

| BG captions | DGM4plus vs pristine | Swap test |
|---|---|---|
| C2f | 0.665 [0.653, 0.676] | 0.700–0.705 |
| C2f, people removed (`strip_people`) | 0.679 [0.668, 0.689] | 0.636 (1 shuffle) |

- On DGM4plus the zero-shot judge beats the trained cross-encoder (MN5 model, 0.604) by 0.061 [0.050, 0.073]; on the swap test the order is reversed (0.70 vs 0.835).
- Removing the people adds 0.014 [0.006, 0.022] on DGM4plus: the best result so far.
- By whether the BG caption mentions people: mentioned 0.641, not mentioned 0.733.
