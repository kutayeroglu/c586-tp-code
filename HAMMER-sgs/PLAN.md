# Experiment plan: robustness of SGS to image degradations

Status: pilot done, scope changed (see "Scope after the pilot"). Results go to `RESULTS.md` as they come in.

## Research question

How do blur, noise and warp applied to the foreground (FG), the background (BG) or both change SGS decisions, and why?
Does replacing BLIP-base with BLIP2, with or without instructions to describe the person and the place and to omit image quality, reduce these effects?

## Hypotheses

- **H1, one-sided degradation (FG only or BG only):** quality words ("blurry", "grainy", "distorted") appear in only one caption. FG–BG similarity drops, so consistent pairs flip to Mismatch (false alarms).
- **H2, degradation on both:** both captions share quality words, so similarity rises. Inconsistent pairs flip to Match (misses).
- **H3:** the effect grows with severity and is strongest for noise and blur. Warp distorts shapes rather than adding texture, so it leaks fewer quality words.
- **H4:** BLIP2 without a prompt leaks less than BLIP-base. An instruction to omit image quality reduces leakage further. Steering FG and BG with different prompts ("person" vs "place") changes the score scale on its own, independent of degradation.

## Why negatives are needed

All of DGM4plus is inconsistent, so on DGM4plus alone Acc is just the share labelled Mismatch, and F1 = 2·Acc/(1+Acc). Any degradation that lowers similarity then looks like an improvement (H1), and false alarms can't be seen at all.

So each condition is evaluated on a **pooled set**:
- positives: DGM4plus (label 1);
- negatives: DGM4 pristine samples (label 0);
- both degraded in the same way.

| Set | Clean | Degraded |
|---|---|---|
| DGM4plus (positives) | done for BLIP-base (job 49469599) | planned |
| DGM4 pristine (negatives) | planned | planned |

The paper's one-class Table 1 numbers on DGM4plus alone are still reported, for comparability (`scripts/score_sgs.py`).

## Data

### Positives: DGM4plus
`SPLIT=all`, 4632 pairs (the crops from the replication setup; see `RESULTS.md`).

### Negatives: DGM4 pristine subset
- **Size:** 4632 samples, so the classes are balanced. Sampled with a fixed seed.
- **Source:** DGM4 on Hugging Face (`rshaojimmy/DGM4`, revision `9efd3f1`). Only `origin/*.zip` and `metadata/*.json` were downloaded. The raw pristine data is on MN5 as `datasets/dgm4_origin.tar` (see CLAUDE.md).
- **What the metadata shows:**
  - Pristine samples have `fake_cls == "orig"`. There are 77,426 distinct pristine images, matching the DGM4 paper.
  - The train metadata lists 38,765 of them twice, with identical text, so deduplicate by image.
  - `mtcnn_boxes` exists. Every pristine image has 2–5 faces, never 0 or 1, so DGM4plus's 1–3 face rule becomes 2–3 faces here (62,445 images).
  - The 1–3 face rule is DGM4plus's own (its generator: `MIN_FACES, MAX_FACES = 1, 3`). The DGM4 paper (arXiv 2304.02556, including its supplementary material) states no face-count rule: it only mentions unspecified "data filtering on both image and text modality" for human-centric news. Its README says `mtcnn_boxes` are MTCNN detections kept "for possible future usage" and not used in training or inference.
  - Sizes vary: most are 426×256, others 384×256 or larger (e.g. 976×549). DGM4plus is 400×256.
- **Matching DGM4plus (decided):**
  1. **Candidate pool** (`scripts/build_dgm4_pristine.py`, run locally): keep images with 2–3 faces, and face-aware crop them to 400×256 like DGM4plus's generator (scale to cover 400×256, cut a window centered on the faces, drop images where a face would fall outside it). Result: 60,931 images, on MN5 as `datasets/dgm4_pool.tar`.
  2. **YOLO person counts:** crops and masks on the pool on MN5 (`SPLIT=dgm4_pool STAGE=crops CROPS_ARGS="--save_masks"`, job 49496019). Only its `meta.csv` was needed; it's kept in `results/49496019/meta.csv`, and the pool crops (~244k files) were deleted.
  3. **Sample 4632** (`scripts/sample_dgm4_pristine.py`, fixed seed) so the YOLO person counts match DGM4plus's exactly (1 / 2 / 3 persons: 1033 / 1588 / 2011). More people means a larger FG crop, which could shift scores by itself. Within each count, images are spread over the four news sources in proportion to the pool. Images where YOLO found no person are never picked. If a count has too few images, all are taken and the shortfall is reported, not filled in from other counts.
  - MTCNN's face counts are noisy (some boxes are false detections or tiny background faces), which is another reason to match on YOLO's counts.
- **Storage:** one tar at `/gpfs/projects/etur166/boga222803/datasets/dgm4_pristine.tar`, with the same layout as `dgm4plus.tar`.
- **Known confound:** DGM4plus images are synthetic (gpt-image-1) and DGM4 images are real news photos. Part of any score difference can come from synthetic vs real rather than from consistency. Report this as a limitation, and compare score distributions on clean data first.

## Degradations

The main setting applies them to the **crops, after segmentation**. This isolates the captioner (the "why"), and YOLO isn't affected.

- **Only inside the mask.** Pixels outside the mask stay black, so neither noise nor blur creates new content in the black area.
- **Needs saved masks** (see "Masks" below). The crops script doesn't save them today.

### Masks

- **Why save them:** mainly correctness. Treating black crop pixels as "outside the mask" doesn't work, because 67% of DGM4plus originals (3343 of 5000) contain genuinely black pixels (0.11% of all pixels, e.g. dark clothes, shadows). Noise would skip those pixels and blur would treat them as boundary. Speed matters less: YOLO takes ~2 minutes for all 5000 images.
- **When:** YOLO runs once more, with `--save_masks`, writing new crops and masks together, so each mask matches its crop exactly. All degradation conditions then read these fixed crops and masks, and nothing is segmented again.
- **What is saved:** the mask actually used for each image, including the center-square fallback when no person is found. One mask per crop, aligned with it:
  - `masks/fg/<id>.png`: FG crop size;
  - `masks/bg/<id>.png`: full image size.
  Masks are named by id like the crops, so the same rule applies to shared ids (the first image in the JSON is kept). Binary PNGs, tens of MB in total.
- **Per-image metadata,** written alongside, for the analysis: mask area fraction, number of people merged, and whether the fallback was used. This lets us check whether degradation effects depend on foreground size.
- **The flag only adds output:** the crops must be the same with or without `--save_masks`.
- **Check against the replication:** compare the new `crops/all` with the replication's crops byte for byte.
  - First record checksums of the current `crops/all` (one sha256 per file, saved to `results/49469599/crops_sha256.txt`). The crops stage of `sgs.sh` deletes `crops/all` before writing, so the replication crops are gone once it runs.
  - If identical, job 49469599 still holds as the clean BLIP-base baseline.
  - If they differ (YOLO on GPU may not be bit-for-bit deterministic), rerun the clean baseline once on the new crops, so every condition starts from the same crops.
- **Targets:** FG, BG, or both.
- **Severities:** 3 levels each, plus clean. The values below are starting points, to be tuned in the pilot.

| Degradation | Implementation | Severities (starting point) |
|---|---|---|
| Blur | Gaussian, masked normalized convolution: `blur(img·m) / blur(m)` | σ = 1, 2, 4 px |
| Noise | additive Gaussian on 0–255, inside the mask, clipped | std = 10, 25, 50 |
| Warp | smooth random displacement field (Gaussian-filtered noise), applied to the crop and its mask together, reflecting at the frame edges | max displacement per axis = 2%, 5%, 10% of the crop's shorter side |

- **Seeds:** each image's seed comes from `(id, side, degradation, level)`, so every run gives the same degraded crops. The seed doesn't depend on which sides a condition degrades, so a degraded FG crop is identical in "FG only" and "both" (and likewise for BG). Each degradation × level therefore needs one degraded FG set and one degraded BG set; the three conditions are pairings of these with the clean crops at scoring time.
- **Warp at the frame edges:** content is reflected there. A constant (black) border pulled black strips into the crop along its edges, a side effect a captioner could describe. In return, strong warps can show a little mirrored content at an edge.
- **Pilot and test subsets:** pass the ids explicitly (`--ids_file`), so every condition and dataset uses the same samples. Never take the first N sorted ids: they group by class (all DGM4plus origin ids start with 100).
- **Clean crops and masks are one tar per set (decided 2026-11-30):** `crops/all.tar` and `crops/dgm4_pristine.tar` (18,529 files each: fg, bg, masks with `meta.csv`), checked file by file against the folders and, for `all`, against the recorded checksums. Jobs unpack them into `$TMPDIR`, as with the datasets.
- **Degraded crops live only in `$TMPDIR` (decided):** each captioning job makes the degraded crops it needs in `$TMPDIR` with `degrade_crops.py`, captions them, and keeps only the caption CSVs. Storing them would put ~170k small files on GPFS (9 degradation × level combinations × FG and BG × 2 datasets), which slows it down badly.
  - Costs: to look at a degraded crop later, regenerate it. The seeds make this exact, and it takes seconds for a few ids or ~2.5 min for a full set on CPU. Each captioner job degrades again, which is minutes next to hours of captioning.
  - A regenerated crop matches only if `degrade_crops.py` is unchanged, so every caption CSV records the git commit it was made with (and `condition.json`'s settings).
- **Conditions:** 1 clean + 3 degradations × 3 severities × 3 targets = **28 per dataset**.
- **Secondary setting (realistic):** degrade the **full image before YOLO**, for "both" only, at the middle severity. Report how often YOLO falls back to the center square, since that mixes segmentation failures with captioning effects.

## Captioners

| Id | Model | Prompt (FG / BG) | Purpose |
|---|---|---|---|
| C0 | BLIP-base (`Salesforce/blip-image-captioning-base`) | none | paper baseline |
| C1 | BLIP2-FlanT5-XL (`Salesforce/blip2-flan-t5-xl`) | none | effect of the stronger captioner |
| C2 | BLIP2-FlanT5-XL | "Question: Describe the person or people in this image. Do not mention image quality, blur, noise or distortion. Answer:" / "Question: Describe the place in this image. Do not mention image quality, blur, noise or distortion. Answer:" | the instruction, as asked; short answers |
| C2f | BLIP2-FlanT5-XL | as C2 with "in one full sentence" after "this image", and `--min_new_tokens 8` | the same instruction with full-sentence answers, so C2 vs C2f shows how much answer length alone moves the scores |
| C2b | BLIP2-FlanT5-XL | the same neutral prompt for FG and BG: "Question: Describe what is in this image. Do not mention image quality, blur, noise or distortion. Answer:" | separates the "omit quality" effect from the "person vs place" steering effect |

- **Prompt format (found in local tests, 2026-11-30):** BLIP2-FlanT5 was trained on `Question: … Answer:` prompts. Given the C2 instructions as plain sentences, it repeated them instead of answering (FG: "Describe the person or people in the image", BG: "Describe the scene."). In the `Question: … Answer:` format it answers. C2b worked either way.
- **C2 answers are very short** on 3 test pairs (BG: "office", "a city", "hospital"), and s fell to 0.03–0.09, against 0.11–0.49 for C2b. This is the score-scale shift H4 expects from steering FG and BG toward different content, and short answers add to it. Per-captioner τ\* and AUROC (see "Metrics") are there because of this.
- **Why C2f needs `--min_new_tokens` (decided 2026-11-30):** both versions are kept, C2 (short) and C2f (full sentence). Asking for a full sentence in the prompt doesn't work on its own. On the same 3 pairs, four wordings ("in one full sentence", "Write a detailed description of…", "Describe it in a sentence", an "A photo of" answer prefix) still gave 1–3 word BG answers ("a business office", "flooded"). FlanT5 answers questions briefly. A minimum of 8 new tokens gives phrases ("a city in the middle of a flooded street", "a man and an older woman talking"). The extra detail ("lightning", "silhouette") also appears in C1 and C2b captions of the same crops, so it looks real rather than invented. A minimum of 12 hit the 16-token cap and cut FG answers off ("… in front of a"). The leakage and noun analysis should check whether the forced length adds mask or quality words. All outputs are in `PROMPT_TESTS.md`.
- **Mask words already appear:** BLIP2's BG captions often mention a "silhouette" (the blacked-out person); BLIP-base sometimes describes a person that was blacked out ("a man in a suit and tie holding a tablet" for a BG crop). Both count as mask words in the leakage analysis.

- **One BLIP2 model for C1, C2, C2f and C2b,** so the instruction effect isn't mixed with a model change.
- **Why BLIP2-FlanT5-XL (decided):**
  - It answers the research question as written, which names BLIP2.
  - It captions natively without a prompt, so C1 is a true no-instruction baseline.
  - Its language model (FlanT5) is instruction-tuned, so C2 and C2b can be tested. BLIP2-OPT isn't, and follows prompts poorly.
- **Not used: InstructBLIP.** It always expects a prompt, so it has no real no-instruction mode, and it would change the question to "does an instruction-tuned captioner help?". If FlanT5-XL ignores the "omit quality" instruction, report that as a finding rather than switching models for C2, which would mix the instruction effect with a model change.
- **Caption length:** the same `max_new_tokens` for every captioner, since length affects MiniLM similarity. The paper uses 16. Whether 16 cuts off BLIP2's answers is a pilot check.
- **Similarity:** MiniLM (`all-MiniLM-L6-v2`) stays the same everywhere.
- **Hardware:** BLIP2 runs on GPU in fp16. C0 also moves to GPU for speed (see "Checks").
- **Weights:** BLIP2-FlanT5-XL (revision `0eb0d3b`, safetensors only, 15 GB) is in `hf_cache` on MN5.

## Metrics

### Detection, per condition, on the pooled set
- **AUROC:** threshold-free, so it isn't affected by score-scale shifts between captioners.
- **Acc / F1 at τ = 0.55:** the paper's threshold.
- **Acc / F1 at τ\* per captioner:**
  - Split positives and negatives 20% / 80% (calibration / evaluation) with a fixed seed.
  - On clean calibration data, choose τ\* to maximise F1.
  - Freeze τ\* and report on the evaluation part for every condition.
- **One-class Table 1 numbers** on DGM4plus alone, for comparison with the paper.
- **95% CIs:** paired bootstrap, 1000 resamples, using the same resampled ids for both conditions being compared.

### Explanatory analysis
- **Decision flip rate** against the same captioner on clean data, which answers "change SGS decisions" most directly:
  - overall, per class, and per direction (Match→Mismatch, Mismatch→Match);
  - McNemar test against clean.
- **Score shift:** per-pair Δs = s(degraded) − s(clean), with mean and CI, plus distribution plots per condition.
- **Quality-term leakage:** share of captions containing any word from a fixed list.
  - Quality words: blurry, blur, blurred, out of focus, fuzzy, noisy, noise, grainy, grain, static, pixelated, distorted, warped, wavy, low quality, low resolution, poor quality, artifact.
  - Mask words, counted separately: black background, dark background, silhouette, silhouetted, shadow. Clean crops already produce these; one clean DGM4plus caption reads "a couple is silhouetted against a train window".
  - Link to decisions: compare flip rates when leakage is in neither caption, in one, or in both. This tests H1 and H2 directly.
- **Noun overlap:** Jaccard similarity of the lemmatized noun sets (spaCy `NOUN`/`PROPN`) of the FG and BG captions. Report its change from clean and its correlation with s.
  - **Exclude framing nouns** such as photo, image, picture, shot, view, scene. spaCy tags them as nouns ("a blurry photo of a man in a red hoodie" gives photo, man, hoodie), but they describe the picture rather than its content. They appear in many captions regardless of content, and quality phrases like "a blurry photo of" add them. Counting them would inflate FG–BG overlap and mix quality leakage into what should measure shared content. The exact list is fixed in the analysis code and reported with the results.

## Code changes

The upstream scripts are extended with opt-in options only: with default options they behave exactly as upstream, so the replication (job 49469599) can always be rerun. The pieces:

1. **`make_fg_bg_crops_yolo.py`:** an opt-in `--save_masks` flag that writes the FG and BG masks and the per-image metadata (see "Masks"). The crops themselves don't change.
2. **`scripts/degrade_crops.py`:** crops + masks + degradation + level → degraded FG and/or BG crops, with the deterministic seeds above.
3. **`scripts/semantic_fg_bg_blip.py`, extended (captioning and scoring; this replaced the planned `caption_crops.py` and `score_pairs.py`):** the upstream script already captions FG and BG crops and scores them with MiniLM, so it was extended instead of rewritten. New options:
   - `--caption_model` also takes BLIP-2 (detected from the model config); `--caption_device cuda`; `--batch_size`; `--fg_prompt` / `--bg_prompt`; `--min_new_tokens` (for C2f); `--ids_file`.
   - `--fg_cache` / `--bg_cache`: caption cache per crop set (CSV `id,caption` + a JSON of the settings that made it: model, dtype, device, batch size, `max_new_tokens`, `min_new_tokens`, prompt, resize, and the crop set's `condition.json` or "clean"). Cached captions are reused and new ones added; if the settings differ, the script stops. Each crop set (clean, or one degradation × level × side) is captioned once, and FG-only, BG-only and both reuse those captions as different FG/BG pairings.
   - `--git_commit`, written to `<out_csv>.json` with every option and both crop sets' conditions.
   - The output CSV keeps upstream's columns, so `score_sgs.py` and the evaluation read it as is. Similarity always runs on CPU, as upstream.
   - Unreadable images still become ERROR rows (as upstream), but a failure of the captioner itself now stops the script: upstream turned it into ERROR rows, which hid a broken GPU setup (see below).
   - Degraded crop sets are made in `$TMPDIR` within the same job (see "Degradations") and never stored; only the CSVs go to `results/`.
   - **Tested locally (2026-11-30):** on 30 random DGM4plus pairs (MN5 crops), the default options give rows identical to the upstream script and to job 49469599's CSV. CPU batch 8 and GPU batch 1 and 16 give identical captions to the default. The cache reuses captions exactly and stops on changed settings. BLIP2-FlanT5-XL runs (CPU, fp32).
   - **GPU fix:** torch 2.14 routes some GPU ops to Triton kernels even in eager mode, and Triton needs a C compiler the image doesn't have, so every GPU caption failed. The script sets `TORCH_DISABLE_NATIVE_JIT=1` before importing torch; torch then uses its regular CUDA kernels.
4. *(merged into 3)*
5. **`scripts/eval_degradation.py`:** pooled metrics, τ\* calibration, CIs, flips, leakage and noun overlap, written as tables for `RESULTS.md`. Built in pieces 9a–9g (see "Progress").
6. **`slurm_scripts/mn5/degrade.sh`:** runs the grid as a SLURM job array, following `sgs.sh`'s conventions. Each task copies the clean crops and masks of one dataset into `$TMPDIR`, makes its degraded sets there, captions them with one captioner, and writes the caption CSVs to `results/`.
7. **Container:** `hammer-sgs-nlp.sif` = `hammer-sgs.sif` + spaCy 3.8.18 + `en_core_web_sm` 3.8.0 (noun lemmas), layered (`Bootstrap: localimage`, `containers/hammer-sgs-nlp.def`) so no existing package changes; the build checks this. The replication keeps using `hammer-sgs.sif`. `accelerate` isn't needed: BLIP2 fits on one GPU with a plain `.to("cuda")`.

## Compute estimate (rough, to be measured in the pilot)

Because degraded crops are shared between conditions (see "Seeds"), each degradation × level needs, per dataset, 4632 FG + 4632 BG = 9264 captions, whatever the target. For 9 degradation × level combinations plus clean, that's ≈ 93k captions per dataset, or **≈ 185k per captioner** for both datasets.

- **C0 on CPU:** ~4 captions/s from the replication run, so about 13 h. On GPU with batch 32: ~60 captions/s, identical captions (job 49533888), so about 50 min.
- **BLIP2-FlanT5-XL, fp16, batch 32 on an H100:** ~65 captions/s measured without a prompt (job 49533964), so about 50 min per variant and 3–4 h for C1, C2, C2f and C2b together. Prompts and `--min_new_tokens` may slow it a little.
- **SLURM:** split the work into array tasks to stay within `acc_ehpc` time limits.

## Checks before the full grid

- **Crops made with `--save_masks` match the replication's crops** byte for byte; otherwise rerun the clean baseline on them (see "Masks").
- **C0 on GPU must reproduce the replication:** done. Batch 1 and batch 32 on GPU give captions and scores identical to job 49469599 (jobs 49533513, 49533888).
- **Masked degradation stays inside the mask:** check the pixels outside the mask are still 0.
- **Captions are sensible at the strongest severity:** look at 20 samples per condition.
- **The prompt isn't echoed:** C2, C2f and C2b answers don't repeat the prompt text (they did in plain-sentence form; use `Question: … Answer:`), and 16 tokens doesn't cut them off.

## Phases

1. **Prerequisites:** the DGM4 pristine subset (download, filter, tar, upload), BLIP2-FlanT5-XL weights, and the spaCy layer on the image.
2. **Code:** the code changes above.
3. **Pilot:** 200 positives + 200 negatives, all 28 conditions, C0, C2 and C2f. Tune the severities, measure throughput, and run the checks above.
4. **Full grid with C0,** then full grids with C1, C2, C2f and C2b.
5. **Secondary setting:** full-image degradation before YOLO ("both", middle severity), with the fallback rate.
6. **Analysis and write-up** in `RESULTS.md`.

### Course reports (decided 2026-11-30)
The project is reported twice for the course:
- **Progress report:** what happens, plus a first "why". Detection metrics, flips and score shifts (9a–9d, 9g) answer "how do the degradations change SGS decisions", and the captioner comparison answers whether BLIP2 reduces the effects. Quality-word leakage (9e) is included too: it's a word search over captions already made, and the most direct evidence for H1 and H2.
- **Final report:** adds noun overlap (9f, needs spaCy and the framing-noun list) for the rest of the "why".

## Open decisions

- **`max_new_tokens`:** 16 for all (paper-faithful), or a larger shared value if 16 cuts off BLIP2.
- **Final severities:** after the pilot.
- **Image-level setting:** whether to include it, and at which severities.
- **Negative-set construction:** see the proposal under "Negatives: DGM4 pristine subset".

## Scope after the pilot (decided 2026-11-30)

The pilot and the follow-up checks (`RESULTS.md`: pilot, full-scale clean C0, swap test, BLIP2 question) changed the picture:
- SGS separates consistent from inconsistent images only slightly better than chance (clean AUROC 0.563 on the full sets; about 0.6 even for randomly swapped pairs from the same domain). Its one-class evaluation hides this.
- Asking BLIP2 directly about the full image doesn't help and mostly reflects synthetic vs real.
- Degradations make SGS's decisions unstable (14–24% flips for C0) without changing its accuracy, and no captioner leaks quality words.

**Progress report:** write up what we have, in this order:
1. The evaluation finding: balanced data, the swap test, and the trivial always-Mismatch baseline (Acc 1.0 / F1 1.0 on the paper's one-class set).
2. The degradation pilot, read as decision stability: flips by degradation, severity and target; C0 vs C2 vs C2f (C2's stability comes from short answers); leakage (none) and mask words.
3. The BLIP2 question as a negative result, with the domain confound.

**Final report (to decide later):** a same-domain inconsistent test set (a person from one photo on another photo's background, with the original people removed), and/or a stronger vision-language model. Whether the full degradation grids are still run, and for which captioners (C0, C2, C2f proposed; C1 and C2b add less now), is decided with that.

## Language improvement: judging the captions instead of comparing them (decided 2026-11-30)

The course asks for an improvement related to language, so the captions and instructions stay, and the step that fails is replaced: SGS's cosine similarity between the FG and BG captions measures shared topic, not whether the person fits the place.

**Step 1, zero-shot judge (done):** FlanT5-XL reads both captions in one yes/no question; score p_yes (`scripts/llm_judge.py`, `scripts/eval_judge.py`, `slurm_scripts/mn5/judge.sh`). It beats the cosine mainly with instruction captions (C2, C2f: up to 0.678 vs 0.547 AUROC), but stays far from a good detector (`RESULTS.md`, "A language judge instead of the cosine").

**Step 2, a trained cross-encoder (done, see `RESULTS.md`):** a small language model reads "person: {fg} [SEP] place: {bg}" and outputs how likely the two belong together, trained for exactly this on real photos.
- **Training data:** the DGM4 pristine candidate pool (60,931 real news photos), minus the 4632 test negatives (by id, so no test image is trained on) and minus the 1321 images where YOLO found no person: about 55k images.
  - "Fits" examples: each photo's own FG and BG captions.
  - "Doesn't fit" examples: swapped pairs, the FG caption of one photo with the BG caption of another (fresh random swaps each epoch, 1:1). Swaps keep the caption distributions identical between the two classes, so caption length or style can't be a shortcut.
  - Split by image: 90% train, 10% validation (for choosing the checkpoint); swaps only within a split.
- **Captions for the pool:** the pool crops were deleted (only their `meta.csv` was kept), so one job remakes them in `$TMPDIR` and captions them; only the caption CSV is stored (no crop tar for the pool, so no new GPFS files). C2f first (the best captions for the zero-shot judge), then C2 and C0 for comparison. From measured speeds: YOLO ~17 min for the pool, captions ~30 min per captioner (55k × 2 at ~65/s).
- **Model:** a cross-encoder started from `all-MiniLM-L6-v2` (already in the HF cache: SGS's own similarity model, so the comparison isolates "trained to judge fit" vs "cosine of separate embeddings") with a 1-output classification head; BCE loss, AdamW, lr 2e-5, a few epochs, batch 64, fixed seeds. Minutes on one GPU. Fine-tuning FlanT5 is a possible later variant, not the first step.
- **Evaluation (no tuning on test data), on held-out data only:**
  - DGM4plus vs the DGM4 pristine test negatives (full sets, and the pilot's 320 evaluation pairs for comparison with the zero-shot judge);
  - the swap test on the 4632 test negatives (seeds 0–2, as `swap_test.py`);
  - side by side with the cosine and the zero-shot judge, per captioner.
- **Then the degradation question again:** the pilot already has captions for all 28 conditions (C0, C2, C2f), so the trained judge can score them without new captioning; compare its decision stability (flips, ΔAUROC) with the cosine's.
- **Risks to check:**
  - Domain: trained only on real photos; DGM4plus is synthetic, so its captions may differ in style. The swap test on held-out real photos is unaffected.
  - Random swaps may be too easy (unrelated scenes), so the model may learn only coarse topic mismatch. If so, add harder swaps (e.g. the BG from a photo of the same news source, or with a similar caption).
  - Near-duplicates: DGM4 may contain near-identical photos under different paths; dedup was by image path only.

Code for step 2:
- `slurm_scripts/mn5/sgs.sh`: an option to skip saving the crops tar (`CROPS_SAVE=0`), so `SPLIT=dgm4_pool STAGE=all` with C2f's prompts writes only the caption CSV.
- `scripts/train_cross_encoder.py`: pool captions → split, swaps, training, checkpoint (one folder in `results/<jobid>/`), training log; and a scoring mode that writes the same CSV format as `llm_judge.py` (real and swapped pairs), so `eval_judge.py` evaluates it unchanged.
- `slurm_scripts/mn5/train.sh`: training and scoring of the test sets in one job.

## Progress

| # | Item | Status |
|---|---|---|
| 1 | Checksums of the replication crops | done (`results/49469599/crops_sha256.txt`) |
| 2 | `--save_masks`, crops rerun on DGM4plus | done (job 49494928): crops byte-identical to the replication, so job 49469599 stays the clean baseline; masks in `crops/all/masks/` |
| 3 | BLIP2-FlanT5-XL on MN5 | done |
| 4 | DGM4 pristine subset | done: 4632 negatives matching DGM4plus's person mix exactly (`datasets/dgm4_pristine.tar`), crops and masks in `crops/dgm4_pristine/` (job 49530073); see `RESULTS.md` |
| 5 | Container layer (spaCy, `en_core_web_sm`) | done: `hammer-sgs-nlp.sif` on MN5, tested locally (GPU, noun extraction) |
| 6 | `degrade_crops.py` | done, tested locally on DGM4plus crops (all 9 degradation × level combinations, mask rule, reproducibility, side reuse) |
| 7 + 8 | Captioning and scoring: `semantic_fg_bg_blip.py` extended (BLIP2, GPU, batching, prompts, caching, provenance) | done, tested locally (see "Code changes" 3), including `--min_new_tokens` for C2f. Checked on MN5: BLIP-base on GPU (batch 1 and 32) reproduces job 49469599 exactly; BLIP2 fp16 batch 32 runs at ~65 captions/s (see `RESULTS.md`) |
| 9a | `eval_degradation.py`: load and pair results. Read one captioner's CSVs (positives and negatives, clean and the 27 degraded conditions), join by id with clean s, captions and label; drop and count ERROR rows. Fixes the result naming that item 10 writes | done: tested on the `degrade.sh` smoke runs (writes `pairs.csv`, `load_report.txt`) |
| 9b | Detection metrics per condition on the pooled set: AUROC, Acc/F1 at τ = 0.55, τ\* (fixed-seed 20/80 split, max F1 on clean calibration, frozen), one-class Table 1 numbers on DGM4plus | done: in `eval_degradation.py`, checked on the smoke runs against sklearn/scipy and direct counts |
| 9c | Paired bootstrap CIs (1000 resamples, same ids for both conditions) for ΔAUROC, ΔF1 and mean Δs | done: in `eval_degradation.py`, checked on the smoke runs against sklearn/scipy and direct counts |
| 9d | Flip rate vs clean (overall, per class, per direction), McNemar test, score shift Δs (mean, CI, distribution plot) | done: in `eval_degradation.py`, checked on the smoke runs against sklearn/scipy and direct counts |
| 9e | Quality- and mask-word leakage: share of captions per side, flip rate by leakage in neither / one / both captions (tests H1, H2) | done; progress report: in `eval_degradation.py`, checked on the smoke runs against sklearn/scipy and direct counts |
| 9f | Noun overlap: Jaccard of lemmatized FG/BG nouns without framing nouns, change from clean, correlation with s (`hammer-sgs-nlp.sif`) | not started; final version |
| 9g | Output: Markdown tables for `RESULTS.md` and one CSV of all numbers | not started |
| 10 | `slurm_scripts/mn5/degrade.sh` (one captioner, both datasets, all conditions; `DEGS` and `IDS_TAG` select sets and ids) | done: smoke tests on MN5 (jobs 49536170, 49536660, 49536796); degraded crops reproducible across nodes and a laptop, checksums in `<dataset>/degraded_sha256.txt` |
| 11 | Pilot: 200 positives + 200 negatives (`--ids_file`), all conditions, C0, C2 and C2f | done (jobs 49537183, 49537808, 49538280; see `RESULTS.md`, "Pilot"). Captions not echoed, no quality-word leakage, severities give a usable range (keeping them is proposed) |
| 12 | Full grids (C0, C1, C2, C2f, C2b), full-image setting, write-up in `RESULTS.md` | not started |
| 13 | Language judge, step 1: zero-shot FlanT5 judge on the captions (`llm_judge.py`, `eval_judge.py`, `judge.sh`) | done (job 49541664; see `RESULTS.md`) |
| 14 | Step 2: pool captions (`sgs.sh` with `CROPS_SAVE=0`, C2f first) | done for C2f (job 49564166) |
| 15 | Step 2: `train_cross_encoder.py` + `train.sh` (train on real vs swapped pool captions, score the test sets) | done (job 49566484) |
| 16 | Step 2: evaluation vs cosine and zero-shot judge; then decision stability on the pilot's degraded captions | evaluation done (swap 0.835, DGM4plus vs pristine 0.604; see `RESULTS.md`); decision stability not started |
| 17 | BG captions leak the masked person ("a restaurant with a chef in a hat"): measure the leak, test a BG instruction that excludes people on the pilot (zero-shot judge), and if it helps re-caption the pool and retrain | pilot done (jobs 49568887, 49568994, 49569087): leak 69–77%, C2fp halves it and gives the judge +0.03 AUROC (CIs overlap); full-set test not started |
