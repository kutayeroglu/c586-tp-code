# BLIP2 prompt tests

Local tests on 2026-11-30, run while choosing the prompts for the BLIP2 captioners. The variant names are the captioner ids from `PLAN.md`; all use BLIP2-FlanT5-XL:
- **C1:** no prompt, the model's native captions (the no-instruction baseline).
- **C2:** different prompts for FG and BG, asking for the person or people (FG) and the place (BG) and saying not to mention image quality. Its answers are short.
- **C2f:** C2's prompts, also asking for a full sentence and forcing a minimum answer length, so the answers are full sentences.
- **C2b:** one neutral prompt for both sides ("describe what is in this image", not mentioning image quality). Comparing it with C2 shows the effect of steering FG to the person and BG to the place.

**Setup**
- Model: `Salesforce/blip2-flan-t5-xl`, CPU, fp32, greedy decoding, `max_new_tokens` 16.
- Data: 3 DGM4plus pairs, using MN5 crops (`crops/all/{fg,bg}/<id>.png`). The crops are clean, with no degradation. FG is the people with everything else blacked out; BG is the whole image with the people blacked out. The images, with paths relative to the DGM4plus dataset folder:

  | id | split | image |
  |---|---|---|
  | 1001095 | train | `train/images/17ccd2d4e2.jpg` |
  | 100111 | val | `val/images/5eee800fd6.jpg` |
  | 1001227 | test | `test/images/2bd3b99d13.jpg` |
- Each cell is FG caption / BG caption, then s in brackets. s is the SGS score (`sts01` in the output CSV): the cosine similarity of the two captions' MiniLM (`all-MiniLM-L6-v2`) sentence embeddings. Upstream maps a negative cosine to (cos + 1)/2, so s stays in [0, 1]. SGS labels a pair Mismatch when s < 0.55.

- Outputs: every CSV (each with a JSON of the exact arguments) and the commands, as one tar on MN5: `results/prompt_tests_2026-11-30/prompt_tests_2026-11-30.tar` (sha256 0aefbb78…0332). It also holds a larger run on 30 DGM4plus pairs that was stopped after 3 of its 20 runs (C1, C2 as plain sentences, C2), not yet summarized here.

`Q` stands for "Do not mention image quality, blur, noise or distortion."

| Variant | FG / BG prompt | 1001095 | 100111 | 1001227 |
|---|---|---|---|---|
| C1 | none | a man in a suit and tie is standing next to a woman / a silhouette of a businessman holding a tablet in front of (0.24) | a man and an older woman talking to each other / two people are talking to a reporter in front of a flooded city (0.44) | a man is standing next to a woman / a silhouette of a person standing in front of a lightning storm (0.27) |
| C2, plain sentences | "Describe the person or people. Q" / "Describe the place. Q" | Describe the person or people in the image / Describe the scene. (0.42) | *(prompt echoed)* | *(prompt echoed)* |
| **C2** | "Question: Describe the person or people in this image. Q Answer:" / "… the place in this image. Q Answer:" | a man in a suit and tie / office (0.07) | two older people / a city (0.09) | a man and a woman / hospital (0.03) |
| C2 + "in one full sentence" | same, with "in one full sentence" after "this image" | … is standing next to a woman / office (0.05) | a man and an older woman / a city (0.08) | a man and a woman / hospital (0.03) |
| "Write a detailed description of…" | "Question: Write a detailed description of the person or people / the place in this image. Q Answer:" | … standing next to a woman / a business office (0.07) | a man and an older woman / a city (0.08) | a man in a black jacket / a hospital (0.03) |
| "Describe it in a sentence" | "Question: What are the person or people / What is the place in this image like? Describe them / it in a sentence. Q Answer:" | a man in a suit and tie / a business office (0.05) | old people / flooded (0.19) | a man and a woman / a hospital (0.10) |
| Answer prefix | C2 prompts followed by "A photo of" | a man in a suit and tie / a business office (0.05) | two people talking to each other / a city (0.11) | a man and a woman / a hospital (0.10) |
| **C2f** | C2 + "in one full sentence", with `--min_new_tokens 8` | … is standing next to a woman / office building with people in silhouettes and lightning (0.09) | a man and an older woman talking / a city in the middle of a flooded street (0.49) | a man and a woman standing next to each other / hospital room with lightning in the sky and a person in silhouette (0.19) |
| C2f, minimum 12 | as C2f, with `--min_new_tokens 12` | … with lightning in the background (0.10) | a man and an older woman talking to each other in front of a *(cut off at 16)* (0.03) | same as minimum 8 (0.19) |
| **C2b** | "Question: Describe what is in this image. Q Answer:" for both | a man in a suit and tie standing next to a woman / silhouette of people in front of a lightning (0.11) | a man and woman talking / two people in silhouette (0.41) | a man and a woman / silhouette of a man and woman in front of a lightning storm (0.49) |

**Findings**
- **Prompt format:** BLIP2-FlanT5 needs `Question: … Answer:`. Given plain sentences, it echoed the C2 instructions. C2b worked either way: as a plain sentence its 100111 BG answer was "two people in silhouette standing in a flooded area" (0.30).
- **Answer length:** with a prompt, FlanT5 answers in 1–3 words, especially for BG. Asking for a full sentence or more detail doesn't change this; none of the four wordings did.
- **Forcing length:** `--min_new_tokens 8` gives phrases. The extra content ("lightning", "silhouette") also shows up in C1 and C2b for the same images, so it seems to be in the crops rather than invented. With a minimum of 12, answers run into the 16-token cap and get cut off.
- **Mask words:** BG captions mention the blacked-out person ("silhouette") in C1, C2f and C2b, so the leakage analysis must count these words.
- **Score scale:** C2's short, steered answers push s down to 0.03–0.09. C2f lands at 0.09–0.49 and C2b at 0.11–0.49, so τ\* has to be set per captioner.
- **Decision (2026-11-30):** keep both, C2 (short answers) and C2f (full sentences, `--min_new_tokens 8`).
  - C2 is the instruction as asked, and its short answers are what BLIP2 gives for it.
  - Short answers mix two effects: a change from C1 or C2b could come from the instruction or from caption length, since 1–3 word captions lower s and leave little room for quality words. C2f has the same instruction with full-sentence answers. So C2 vs C2f shows the effect of length alone, and C2f vs C1 or C2b compares captions of similar length.
  - The prompt alone can't make the answers longer (see "Answer length"), so C2f sets a minimum length; 8 tokens, because 12 runs into the 16-token cap.
  - These are 3 pairs only; the pilot checks this at scale.
