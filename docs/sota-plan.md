# Qalam → SOTA plan

## Where we are

- **Serving model:** zero-shot `Qwen/Qwen3.5-2B` + RTL projection line segmenter.
- **Measured:** UNB-300 **25.74 CER / 58.40 WER**, Qaari-400 **19.27 CER /
  35.39 WER** (n=100, page-level, newlines counted, 95% CI in
  `benchmarks/phase3-line-pipeline.json`).
- **Reference point:** published TrOCR on UNB reports roughly **15.9 CER /
  42.2 WER**. Verify the official split, normalization and line-vs-page protocol
  before quoting it as the target.
- **SFT is not shipped:** Qwen3.5 training on a T4 is immature; `qaari-train` is
  707×1000 **page scans**, while serving is **line crops**. Training pages and
  serving lines repeats the mismatch that made Qaari-0.1 collapse.

## Measure the three error buckets before training

1. **Segmentation loss** — run the recognizer on hand-boxed ground-truth line
   crops, then on detected crops from the same pages. The CER gap is the
   segmenter's contribution.
2. **Recognition loss** — CER on ground-truth crops is the recognizer's floor.
3. **Scoring loss** — newlines, added diacritics, punctuation spacing and
   normalization can move CER by 1–3 points without any model change.

Do this on 30–50 pages (one GPU eval). Do not start another SFT run until the
oracle gap is known.

## Lever ranking (hypothesis, measure each)

| lever | likely gain | cost | why |
|---|---|---|---|
| Fix page scoring (line breaks, diacritics, punctuation) | 1–3 CER apparent | CPU | Qaari labels have no newlines; prediction joins lines with `\n` |
| Prompt + line-crop settings + decoding constraints | 1–3 CER | 1 GPU eval | line prompt, 64–96 px height, script-only logits, no-repeat n-gram |
| Better line detector / per-line deskew | 2–8 CER if line recall is low | CPU + 50 boxes | one missed line costs 5–10% of the page |
| Mine real line crops from Qaari pages | 5–10 CER | 1–2 days CPU | gives the recognizer in-domain lines |
| SFT a line recognizer | 5–15 CER | 1 T4 session | the actual model improvement |
| Urdu KenLM / lexicon correction | 2–5 CER | CPU | fixes word-level errors without retraining |
| ByT5 / LLM post-correction | 1–4 CER | T4 | only after SFT; can hallucinate |
| GRPO with CER reward | 1–4 CER | T4, risky | only after a strong SFT checkpoint |

## 1. Fix measurement first

- Add a `collapse_lines` normalization mode that turns every line break into a
  space. Report **raw EVAL** and **whitespace-collapsed** scores side by side.
  Qaari references have zero newlines; UNB references have ~10 per page. The
  current page join charges the model for line breaks that are not in the
  reference.
- Report `LENIENT` (diacritics stripped) as an ablation, not as the headline.
- Count diacritics in references vs predictions. If the model adds harakat that
  the reference omits, either prompt "without diacritics" or strip them for the
  fair comparison.
- Check truncation: fraction of line predictions hitting `max_new_tokens=192`.
  If >1%, raise to 256 or split long regions.
- Never claim SOTA with n=20. Use n≥100 plus a blind holdout.

## 2. Oracle segmentation test

- Hand-box 30–50 pages from UNB and Qaari (or use UNB line annotations if the
  official release has them).
- Run `qwen35-2b-lines`'s inner predictor on those crops.
- Compute line recall, merge/split rate, and CER on oracle vs detected crops.
- If oracle CER is ~10% and page CER is ~25%, the detector is the main problem.
  If oracle CER is already ~23%, the recognizer is the main problem.

## 3. Zero-training wins (one GPU session)

- **Line prompt:** use a line-specific instruction without "preserving line
  breaks"; the current prompt was written for pages.
- **Crop settings:** sweep `line_min_height` 40/64/96, vertical pad 0/0.12,
  horizontal pad 6/10, per-line deskew, and light contrast normalization on 50
  pages. The `-fast` profile already uses 64 px and 0.12 pad; its CER was never
  measured.
- **Constrained decoding:** mask logits for tokens containing non-Urdu script
  (Latin, CJK) while allowing Urdu letters, digits, punctuation and whitespace.
  This directly targets the Roman/CJK loops seen on out-of-domain pages.
- **No-repeat n-gram** and `_strip_loop` for lines; measure repetition rate.
- **Beam search** only on a 50-line sample; it costs latency, so prove the CER
  gain before using it on pages.

## 4. Data: the real bottleneck

### Mine line crops from Qaari pages

Qaari page labels are continuous text with no line boundaries. A workable
alignment:

1. Detect lines on the page.
2. OCR each detected line with the current model.
3. Align the concatenated recognized words to the reference words with a
   monotonic word-level edit-distance alignment (`difflib.SequenceMatcher` or
   dynamic programming).
4. Assign each matched reference word to the line whose recognized word matched
   it. Unmatched reference words go to the nearest line by position.
5. Keep a line only when alignment coverage is high and the label length is
   plausible for the crop width; drop the rest.
6. Manually verify 100 random crops and estimate label noise before training.

This yields roughly 10–20 lines per page, i.e. **15–25k real line crops** from
1.4k pages. Even noisy labels are more in-domain than synthetic fonts.

### Synthetic lines

- 8–20 Nastaliq fonts (Jameel Noori, Noto Nastaliq, Alvi, Mehr, Faiz, Gulzar,
  Nafees), multiple sizes, paper textures, blur, skew, JPEG, rules, stamps,
  detector margins, headings, multi-column pages.
- 50–100k line crops, labels rendered from the same text and font.
- Keep a **page-level** synthetic set with known line boxes for detector tests.

### Public data

Search for the **official UNB train split**, Urdu printed line datasets, and
Arabic-script OCR corpora; check licenses. If UNB train exists, train on it and
evaluate on the official test split. Do not train on the 300 eval pages.

Split by **page**, never by line. Hold out 100 pages that are never used for
model selection.

## 5. Model choice

First compare zero-shot line recognizers on 500 oracle crops:

| candidate | why |
|---|---|
| Qwen3.5-2B | current; mature only after `fla-core` + `causal-conv1d` |
| Qwen2.5-VL-3B | mature Unsloth 4-bit path, strong Urdu tokenizer |
| PaddleOCR Urdu rec | fastest; fine-tune on line crops is cheap |
| Florence-2 | small, OCR-oriented; check Urdu tokenizer coverage |
| TrOCR-style + Urdu BPE | published UNB winner; most engineering |

Pick by **CER and seconds/line**, not parameter count. Then fine-tune the winner:

- Prefer a **mature training stack**. Qwen2.5-VL-3B + Unsloth 4-bit LoRA is the
  lowest-risk 2–3B option on a T4; PaddleOCR is the lowest-risk small option.
- Qwen3.5-2B only after the fast path imports cleanly (`fla-core==0.6.0` **and**
  `causal-conv1d`); otherwise it is a quota sink.
- Freeze the vision tower, LoRA the language stack, fp32 master weights, fp16
  autocast, batch 1 / grad 8, max seq 1024, image cap 1024×256.
- 1–2 epochs on 20k real + 50k synthetic lines. Save every 200 steps so a
  canceled session still yields an adapter.
- Evaluate on **oracle crops first**, then the full page pipeline.

## 6. Decoding and correction

- Train an Urdu **KenLM** (or n-gram) on the training labels plus a public Urdu
  corpus; use shallow fusion or n-best rescoring. This is the cheapest word-level
  gain after SFT.
- A **word lexicon** correction pass only for OOV/low-confidence lines; never
  rewrite high-confidence text blindly.
- **ByT5-small** correction trained on synthetic OCR noise (deletions,
  insertions, Nastaliq look-alike substitutions) if time allows.
- **GRPO with CER reward** only after a strong SFT checkpoint; it is unstable on
  a 2B model and should not be the first run.

## 7. Evaluation and the SOTA claim

- Use the **official UNB split and metric**. Report raw, EVAL and LENIENT;
  page-level and line-level; 95% bootstrap CI; per-source breakdown.
- Report segmentation recall and the oracle gap alongside CER.
- A blind holdout beyond the fixed 100-page prefixes is mandatory for a
  generality claim.
- Realistic target: **<15 CER UNB, <10 CER Qaari**. Claim SOTA only after the
  official protocol reproduces and a third-party script agrees.

## 8. Two-week order

| day | work |
|---|---|
| 1 | scoring fix, oracle boxes, zero-shot crop/prompt sweep |
| 2 | Qaari line mining + 100-crop QA |
| 3 | zero-shot recognizer bake-off; pick model |
| 4 | 20-step smoke, then SFT on real+synthetic lines |
| 5 | evaluate oracle lines, then page pipeline |
| 6 | KenLM/lexicon, error analysis |
| 7 | detector improvement, blind holdout |
| 8+ | ablations, official protocol, report |

## Tomorrow's consults

Use **Fable 5.2 at `medium` only**; use **Gemini 4 Carbon at `high`**. One
question per consult, brief ≤350 tokens.

### Fable 5.2 — strategy (medium)

> Qwen3.5-2B zero-shot per-line Urdu OCR: UNB-300 25.7 CER, Qaari-400 19.3
> (n=100). Published TrOCR UNB ≈15.9. Data: 1,437 Qaari page scans (707×1000,
> page labels without line breaks), 1,790 synthetic line/paragraph crops, no UNB
> train split. One T4 16 GB, 12 h. Qwen3.5 SFT is unstable (torchao, Trainer
> shapes, OOM); Qwen2.5-VL-3B + Unsloth and PaddleOCR are available. Rank by
> probability of <15 UNB CER in two weeks: (a) mine Qaari pages into aligned
> line crops, fine-tune Qwen2.5-VL-3B; (b) fine-tune a PaddleOCR/TrOCR line
> recognizer; (c) zero-shot + LM rescoring; (d) fix the segmenter first. Which
> one, and give the exact line-alignment algorithm, model, loss and the one
> budget-wasting trap? If (a), how do I align page text to detected lines
> without line labels?

### Gemini 4 Carbon — systems (high)

> Kaggle T4 16 GB, current torch/CUDA. Target: fine-tune a 2–3B VLM line
> recognizer on ~20k real + 50k synthetic Urdu line crops in one session, then
> infer ~10 lines/page. Give exact install commands for `fla-core==0.6.0` and
> `causal-conv1d` on sm_75; whether to use Unsloth or a minimal forward/backward
> loop; batch/seq/image sizes; a <45-minute smoke; and the top three cuts to
> finish under 4 hours. Which popular optimization is a trap on T4?

## Traps to avoid

- Training on Qaari **pages** and serving **lines**.
- Another Qwen3.5 Trainer debugging loop without real line data.
- Quoting the unmeasured `-fast` profile.
- Treating n=20 as a win.
- Reporting only normalized CER, or only raw CER.
- Changing the detector, recognizer and metric in the same run.
- Using `high` effort for Fable 5.2.
