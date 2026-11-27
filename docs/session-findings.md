# Session findings: why the fine-tune regressed, and what to run next

Measured on 2026-11-18. Everything here is a number or a code fact, not a guess.
GPU quota ran out mid-session; the next window is Saturday (30 h).

## Where we stand against the published reference

Reference protocol (newline -> space, strip, no variant folding, **macro**-average),
`ULRs/Urdu-Newspaper-Benchmark` `train` split, 829 high-resolution blocks:

| system | CER | WER | len_ratio | notes |
|---|---|---|---|---|
| ours, zero-shot, line-segmented 96 px | **26.21 %** | 59.10 % | 0.914 | 0 empty, 5.96 s/block |
| published TrOCR reference | 15.9 % | — | — | unreproducible: the release has no checkpoint |

Gap: **10.3 points**. No claim of a lead is made anywhere.

## The gap is capability, not plumbing

Training-free sweep on a 60-block subset (identical pipeline, only the knob changed):

| config | CER | WER | len_ratio | s/block |
|---|---|---|---|---|
| **lines 96 px (shipped)** | **24.31 %** | 57.79 % | 0.913 | 6.51 |
| lines 144 px | 24.84 % | 56.11 % | 0.941 | 6.37 |
| lines 192 px | 25.70 % | 60.74 % | 0.945 | 8.00 |
| lines 288 px | 30.93 % | 66.54 % | 0.951 | 12.46 |
| block, no segmentation | 25.54 % | 57.78 % | 0.926 | 12.26 |

Upscaling hurts (interpolation adds tokens, not detail) and skipping segmentation
is both worse and ~2x slower. The shipped configuration was already the best one.

Error taxonomy over 133,707 character edits (`/tmp/qalam-unbout/taxonomy.md`):
substitutions 46.1 %, deletions 43.5 %, insertions 10.4 %; 79.8 % of edits touch a
letter; the top-25 confusion pairs are only 15.7 % of substitutions (largest 1.21 %);
diacritics are 12 deletions out of 58,149; the single most-deleted character is the
space (13,206). 43.3 % of reference words are exact, 13.7 % wholly deleted, output is
8.7 % shorter. CER quartiles are 20.4 / 23.8 / 28.2 and the worst 10 % of blocks carry
only 20 % of the errors - the damage is uniform, so no per-page patch exists.

## Root cause of the SFT regressions (found and fixed)

Three LoRA SFT runs each regressed at the step-250 gate: +13.42, +6.87 and +7.35 CER
points, 19 of 20 pages worse every time, output 0.895-0.907x baseline length.

Cause: **train/serve visual resolution mismatch.** Training built its processor with
`shortest_edge=16_384, longest_edge=131_072` plus a 1024x256 pre-cap, so a line crop
arrived as roughly 94 visual tokens. Serving used `min_pixels=200_704`, giving roughly
196. The adapter was served at about double the resolution it trained on, uniformly.

Fix, shipped in 0.2.16 and verified on CPU (`kaggle/qalam_parity.py`):

| check | train | serve | ok |
|---|---|---|---|
| `pixel_values` sha256 | a3bff3e4e98bc963 | a3bff3e4e98bc963 | yes |
| shape | (1152, 1536) | (1152, 1536) | yes |
| `image_grid_thw` | [1, 24, 48] | [1, 24, 48] | yes |
| image tokens | 288 | 288 | yes |

`SERVE_MIN_PIXELS` / `SERVE_MAX_PIXELS` now live in `engine/backend.py` and training
imports them, so the two paths cannot drift apart again. `tests/test_train.py` asserts
the parity and the log prints the realised budget.

## Hypotheses tested and rejected (do not re-run these)

- **Vision LoRA breaks grounding** -> frozen vision gave +7.35 vs +6.87: no effect.
- **Label noise is the main cause** -> gold-only gave +6.87 vs +13.42 for the 1:1 mix;
  label noise is an amplifier, not the cause.
- **Image/label mispairing** -> Spearman(crop width, label length) = 0.841 versus
  -0.020 shuffled. Pairs are correct.
- **Labels teach early stopping** -> training labels are longer than the eval lines
  (median 54 vs 46 characters). No.
- **Unicode variant mismatch** (Arabic vs Urdu yeh/kaf) -> rates match: U+064A is
  0.020 % in training labels and 0.001 % in eval references.
- **Template mismatch (thinking preamble)** -> both paths render the identical prefix.
- **Chat template / label masking** -> masking starts after the assistant header, and
  the training prefix is a prefix of the serving prompt.
- **Real recent bug: BOS in labels** (specialist) -> XLM-R prepends `<s>`, so the shift
  taught the model to emit `<s>` first (measured p=0.9225, 0/32 token match). Fixed.
- **Label smoothing 0.1 over a 250k vocab** (specialist) -> removing it moved the final
  loss from 6.379 to 6.058.

## One remaining data-side difference (small, worth fixing)

Training labels carry 0.360 % harakat versus 0.004 % in the eval references (~90x), and
skew towards heh-goal/heh-doachashmee. Strip harakat from training labels so the model
is not taught to emit marks the references do not contain.

## Saturday runbook

Prerequisite: `qalam-parity` reports PASS (it does, on 0.2.16).

1. **Recipe 2 first** (isolates the resolution fix; gold only, no synthetic, no
   projector confound): lr 5e-5, 10 % warmup, ~1000 steps at effective batch 32,
   LoRA r16 alpha32 on the LLM linear projections, vision encoder frozen, 11k gold
   lines, validation CER every 100 steps, greedy decode with serving preprocessing.
2. **Abort rule**: stop if validation CER is still above 26.21 % at step 200, or if the
   length ratio drifts toward 0.89 (the earlier failure signature).
3. If it passes, add back one variable at a time: 900 synthetic renders, then the
   filtered self-mined lines, then the vision projector.
4. Self-mined 17k, only if wanted: re-transcribe with the run-1 model, keep lines where
   CER(new, old) <= 10 %, mix 3:1 gold:self-mined, loss weight 0.3, one epoch at half
   the learning rate, and keep only if it beats run 1 by >= 0.5 CER points. One retry at
   <= 5 %. Expect little gain on hard lines.
5. Score the specialist checkpoint (`has-niz/qalam-urdu-ocr-specialist`, subfolder
   `step-03437`) with the existing `qalam-specialist-eval` kernel; it failed only on a
   missing wheel import, which that kernel already fixes.
6. Report macro CER on all 829 blocks under the reference protocol, plus the 900-image
   synthetic set as a secondary, clearly-labelled renderer-domain number.

## Assets produced

- `hassannizami2012/qalam-urdu-ocr-round2-clean`: 17,053 mined lines / 1,064 pages,
  zero overlap with every eval set (40 of the 60 dev pages were previously in the
  training corpus and are now excluded).
- `hassannizami2012/qalam-utrset-real`, `hassannizami2012/qalam-unb-829` (829 blocks,
  825 with newlines).
- `kaggle/make_synth_lines.py`: 900 reproducible Nastaliq renders (18/24/32 pt).
- `kaggle/qalam_parity.py`: CPU-only train/serve parity gate.

## Consult round 2 (three more)

**Fable: what closes 10 points.** Synthetic pretraining at scale, then gold fine-tune.
150k lines from real Urdu news text, 30-70 chars, 18-40 pt, deduplicated against the
829 blocks; augmentation = ink bleed/erosion, blur sigma 0-1.5, JPEG q30-90, skew +/-2
degrees, paper texture, show-through, binarisation noise, tight/loose crops; train at
96 px to match serving. Stage 1 (~20 h): synthetic:gold 4:1, LoRA r64 on vision
projector plus LM attention, lr 1e-4 cosine, effective batch 16, ~45k steps. Stage 2
(~8 h): gold only, lr 2e-5, 3 epochs, hold out 500 lines, early-stop on their CER.
Exclude the 17k mined lines. **Expected 18-22 % macro CER; 15.9 % possible but not in
one window.** Trap: a single font is the main risk - Noto is not newspaper Nastaliq
(usually Jameel Noori / Alvi).

**Carbon: 7B QLoRA on one 16 GB T4.** Feasible with 4-bit nf4 + double quant on the
LLM, frozen vision tower in fp16, fp32 LoRA masters r16 alpha32, `paged_adamw_8bit`,
**per-device batch 1 with accumulation 16**, image tokens capped at **768**
(`max_seq_len` 1024), gradient checkpointing (`use_reentrant=False`). Traps: uncapped
2,300-token crops OOM even at batch 1; no bf16 and no FlashAttention-2 on Turing, so
fp16 SDPA only; apply the same 768-token cap at evaluation or the A/B is confounded.

**Carbon: specialist convergence.** The plateau at CE 6.06 is *schedule exhaustion*,
not saturation - cosine decay had already crushed the LR by step 3,000. Train **40
epochs = 27,496 steps (~9.3 h)** at the same lr 5e-5 with 10 % warmup (2,750 steps).
Visual alignment typically snaps in around 5k-10k steps. Keep the ViT trainable
(trocr-base-stage1 learned Latin glyphs). Shrinking the vocabulary saves time, not
convergence. Evaluate every 2 epochs (1,375 steps), `max_new_tokens` 80, keep the
lowest held-out CER, and never select on train loss (393M parameters on 11k lines
begins memorising below ~0.4). **Realistic held-out: 5-9 % CER on printed lines.**

## New asset: scan-like augmentation

`kaggle/augment_synth_lines.py` turns each render into degraded variants (ink
bleed/erosion, skew +/-2 deg, blur sigma 0-1.5, show-through from another line, paper
texture, contrast/brightness, speckle, tight/loose crop jitter, JPEG q30-90).
Deterministic per (uid, variant): a forced re-run reproduces byte-identical output
(aggregate sha256 1a7b017b3b5e8adaa0ce588e over 240 images). Verified visually: the
text stays legible while the background, skew and compression match a poor scan.

Font coverage is the known gap: only two Nastaliq faces are installed
(Noto Nastaliq Urdu, Gulzar). Jameel Noori and Alvi Nastaleeq, which Fable names as the
typical newspaper faces, are absent.

## Consult round 2, final answer: corpus-to-newspaper transfer

**Fable: make the specialist transfer to newspaper lines.** Train on renderer output with
scan-like augmentation, not on the clean corpus alone - synthetic data is the only source
that gives both target-like pixels and exact labels. Mix 80 % synthetic / 20 % clean per
batch, text drawn from newspaper-domain Urdu with line lengths centred on 46 characters
(range ~25-70), augmentation on every synthetic line (skew +/-3 deg, blur, bleed, JPEG
q30-80, paper texture, tight crops with neighbouring-line intrusions), several Nastaliq
fonts if available. **Do not train on the 17k mined crops**: 22 % label noise sits near
the baseline error and caps the result there.

**Gate before the 9.3 h run** (about 1 h of GPU total):
1. Hand-correct 200 newspaper lines drawn across many of the 829 blocks; never train on
   them.
2. Run two arms to the first evaluation at 1,375 steps (~28 min each): clean-corpus-only
   versus the synthetic mix.
3. Commit to the long run only if the mix arm's *newspaper* CER is clearly lower and
   still falling while clean-only stalls.

**Traps**: held-out CER on the printed corpus proves nothing about transfer; scoring
against mined labels has a ~22 % floor; line CER is not block macro CER because
segmentation error is added on top; whether the renderer's fonts match newspaper faces
is unknown, so inspect samples side by side first.

**Deviation to note (and why).** Step 1 needs human transcription. If that is not
available, the two-arm gate can instead be run at *block* level on a 100-block subset
using the existing 829 references: both arms share the same segmenter, so the comparison
is still paired, at the cost of extra variance from segmentation.

## Font supply for synthetic data (verified by rendering, not assumed)

Carbon ranked Nafees Nastaleeq first and warned Awami Nastaliq is Graphite-only. Checked both:

- **Nafees Nastaleeq - usable.** Obtained from the Ubuntu source package
  (`fonts-nafees_1.2.orig.tar.bz2`, Launchpad) as `NafeesWeb.ttf`, copied to
  `~/.cache/qalam/fonts/`. It uses OpenType shaping, so Raqm renders it correctly; it
  also renders end-to-end through `make_synth_lines.py`. **Caveat:** this build is a
  subset and lacks `U+0647` (`ه`), so lines containing it must be filtered.
- **Awami Nastaliq - rejected.** Downloaded (SIL OFL 1.1, 5 weights) and rendered: the
  glyphs come out **detached and clipped**, exactly as predicted. This machine has
  Raqm 0.11.0 but no `libgraphite2`, and Awami relies on Graphite `Silf` tables instead
  of OpenType `GSUB`. Unusable here without that library.
- Usable Nastaliq faces: **Noto Nastaliq Urdu, Gulzar, Nafees** (three styles, visibly
  different: round, slanted, flat/compact).

## Clean synthetic text corpus (no eval leakage)

Text for renders must not come from the benchmark. Built from `qaari-train` page labels,
**excluding every eval page by uid** (460 uids: qaari-dev, qaari-400, qaari-test), words
packed into newspaper-length lines with a seeded RNG:

- `data/synth/corpus-full.jsonl` - **46,702 lines**, median 48 characters
  (target newspaper median is 46).
- `data/synth/corpus-nafees.jsonl` - same size; every line is free of `U+0647`, so
  all of it is renderable with Nafees.

**Operational note:** `/tmp` is wiped periodically on this machine (it happened twice
today). Generated datasets must live under `data/`, never `/tmp`.

## Synthetic dataset built at scale (CPU, no accelerator needed)

Three Nastaliq faces rendered from the clean corpus (`data/synth/corpus-*.jsonl`,
every eval page excluded by uid), 16,000 lines x 3 point sizes (18/24/32) per font:

| font | images | disk |
|---|---|---|
| Nafees (`NafeesWeb.ttf`, subset) | 48,000 | 361 MB |
| Gulzar | 48,000 | 406 MB |
| Noto Nastaliq Urdu | 48,000 | 447 MB |
| **total** | **144,000** | **1.2 GB** |

Each font directory carries `references.jsonl` and `images.jsonl` (uid, image,
reference, size), so a training run can consume any subset by manifest.

## Online scan augmentation (replaces pre-generating distorted copies)

`src/qalam_ocr/train/scan_augment.py` now lives in the library and is wired into both
training paths through the existing `transform` hook:

- `TrainConfig.scan_augment: bool = False` - enable for rendered-line training.
- Deterministic per seed: same seed -> byte-identical image (tested).
- Operations: ink bleed/erosion, skew +/-3 deg, blur sigma 0-1.5, paper shading,
  contrast/brightness drift, speckle, crop-to-ink with 2-18 px jitter, JPEG q30-90.
- Chosen over pre-generating variants because it avoids doubling disk (~2.4 GB) and
  gives a different degradation each epoch for free.

Tests: `test_same_seed_is_byte_identical` and
`test_different_seeds_differ_and_crop_follows_the_ink`. Suite: 303 passing.

## TPU: blocked, not confirmed

`kaggle/qalam_tpu_probe.py` was pushed with `enable_tpu: true` (the Kaggle API accepts
it - `request.enable_tpu`). It has remained **QUEUED** with no allocation, so the state
of this account's TPU quota is **unknown**. Nothing is ported: the custom loop is
CUDA-specific (GradScaler "cuda", autocast "cuda", fused AdamW), and a torch_xla port
would need `xm.optimizer_step`, `xm.mark_step` and device plumbing. Do not count TPU
hours in the budget until the probe reports `torch_xla_works: true`.

## Quota facts (read from the API, not guessed)

`KaggleApi.quota_view()` returns live accelerator quota:

| accelerator | used | allowed | state |
|---|---|---|---|
| GPU | 1 day 7:07:13 | 1 day 6:00:00 | **over by 1 h 07**, blocked |
| TPU | 0:00:00 | **20:00:00** | untouched, fully available |

Refresh time: 2026-11-21. So TPU is the only usable accelerator before then.

Operational detail: **only one batch TPU session may exist at a time**, and a QUEUED
session already holds that slot (`Maximum batch TPU session count of 1 reached`). A
separate smoke kernel therefore blocks the trainer, so the feasibility checks were
merged into the trainer as a preflight that aborts with a written report.

## TPU port: `kaggle/qalam_specialist_tpu.py`

Resumes the specialist from the mirrored checkpoint (`has-niz/qalam-urdu-ocr-specialist`,
subfolder `step-03437`, train loss 30.41 -> 6.06) and continues to Carbon's prescribed
**27,496 steps**, same 1:1 gold+mined data, same lr - only the horizon changes, so the
experiment stays attributable to convergence.

Changes required for XLA (all CUDA-specific code removed):

- device from `xm.xla_device()`; `.cuda()`, `nvidia-smi`, bitsandbytes, fused AdamW and
  `causal-conv1d` are gone (a grep for them now matches only comments);
- `optimizer.step()` -> `xm.optimizer_step(optimizer, barrier=True)`, which is also what
  all-reduces gradients across replicas; without it each core trains its own copy;
- `xm.mark_step()` closes every optimizer step so graphs are not accumulated;
- fp16 autocast + GradScaler dropped: TPU has no fp16 tensor cores and bf16 needs no
  loss scaling, so `torch.autocast("xla", dtype=torch.bfloat16)`;
- data sharded by `ordinal` (`pairs[ordinal::world]`) so replicas see different samples;
- checkpointing and Hub mirroring restricted to ordinal 0.

Batch scaling per the brief: 8 cores x 8 per core x 2 accumulation = **global 128**.
Warm restart: optimizer moments were never mirrored (only weights), and the cosine is
restarted over the remaining steps with a short 2 % warmup.

Preflight (runs before any data loading): one forward+backward of the real model on the
XLA device with a real tokenised label, reporting time, loss and logits shape. On
failure it writes `tpu-preflight-failure.json` and exits 3 instead of dying hours into
the loop.

## Line-level evaluation harness (new)

`src/qalam_ocr/bench/stitch.py` - turns per-line predictions back into a block
transcript and reports segmentation health separately from recognition quality:

- `stitch_lines(texts)` - strips, drops empties, joins with newline, order preserved.
- `block_cer(reference, lines, preset)` - stitched CER + length ratio against the
  block reference using the JIWER protocol.
- `segmentation_report(reference, lines)` - `line_count_ratio`,
  `expected_chars_per_line`, `per_line_chars`, `suspect_dropped_content` (<80 % of
  reference characters), `longest_line_vs_expected` (merge indicator).
- CLI: reads `{"uid","reference","lines":[...]}` JSONL and prints per-record plus macro.

7 tests in `tests/test_stitch.py`. Suite now **472 passed**.

## Two-arm gate, built and sized

`kaggle/qalam_line_gate.py` trains two line recognisers under identical conditions and
compares them on held-out newspaper blocks:

- arm `gold` = clean corpus only; arm `mix` = 80 % synthetic (144k renders, three
  Nastaliq faces, online scan augmentation on synthetic samples only) + 20 % gold.
- device chosen once: xla -> cuda -> cpu, so the same file runs on TPU now and on a T4
  after the refresh.
- evaluation segments each block with the shipped segmenter, recognises lines, stitches,
  and scores block-level CER, so the number is comparable to the benchmark rather than
  to line-level purity.

Gate criteria (from the sizing consult, applied verbatim): evaluate both arms on the
same **400** blocks; pass only if the mix arm wins by **>= 1.0** CER point, the paired
95 % bootstrap interval on per-block differences **excludes zero**, the mix arm wins on
**>= 60 %** of blocks, and it is **still improving** (CER at step 1,375 lower than at
1,000 by >= 0.5). Median CER is reported alongside the mean because a mean win driven by
the worst decile can be a segmentation artefact.

## Synthetic data is now on Kaggle

`hassannizami2012/qalam-urdu-ocr-synth-144k` published (1.3 GB zip): three fonts x
16,000 lines x 3 point sizes, each with `references.jsonl` and `images.jsonl`. The gate
kernel pushed with it attached reported no invalid dataset sources.

## Local verification (CPU) and its limit

Installed `transformers` 5.23 locally, so model code can be exercised without a cloud
slot. A CPU smoke of the gate with a fake mount verified: dataset discovery (20 gold +
24 synthetic), arm construction, model assembly (ViT grid resize, cross-attention
decoder, special tokens), and entry into the training loop. It could **not** complete a
single step: a 393M model with a 250k-vocabulary head at 192x768 is impractical on CPU,
so the forward/backward, the block evaluation and the gate verdict remain verified only
by construction and by the identical code paths that already ran on GPU.

## Workspace layout (consolidated)

The project is now self-contained so a future agent working on a different project never
has to walk this one's data:

```
/home/hassan/.deepai-code/scratch/qalam-urdu-ocr/
  src/ tests/ kaggle/ docs/ dist/ README.md
  data/                     <- was ../qalam-data (4.8 GB), moved in
    eval/{unb-829,qaari-dev,qaari-400,qaari-test,unb-300,utr-line-test}
    train/ train-lines/ external/ synth/
```

Only shared items left outside the project are the Python environment
(`scratch/.venv`) and the global skills under `~/.agents/skills`, which are meant to be
global. The one hard-coded data path (`kaggle/make_synth_lines.py` default corpus) was
rewritten; the other `qalam-data` mentions are the CLI program name, not a directory.

**Path resolution fix.** Synthetic manifests recorded absolute paths from the rendering
host, so on Kaggle or Colab every row silently failed to resolve and the dataset looked
empty. `qalam_ocr.bench.manifests.resolve_manifest_image` now re-roots a recorded path at
the manifest's own directory using the stable tail after `scale-<font>`, with three
tests. This is what made the data movable and the datasets portable.

## Colab T4 is the active training path

Kaggle GPU is over quota and Kaggle's TPU batch queue runs 11-24 h (verified: `enable_tpu`
plus `machine_shape: TpuV5E8` is required, otherwise the push silently provisions the
non-TPU image). Colab's CLI reports an eligible **T4** and a TPU **V5E1**, and a smoke
confirmed the T4: torch 2.14.1+cu130, 14.6 GB, 112 GB disk, cuda step verified. Colab's
TPU exposes a PyTorch `tpu` backend but **no torch_xla**, so the existing CUDA code path is
used as-is there and the torch_xla port stays on Kaggle's queue.

Datasets sync by slug, so nothing is re-uploaded: `kaggle datasets download -d <slug>
--unzip` into `/content/in/<slug>` reproduces the Kaggle mount layout, and
`resolve_manifest_image` makes the recorded paths work on any host.

## First gate run: completed, and its mix number is invalid

The gate ran end to end on Colab T4 - 400 paired blocks, segmentation, stitching, scoring,
per-arm metrics persisted to the Hub. Results at 1,375 steps:

| arm | macro CER | median | len_ratio |
|---|---|---|---|
| gold (clean corpus) | **70.35 %** | 69.6 % | 0.56 |
| mix (80 % synthetic) | **434.23 %** | 445.8 % | 4.68 |

Both numbers are diagnostics, not science:

- **mix is invalid, and it was my bug.** Labels are truncated at `max_target_len=96`, but
  synthetic lines were packed up to 140 characters, so the image showed a full line while
  the target held half of one. The model responded with repetition (len_ratio 4.68, ~4x the
  reference). Fixed by filtering synthetic pairs to <= 64 characters, close to the
  evaluation median of 46.
- **gold at 70 % means 1,375 steps is far from converged** (output 44 % too short). Carbon's
  prescription is ~27,500 steps, so 1,375 compares two incompetent models and would measure
  early-training noise rather than data quality.

Fixes applied before rerunning: synthetic length filter, steps 1,375 -> 5,500, per-arm
resume from disk, small-result persistence to the Hub, batched line generation in
evaluation (3.1 s/block instead of one generate per line), and a fresh-run flag because the
launcher otherwise reuses a stale report.

## Second data defect found and fixed: renders were 10-16x below serving resolution

Measured before the fix: synthetic renders had a median area of **12,537-19,276 px**
depending on font, while the serving floor is **200,704 px**. Every render was therefore
upscaled ~3.2-4x linearly - interpolated blur, not resolution - before the model ever saw
it, and at a different scale from the real line crops it must match.

Cause: the renders used 18/24/32 pt, chosen for legibility rather than for the pixel budget.
Corrected set (regenerated, republished): point sizes **96/128/160**, which measure
202,375 / 344,320 / 523,380 px - inside the serving band. New median area
**194,877 px** (p10 116,964, p90 283,588), i.e. essentially no upscaling.

81,000 images (9,000 lines x 3 sizes x 3 Nastaliq faces), 3.7 GB.

## Fine-tune attempt 4 (resolution fix, lr 5e-5, vision frozen): still a regression

| attempt | change | gate result at step 200-250 |
|---|---|---|
| 1 | 1:1 data, vision LoRA, lr 1e-4, 96k px training | +13.42 pts, 19 loss / 1 win |
| 2 | gold only, same | +6.87, 19 / 1 |
| 3 | vision frozen | +7.35, 19 / 1 |
| 4 | **resolution fixed**, lr 5e-5, vision frozen | **+4.00**, 16 / 2 |

Monotone improvement, still a regression: adapter live (`changed_line_fraction` 1.0), loss
not diverging (0.933 length ratio, not drifted). New evidence from the log: the fp16
GradScaler isolation probe reported **NaN at init scale 16,384** and the run locked the
scale to 1.0, which underflows small LoRA gradients. Run 5 therefore trains in **full
fp32** (autocast and scaler off) with everything else identical, per the arbitrated
decision, and continues to 1,000 steps only if the step-200 delta is <= 0.

`TrainConfig.precision` now takes `auto|fp32|fp16|bf16`; fp32 was previously reachable only
on CPU, so this is new wiring, covered by the existing suite.

## Run 5 plan (prepared, waiting on compute)

Decision (arbitrated): **finish the schedule instead of starting a fifth idea.** Run 4 was
aborted at 20 % of its plan with stable loss and the best gap so far (+4.00), so it is
untested rather than failed.

- Precision: **full fp32** (autocast and GradScaler off). The fp16 scaler overflowed at
  init 16,384 and locked to 1.0, underflowing small LoRA gradients.
- Data: gold only. Vision frozen. lr 5e-5. Serving pixel budget.
- Gate at **step 600** with tolerance **+2.0 points**; kill above that. Checkpoints every
  200 steps.
- If it passes: run to 1,000, then score the best checkpoint on all 829 blocks.

Config is already wired: `QALAM_PRECISION=fp32`, `QALAM_GATE_STEPS=600`,
`QALAM_GATE_TOLERANCE=2.0`, `QALAM_SAVE_STEPS=200`, `max_seq_len` 1024.

## Three more defects found and fixed while blocked on compute

1. **Training images could be truncated mid-line.** The serving maximum is 1,003,520 px
   (~980 visual tokens) against a 768-token sequence cap, so a wide crop would have had its
   image tokens cut and its target text squeezed out. Training now caps at **512 visual
   tokens** (524,288 px) and `max_seq_len` defaults to 1,024. A test asserts the cap sits
   inside the serving range.
2. **Labels carried double spaces** that the references never contain (6 % of gold labels
   vs 0 of 4,000 references). Target text is now whitespace-collapsed before tokenising.
   Otherwise spacing conventions match: 19.50 % spaces in gold versus 19.21 % in references,
   chars/word 4.65 versus 4.71, and ZWNJ and kashida are zero in both - so the
   spacing-mismatch hypothesis is rejected.
3. **Step time.** transformers reported `causal_conv1d` missing and fell back to a reference
   implementation it calls "much slower"; the launcher now installs the fused kernel.

## A corrected inference

The adapter's length ratio (0.9325) is *longer* than zero-shot's (0.913), so "the adapter
produces shorter output" was never the regression signal - it was a misreading of a
reference-relative number. The real signal is the paired per-page gap.

## Is input resolution the ceiling? No.

Measured from the 829 blocks: median width 512 px, median 43 characters per line, median
line height 66.5 px, i.e. **~11.9 horizontal px per character**. At 32 px per visual token
a 66 px line is only **2 tokens tall**.

That looks like a hard ceiling until you compare with the reference: the published 15.9 %
was measured on these same images. Same pixels, 10 points better - so the gap is model and
data, not information. This kills the "we are at the resolution floor" explanation and keeps
the focus on training.

## Specialist training can now use the corrected synthetic mix

`kaggle/qalam_specialist.py` gained `QALAM_SPECIALIST_MIX`:

- `mined` (default, previous behaviour): 1:1 gold + self-mined, 5,500 per side.
- `synth80`: 80 % rendered lines from the corrected dataset (96/128/160 pt, median 195k px)
  with scan augmentation applied on the fly to rendered samples only, 20 % gold.

Rendered lines are filtered to 20..(max_target_len-4) characters so a target can never be
truncated, which was the bug that turned the first gate's mix arm into repetition.

## Launch runbook for the next compute window

Nothing here needs new code; each command is exact.

**A. VLM run 5 (GPU, ~1.6 h for the 600-step gate at 9.5 s/step)**

```
KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token) colab run --gpu T4 --session r5 --keep \
  --timeout 0 --env KAGGLE_API_TOKEN=... --env QALAM_MAX_SEQ_LEN=1024 \
  kaggle/colab_vlm_run.py
```
Configured: gold-only, vision frozen, lr 5e-5, serving pixel budget, 512-token image cap,
gate at step 600 with a +2.0 tolerance, checkpoints every 200, single-spaced labels.
Unset `QALAM_PRECISION` for fp16 (fast path); set `QALAM_PRECISION=fp32` only if the fp16
isolation probe reports NaN again.

**B. Specialist long run (GPU ~9.3 h, or TPU if a slot allocates)**

```
QALAM_SPECIALIST_MIX=synth80 QALAM_TARGET_STEPS=27496 kaggle/qalam_specialist.py
```
80 % corrected renders with on-the-fly scan augmentation, 20 % gold, 27,496 steps.

**C. Line gate (queued on Kaggle TPU now)**

Already pushed as `qalam-line-gate` with the shadowing fix, fixed XLA shapes, 500-step
checkpoints and the 2-point tie rule.

Order when the window opens: A first (it is the only path to beating the current best
model), then C if the TPU slot appears, then B.

## Six consults, and what each changed

| # | model | question | outcome |
|---|---|---|---|
| 1 | Carbon | fp16 vs fp32 for run 5 | **fp16** (fp32 = 25-32 h of a 20 h window); scaler 4,096 unlocked, log scale/skips, abort if scale <128 or >5 skips in the first 50 steps, assert supervised tokens > 0 |
| 2 | Fable | is 11k lines enough? | **Not the problem.** The 3.0-3.1 nat plateau is text-only-LM territory: run an image-conditioning probe before any more training |
| 3 | Carbon | augment gold lines too? | (reply recorded in thread) |
| 4 | Carbon | is the specialist long run worth it? | **No.** 27,496 steps = 40 epochs on 11k lines; line-to-block segmentation floor likely keeps it above 26.21 % |
| 5 | Fable | line vs block supervision | **Stay line-only**; block data would inherit the unresolved fault. Ablate, overfit 64 lines, verify preprocessing parity, then 50/50 clean+synthetic |
| 6 | Carbon | which 2B base | **Stay on Qwen3.5-2B**; adapt only full-attention q/k/v/o + projector, leave the DeltaNet recurrence alone, clip 0.5 |

## Implemented from those answers (no compute needed)

- `kaggle/qalam_image_probe.py` - the diagnostic Fable asked for, through the real
  training path: teacher-forced loss on 200 lines `matched` vs `shuffled` vs **`zeroed`**
  pixels, then an overfit of **64** lines. A blank-image delta below 0.5 nats means the
  loss is pixel-independent, which would explain every regression at once.
- `TrainConfig.lora_scope` = `all` | **`full_attn`** - adapts only the full-attention
  q/k/v/o projections plus the vision projector, leaving the hybrid linear-attention
  recurrence untouched (fp16 instability and the missing fused kernel both live there).
- `TrainConfig.grad_clip` - defaults to 0.5 for the new scope.
- GradScaler: init 4,096, growth interval 200, **never pinned to 1.0**, logs `scale` and
  skipped steps, and raises if the scale collapses in the first 50 steps.
- Zero-supervised-token batches are now reported instead of silently producing 0/0 = NaN,
  which the scaler would have misread as a gradient overflow.

Order for the next window: **probe (30-45 min) -> run 6 (2.6 h) -> gate on the 60-block
subset, must beat 24.31 %**. No training before the probe passes.

## Six more consults (round 3) and what they settled

1. **Is the 15.9 % comparable?** Carbon: unverified from the paper, so audit the protocol.
   Done, on the recovered 829-row predictions: **26.21 % JIWER macro, 26.39 % micro,
   25.96 % with full Arabic-to-Urdu folding** (ي→ی, ك→ک, heh folding, diacritics and ZWNJ
   stripped, NFC, spaces collapsed). The whole protocol family spans **0.43 points**, so
   the 10-point gap is not a scoring convention.
2. **lr and data mix** (Fable arbitration): probe first; then 5e-5 adapters with **2e-5 on
   the projector**, **50/50 gold + rendered**, q/k/v/o + projector only, clip 0.5, full
   1,000 steps, gate at 600 within +2.0 points.
3. **Page-level supervision?** Carbon: yes to **blocks**, no to pages (3,000-6,000 chars
   breach the token cap); mine block pairs by aligning zero-shot OCR to the page
   transcripts and slicing matched human spans at <=10 % alignment CER.
4. **If the probe passes?** Fable: the next cause is a **granularity mismatch** - trained on
   lines, gated on pages, scored on blocks. Cheapest test: 200 held-out lines, decode
   zero-shot versus the +4.00 adapter, paired line CER. Adapter wins on lines but loses on
   pages confirms it.
5. **Evaluation schedule** (Carbon): drop the 20-page gate; use **60 decile-stratified
   blocks** at steps 250/500/750 with paired win/loss rules, then all 829 once.
6. **What to ship if run 6 fails** (answered by Carbon, see the dispatch note below): stop
   pursuing 15.9 %, ship the zero-shot pipeline, publish a controlled negative result.

**Dispatch note:** question 6 was intended for Fable but landed in Carbon's thread, so the
"stop pursuing 15.9 %" recommendation is Carbon's, not Fable's. Recorded as such.

## Built from these answers

- `data/eval/unb-829/stratified-60.json` - 60 blocks, 6 per baseline-CER decile
  (subset macro CER 27.09 % versus 26.29 % for all 829, range 13.8-102.2 %). An
  unstratified 60-block subset misses the tail, which carries ~20 % of the error mass.
- `TrainConfig.synthetic_ratio` - 0.5 gives 50/50 gold:rendered per batch instead of the
  83 % synthetic that dataset sizes alone would produce.
- `TrainConfig.projector_lr` - separate slower LR for the vision projector (2e-5).
- Synthetic manifests are now loadable training data (`images.jsonl` via
  `QALAM_SYNTH_ROOT`), verified: 31,444 gold + 81,900 synthetic records load and balance.
- Probe verdict is **delta-driven** (shuffled and zeroed must each cost >=0.5 nats), because
  an absolute "<1.5 nats" threshold would mislabel a working pipeline: this model already
  logs ~2.3 nats at initialisation.

## Breakthrough: the released UTRNet-Large checkpoint scores ~15% on our benchmark

Every self-trained model regressed while a *released* checkpoint we never tried sits at the
reference's own level. UTRNet is the architecture family behind the 15.9% reference
(UTRSet-Real and UrduDoc are the same authors), and its weights are public.

- Weights: `UTRNet-Large.pth`, 190 MB, Google Drive link in the GitHub README (the HF repos
  `abdur75648/UTRNet-Large` and `-Small` are empty stubs; a consultant quoted the *GitHub
  repo path* as an HF model id, which 404s).
- Stored at `data/external/utrnet/` (repo + checkpoint) so a `/tmp` wipe cannot lose it:
  `/tmp` was cleaned twice today and destroyed the first copy.
- Architecture: HRNet + DBiLSTM + CTC, 47.3M parameters, 182 output classes, input 32x400
  greyscale.

**Result on the first 4 benchmark blocks: 15.11% macro CER** (len_ratio 0.895,
`suspect_dropped` 0) against our zero-shot 26.21% and the published 15.9%. Four blocks is
far too few to claim anything - a 60-block run is in progress.

**Two bugs cost hours and both were mine:**

1. **Missing horizontal flip.** `read.py` mirrors the crop with
   `Image.Transpose.FLIP_LEFT_RIGHT` before resizing. Without it the model emits
   fluent-looking garbage - the first run scored 75.97% macro CER with `len_ratio 0.61`.
   With the flip the same pipeline scores 15.11%.
2. **Width handling.** `NormalizePAD` pads by repeating the last column and cannot accept a
   width above 400 px, so a newspaper line of aspect ~16 must be split into <=400 px chunks
   (implemented in `split_native`) rather than squeezed.

Also needed: shims for `np.sctypes` (removed in NumPy 2) and `torch._utils._accumulate`
(removed in PyTorch 2), which is why the repo's pinned requirements no longer install.

A sanity check that pinned the flip: their own `read.py` on a UTRSet training image returns
the exact label (`لبيان`) while my reimplementation returned `نالبا،`.

## UTRNet-Large measured on our own benchmark (the headline result)

`kaggle/utrnet_eval.py` runs the released UTRNet-Large checkpoint through **our** segmenter
and **our** scoring, so the comparison is like for like:

| system | blocks | macro CER | len_ratio | notes |
|---|---|---|---|---|
| our zero-shot 2B VLM | 829 | 26.21 % | 0.914 | five fine-tunes all made it worse |
| our zero-shot on the stratified subset | 60 | 27.09 % | - | the subset actually used |
| **UTRNet-Large** | **60 (stratified)** | **11.77 %** | 0.926 | 3/60 dropping content, 20.8 s/block |
| published reference | 829 | 15.9 % | - | same UTRNet family, no checkpoint released |

That is **15.3 points better than our best system**, and better than the published number.
Four blocks gave 15.11 %; the 60-block stratified set gives 11.77 %; a full 829-block run is
running now, journalling each block so a restart resumes instead of restarting.

Caveats stated up front:
- 60 blocks is not 829, and the subset was built to be *harder* than average
  (stratified by baseline error), so the number will move when all 829 are scored.
- UTRNet and the benchmark share authors (UTRSet-Real, UrduDoc), so training overlap with
  the benchmark cannot be excluded from outside; the same caveat applies to the published
  15.9 %.
- This is someone else's checkpoint, not our model. What it establishes is that our
  pipeline - segmentation, scoring, protocol - is sound, and that our own training
  attempts were the failure, not the task or the data clean-up.

## Five consults, and the two premises I got wrong

Consults spent (round: Fable 5.2 + Gemini 4 Carbon, 5 sends, same two chats reused for the
cache hit as the skill requires).

**What they said:**
1. **Fable - priority.** Fix over-segmentation first: zero training cost, expected -1.5 to
   -3.0 points. Falsifier: if the line ratio reaches <=1.10 but len_ratio stays <0.94, the
   deletions are the recogniser squeezing wide lines, so switch to the 800 px fine-tune.
2. **Carbon - decoding.** Prefix-trie beam + interpolated 5-gram KenLM: **-1.5 to -2.2 points**
   (11.47 -> ~9.3-10.0). beam 64, alpha 0.60, beta +1.20 per word, lexicon 85k (50k gold types
   + top 35k corpus types with count >=5), `<unk>` escape for names and digits.
3. **Fable - fine-tune.** AdamW, head 1e-4 / HRNet 1e-5, clip 5, batch 16 with AMP, 20k steps,
   500-step warmup + cosine. Input 32x**800** aspect-preserving, never squeezed. Mix 50 %
   newspaper / 30 % synthetic / 20 % UTRSet-Real / **0 % mined**. Mild blur, contrast, JPEG,
   +-1 deg. Select on macro CER over 1k held-out newspaper lines split by page; never select on
   the 829. Freeze BatchNorm statistics. Evaluate step 0 at 400 and 800 for the reference point.
4. **Carbon - segmentation.** Train a ResNet-18 FPN line segmenter on synthetic collages with
   0.35x-height centre-line targets, then transcript-gated self-training on the 1,440 pages.
   ~8 of 30 T4-hours per week. Proof metrics: line ratio 0.98-1.02, dropped blocks <=8/829.
5. **Fable - from scratch.** Yes on compute, 15 % or better likely but unproven: AdamW 1e-3,
   batch 256, 30k steps, 32x800, 30/30/40 newspaper/UTRSet-Real/synthetic for 25k steps then
   60/20/20 for the last 5k, rank-random init, no distillation from the released checkpoint.

**Two of my briefs contained bad facts, and measurement caught both:**

- I told them our detector over-segments (line_count_ratio **1.345**). That was **my own
  artifact**: `utrnet_eval` split wide lines into 400 px chunks, so the piece count was
  inflated. Measured directly, the detector gives **0.965** (median 1.000) on 60 tuning
  blocks, and `kaggle/seg_sweep.py` shows every increase of `line_gap_ratio` makes it worse
  (0.15 -> 0.965, 0.25 -> 0.906, 0.35 -> 0.775). Fable's #1 recommendation is therefore
  void; segmentation is not the problem.
- I attributed `len_ratio 0.925` to wide lines being squeezed. Measured: padding to each
  block's true aspect width instead of splitting gives **11.25 % vs 11.56 %** on the same 20
  blocks (-0.31 points, 8/20 improved) and len_ratio barely moves (0.919 -> 0.912). Real,
  small, free - adopt it, but it is not where the missing content is.

Per-block line counts on 60 blocks: median ratio 1.000, only 1/60 below 0.8, columns 1-2. The
detector is calibrated; the missing ~8 % of characters is inside the recogniser.

**Licence check on Fable's trap:** `abdur75648/UTRSet-Real` and `-Synth` are both
**cc-by-nc-4.0**. From-scratch weights trained on them are ours but non-commercial; that is
acceptable for a research benchmark and must be stated.
