# 120 GPU-hour plan: three permissive SOTA-class models

## The claim we will defend (per Fable)
Class-scoped only: *lowest CER among open-weight models whose weights and training data
are Apache/MIT/CC-BY*, on a fixed comparison set, zero-shot, same scorer, paired-bootstrap CI.
Every table prints the stronger out-of-class number beside ours.

## Licence-cleared training data

| track | data | licence | clean? |
|---|---|---|---|
| newspaper | urdu-ocr-1M Nastaliq (499,845 renders) | MIT | yes |
| newspaper | 24,771 mined newspaper lines (our transcripts) | ours | yes |
| documents | urdu-ocr-1M Naskh (1,000,160 renders) | MIT | yes |
| handwriting | NUST-UHWR (2,465 lines + transcriptions) | **CC BY 4.0** | yes |
| handwriting | PUCIT-OHUL / MANUU | check each (research terms likely) | gate |
| evaluation only | UTRSet-Real, IIIT-Urdu, UNB 829 | CC BY-NC | eval only |

NUST-UHWR being CC BY 4.0 is what makes the handwriting claim possible at all.

## Compute budget (~120 T4-hours)

| stage | hours | output |
|---|---|---|
| newspaper pretrain v2: 500k Nastaliq, 20k steps, cycle fix, height A/B | 40 | backbone |
| documents fine-tune: Naskh + Nastaliq mix, 4k steps | 20 | docs checkpoint |
| handwriting fine-tune: NUST + augmentation, 4k steps | 20 | handwriting checkpoint |
| decoders: beam+LM tuning, 3-variant selection, N-best rescoring gate | 10 | decode config |
| baseline reruns (EasyOCR, PP-OCRv5, Kraken, Tesseract, TrOCR, Qaari) | 15 | comparison table |
| evaluation runs (each test set once, frozen checkpoint) | 10 | final numbers |
| slack / retries | 5 | - |

## Schedule

1. **Week 1** - newspaper: pretrain v2 (cycle fix), height 48 equal-wall-clock A/B, fine-tune on
   repaired mined labels, select on `utrset-dev.jsonl` (1,000 human lines), one UNB run.
2. **Week 2** - documents: same backbone, Naskh+docs mix; evaluate zero-shot on UTRSet-Real and
   IIIT-Urdu; rerun EasyOCR/Paddle/Kraken/Tesseract on the same lines.
3. **Week 3** - handwriting: NUST-UHWR + stroke/elastic augmentation, initialised from the print
   backbone; evaluate on NUST-UHWR test; compare with ViLanOCR.
4. **Week 4** - freeze, rerun every baseline, produce the paired-bootstrap CI table, publish
   three checkpoints + model cards + the claim wording.

## Gates that stop a false claim

- A win needs a bootstrap 95% CI excluding zero against the best permissive baseline.
- No SOTA line if the newspaper model is above TrOCR's 15.9 CER on UNB.
- No SOTA line for handwriting unless NUST-UHWR test CER is within 1.5 of ViLanOCR's 1.1.
- Test sets are run once per frozen checkpoint; all selection on `utrset-dev.jsonl`.

## Known risks

- 18.42% render CER at step 7000 is not yet evidence of quality on real scans.
- Handwriting data volume (2,465 lines) is small; augmentation and transfer from print are the bets.
- Kaggle scheduling needed a re-push to start kernels; treat QUEUED >20 min as stale.

## Variant: no UTRNet permission, no paid labels

Decision input: the UTRNet authors have not replied, and commissioning ~10k transcriptions is off the
table. Everything below therefore uses only data we can license or own.

### What changes

- The UTRNet-derived checkpoint stays a **research artefact** (CC BY-NC, already on Hugging Face).
  It is not in the sellable MCP bundle and no SOTA claim rides on it.
- The three shipped checkpoints are all trained from `urdu-ocr-1M` (MIT) plus our own mined lines
  plus NUST-UHWR (CC BY 4.0, pending confirmation on Zenodo) plus renders from permissively
  licensed fonts.
- The documents claim is scored **zero-shot on UTRSet-Real and IIIT-Urdu** (evaluation only, which
  their licences allow); the newspaper claim is scored on UNB 829 (evaluation only).

### The three models

| model | backbone | training data | claim target | risk |
|---|---|---|---|---|
| newspaper | HRNet-w32 + BiLSTM + CTC (33.66M) | 500k Nastaliq renders + 24,771 mined lines, repaired labels | lowest CER among permissive open-weight models on UNB (bar: TrOCR 15.9) | render-to-scan transfer |
| documents | same backbone, Naskh-heavy mix | 1M Naskh renders + Nastaliq renders | lowest zero-shot CER among permissive models on UTRSet-Real and IIIT-Urdu | real-scan domain gap |
| handwriting | same backbone, initialised from documents | NUST-UHWR lines + stroke/elastic augmentation | within 1.5 CER of ViLanOCR on NUST-UHWR | only ~2.5k lines |

### Honest ceiling without clean real transcripts

Fable's estimate was 7-9 % CER for a permissive newspaper model on synthetic plus filtered mined
lines, with about a 25 % chance of <=6. The newspaper SOTA claim only needs to beat **TrOCR's 15.9**
among permissive models, which is a materially lower bar than 6.76 and is reachable if the render-to-
scan gap is handled (degradation augmentation, mined real lines in the mix).

### Gates

1. Newspaper: own-model UNB CER must be < 15.9 with permissive-only segmentation, else publish as
   'competitive baseline' with no SOTA line.
2. Documents: must beat the best permissive baseline we rerun (EasyOCR / PP-OCRv5 / Kraken /
   Tesseract) on UTRSet-Real and IIIT by a CI excluding zero.
3. Handwriting: must land within 1.5 CER of ViLanOCR on NUST-UHWR, else publish as an Apache-2.0
   baseline.

## Fable's ruling (2026-11-29): one primary claim, gated by a 6-hour pilot

DECISION: commit to **UNB newspaper paragraphs** as the single permissive-class SOTA claim
(bar: TrOCR 15.9 % CER). Probabilities: UNB 55 %, UTRSet-Real/IIIT 25 %, NUST-UHWR 10 %.

Why handwriting dropped to 10 %: the comparison set is not fixed in our favour. Any permissive
model fine-tuned on the same CC BY 4.0 NUST train split (for example an Apache-licensed VLM) can
beat a 33 M printed-text CTC, and our pretraining is printed Nastaliq, not handwriting. Thin
competition is not the same as weak competition.

Why documents dropped to 25 %: our real training lines are newspaper-only, which mismatches
multi-font UTRSet-Real, and beating self-run EasyOCR/Tesseract while trailing UTRNet's 7.03 %
(CC BY-NC, out of class) is a weak claim without a TrOCR baseline.

### The gate (do this before spending the 120 hours)

1. Fine-tune the step-7000 HRNet checkpoint for **6 T4-hours** on the 24,771 mined newspaper lines.
2. Decode with **beam + char LM** (not greedy) and score:
   - UTRSet-Real dev (1,000 local lines) as the stand-in until IIIT-Urdu is downloaded;
   - IIIT-Urdu (1,610 lines, CC BY 4.0, testing-only) once its archive is fetched.
3. If beam+LM CER <= 12.5 % -> continue the newspaper track and spend the remaining hours.
   If it is > 25 % -> stop and fix HRNet convergence before any further compute.
   Between 12.5 % and 25 % -> continue only with the degradation-augmentation fix, no other spend.

Fable's single missing fact: the real-scan CER of the step-7000 checkpoint after pilot fine-tuning.
Everything else (layout selector, beam+LM decoding, licence table) is already in place.
