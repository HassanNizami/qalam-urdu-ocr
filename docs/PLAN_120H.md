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
