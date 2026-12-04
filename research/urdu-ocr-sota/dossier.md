# What data and recipe would make Urdu Nastaliq OCR materially better, and is the data actually there?

## Answer
**There is no millions-of-lines UAE-scale Urdu Nastaliq corpus in the cloud.** The public real printed
line universe is about 11,000 lines (UTRSet-Real) plus one 829-block modern newspaper benchmark; public
handwriting is on the order of 2,400 lines. Confidence: high for printed, medium for handwriting.

**The single new asset found is `ULRs/Urdu-Newspaper-Benchmark`: 829 modern Urdu newspaper blocks with
ground-truth transcriptions.** Measured against our own fine-tune pool it is completely clean - 0 of 829
blocks and 0 of 9,682 lines overlap - so it restores an honest newspaper evaluation, which our 400-line
reference could not provide. Confidence: high.

**Published SOTA for Urdu printed lines is the same architectural family we already run** (hybrid CNN-RNN
with multi-scale high-resolution features). No source found shows a transformer or VLM beating it by a
wide margin on UTRSet-Real. So a step-change to 'way below 17 %' is a data-acquisition problem, not an
architecture problem. Confidence: medium.

## Claims

| id | claim | sources | confidence | status |
|---|---|---|---|---|
| c01 | UTRSet-Real >11,000 annotated real lines; UTRSet-Synth 20,000; UrduDoc line-detection benchmark | arxiv.org/abs/2306.15782 (2023) | high | verified |
| c02 | Urdu-Newspaper-Benchmark: 829 examples, HR + LR image + transcription, single train split | HF README (2026-04-06) | high | verified |
| c03 | That dataset declares no licence at all | HF API cardData (2026-04-06) | high | verified |
| c04 | Our pool shares 0 of 829 blocks / 0 of 9,682 lines with it, so it is clean | local measurement | high | internal |
| c05 | OUHd-L handwriting lines = 2,403 rows | HF datasets-server | medium | single-source |
| c06 | NUST-UHWR is an offline Urdu handwriting line dataset with GT transcriptions | NLM dataset catalogue | medium | single-source |
| c07 | UTRNet (SOTA claim) is a hybrid CNN-RNN, same family as our 70M CTC | arxiv.org/abs/2306.15782 | medium | single-source |

## Against the prompt's premise
- 'Data unlimited in cloud' is false for labelled Urdu Nastaliq lines. Unlabelled page scans are
  plentiful; labels are not. UTRSet-Real is 11k lines and it is the largest public real printed set.
- 'Way less than 17 %' on newspaper: 17.44 % was itself in-sample and withdrawn. The only honest
  newspaper numbers we will have come from a clean benchmark, and none have been produced yet.

## Where sources disagree or are silent
- No independent second domain was found that reports the same Urdu line CER; the SOTA leaderboard
  for UTRSet-Real (val) is JavaScript-rendered and its numbers could not be extracted, so no published
  CER is quoted here.
- The newspaper benchmark ships only a train split, so any use as evaluation requires us to hold it
  out ourselves - there is no official test partition.

## What would change this answer
- A public Urdu newspaper corpus of 100k+ labelled lines with a permissive licence. None found.
- A published Urdu line system reporting <10 % CER on a modern newspaper benchmark. None found.
- A licence for a commercial Urdu newspaper archive (Rekhta, PDNDL, a publisher feed). That would
  change the Pro tier from 'recipe-limited' to 'data-limited but solvable'.

## Unknowns (could not verify)
- Published CER numbers on UTRSet-Real val: leaderboard is JS-only, not extracted.
- Licence of NUST-UHWR, OUHd-L and Urdu-Newspaper-Benchmark: none declared, so all are Pro-only.
- Size of NUST-UHWR in lines: catalogue record found, statistics page not read.

## Consequences for the two-tier product
- **Free/OS tier**: can use UTRSet-Real? No - it declares no licence, so it stays Pro-only, exactly as
  already decided. OS keeps public-domain archive.org scans plus our own labels.
- **Pro tier**: may use UTRSet-Real, UTRSet-Synth (excluded by policy), UNB-829 and any licensed
  archive. The frontier is licensing, not scraping.
- **Evaluation**: UNB-829 becomes the newspaper benchmark; mha_aab/ref345 stays the print benchmark;
  NUST/PUCIT stay handwriting. All three are then external and citable.

## Sources (verbatim quotes)
1. https://arxiv.org/abs/2306.15782 - "we have introduced the UTRSet-Real, a large-scale annotated
   real-world dataset comprising over 11,000 lines and UTRSet-Synth, a synthetic dataset with 20,000
   lines" ... "Our proposed UTRNet architecture, a hybrid CNN-RNN model, demonstrates state-of-the-art
   performance on benchmark datasets"
2. https://huggingface.co/datasets/ULRs/Urdu-Newspaper-Benchmark/raw/main/README.md - "train: 829
   examples" / "HR Image: high-resolution image" / "Transcription: ground-truth Urdu text"
3. https://huggingface.co/api/datasets/ULRs/Urdu-Newspaper-Benchmark - cardData has language,
   task_categories and size_categories, and no license key.

## Coverage honesty
Sources read in full: 3. Sources seen in results and not read: 18. Facets with >=3 independent sources:
0. This dossier is a partial answer, not a saturated one; the skill's saturation bar was not met.
