# Paper outline — Qalam Urdu OCR

Status: outline only (2026-11-28). Every number below is measured in this repo; see the
artefact paths. Nothing here claims state of the art.

## Title
Where Urdu Newspaper OCR Fails: A Hardware-Friendly Small-Model Pipeline and an Error
Decomposition on the UNB Benchmark

## Abstract (draft)
A 47.3M-parameter CTC pipeline for Urdu newspaper OCR is evaluated on the 829-paragraph
UNB benchmark: 7.24% macro CER and 25.57% macro WER, 2x better than TrOCR and 4x better
than the published UTRNet run, behind frontier VLMs (Gemini-2.5-Pro 3.2/13.3). An error
decomposition shows 5.56 points are character errors and 1.68 points are space placement;
with reference word boundaries the same output would reach 9.6% WER, identifying word
segmentation as the dominant remaining error mass for small recognisers.

## Sections
1. Introduction: Urdu newspaper digitisation, why small self-hosted models matter.
2. Related work: UTRNet (ICDAR 2023), TrOCR, UNB (LREC 2026), LLM OCR.
3. Pipeline: segmentation, aspect-preserving preprocessing, CTC beam + character LM.
4. Experiments: UNB 829, protocol, normalisation, macro CER/WER.
5. Ablation: 11.11 -> 10.53 -> 10.45 -> 8.65 -> 7.24 (see README table).
6. Error decomposition: deletions vs substitutions; character vs space; oracle boundary
   analysis (upper bound, explicitly labelled).
7. Limitations: mined label noise ~22%, no gold line boxes, licence (BY-NC-SA), partial
   fine-tune (1000 selected steps of 12,000).
8. Conclusion and next steps: clean dev split, boundary model with word-bigram decoding,
   distillation from a larger teacher.

## Artefacts
- Results json: data/kaggle-push/ft829-out3/utrnet-829-ft.json
- Journal with per-block CER/WER: data/kaggle-push/ft829-out3/journal-829-ft.jsonl
- Oracle boundary analysis: computed from the same journal (9.6 WER upper bound).
- Code: https://github.com/HassanNizami/qalam-urdu-ocr
- Weights: https://huggingface.co/has-niz/qalam-urdu-ocr
