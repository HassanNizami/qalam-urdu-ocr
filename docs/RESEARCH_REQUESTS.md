# Web research requests (answer these, and the plan unblocks)

Each item says what I need and why it changes a decision. Numbers are enough; links help.

## A. Permissive training data

A1. **Urdu printed-text corpora with human transcripts, licensed MIT/Apache/CC-BY/CC0.**
    Search: `site:huggingface.co urdu ocr dataset license mit`, `urdu printed text dataset CC-BY 4.0`,
    `Urdu OCR corpus commercial use dataset`. Need: name, size (lines), licence, link.
    Why: our only permissive real-text line source today is `urdu-ocr-1M` (synthetic renders).

A2. **Is `PuristanLabs1/urdu-ocr-1M` really MIT for the rendered content, and are the fonts it uses
    (Jameel Noori Nastaleeq, Alvi Nastaleeq, Noto Nastaliq) licensed for commercial rendering?**
    Search each font name + `license`, and the dataset card's licence section.
    Why: if the fonts are non-commercial, the renders themselves may not be usable commercially.

A3. **Permissive Urdu handwriting line datasets.**
    Search: `Urdu handwriting dataset CC BY`, `UNHD licence`, `PUCIT-OHUL license`,
    `MANUU Urdu handwriting IEEE DataPort license`, `Urdu handwritten lines dataset Zenodo`.
    Need: licence per dataset and whether line images + transcripts are included.
    Why: NUST-UHWR (CC BY 4.0 per the NLM catalog) is currently our only handwriting source.

A4. **Confirm NUST-UHWR's licence and split on Zenodo itself** (not a catalog page): record the
    DOI, licence, number of line images, and the official train/test split if one exists.
    Why: our handwriting claim depends on this being CC BY and on matching ViLanOCR's split.

A5. **Born-digital Urdu text with a permissive licence** (for rendering our own parallels):
    `Urdu Wikisource dump license`, `Urdu Wikipedia dump CC BY-SA`, `Urdu public domain books text`.
    Why: text alone plus our renderer gives unlimited licence-clean training pairs.

## B. Baselines we must beat (numbers, not guesses)

B1. **UTRNet-Large's CER on UTRSet-Real test and IIIT-Urdu test**, from the paper or repo.
    Why: the documents claim is measured against that number.

B2. **ViLanOCR's 1.1 CER on NUST-UHWR**: exact split, normalisation, and whether the model is
    open-weight with a permissive licence. Why: the handwriting bar and whether it belongs in the
    permissive comparison set at all.

B3. **Open-weight Urdu OCR models with permissive licences and published numbers**:
    Qaari-0.1 (Apache-2.0 base + adapter?), EasyOCR `ur`, PaddleOCR `arabic_PP-OCRv5_mobile_rec`,
    Kraken models, Tesseract `urd`. Need: licence of the weights and any CER on UTRSet-Real/IIIT/UNB.

## C. Benchmarks and protocol

C1. **IIIT-Urdu OCR test set (1,610 lines)**: licence and whether redistribution of predictions is
    allowed. Why: we can score it but must know what we may publish.

C2. **UNB (ULRs/Urdu-Newspaper-Benchmark)**: is the 829 split the only split, and what does its
    card say about evaluation/redistribution? Why: our main newspaper number must be citable.

C3. **Any Urdu OCR leaderboard or paper table** that already reports permissive-model CER on these
    three benchmarks. Why: pre-empts the reviewer's 'you omitted X' objection.

## D. If nothing permissive exists

D1. **Commercial Urdu transcription services or annotators in Pakistan** with per-line pricing;
    need a price per 1,000 lines. Why: it is the fallback for A1 and the honest cost of 10k lines.

D2. **Public-domain Urdu book scans with existing OCR text layers** (archive.org items where a
    `_djvu.txt` exists). Why: even noisy text plus alignment could bootstrap real-scan training data
    without any licence problem.
