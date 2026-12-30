# Qalam Pro sources: F1-F4 and F10 evidence, licences, and leakage reconciliation

Status: research shard, 2026-12-06. This is evidence/source work only: **it makes no model-improvement claim** and changes no benchmark definition.

- Scope owned: F1 printed books/lineage, F2 handwriting, F3 archival sources, F4 modern newspapers, F10 licensing/leakage/adversarial evidence.
- Crawl gate: `scrape verify` exit 0, 84 pages against target 84, dataset SHA-256 `955f0d9cfd630901c276ae439b102764c0b0194e`, verified 2026-12-06T19:50:19Z; final `DONE.json` copied to `scrape-done.json`.
- Target history: an earlier draft/attestation carried a 70-page target. Seed/frontier review expanded the target to 84 before final verification; `state.db` meta and the final `DONE.json` both record 84. This review did not change the target after completion, and the 84 target is not a post-hoc reduction.
- Evidence set: 58 claims, 15 licence records, 34 unique cited URLs across 17 domains. Every quote was checked as a whitespace-normalised substring of the fetched page text. After the status audit: **0 verified, 51 single-source, 5 disputed, 2 exhausted**.
- Status audit: 42 records previously marked verified were downgraded. The 39 records in the lead audit plus F1-01, F4-03 and F10-09 lacked a genuinely independent second host domain; F4-09 and F10-11 also had their domain counts corrected. No claim met the verified bar after correction.
- Saturation was **not** reached. F4 is exhausted over the public search space but still fails the independence bar; F1-F3/F10 are partial and say so below.

## Answer

1. **Real printed-line data are small and mostly non-commercial.** UTRSet-Real has 11,161 real lines ([[F1-01]], [[F1-02]]); TrainingData advertises 24k ALTO lines but no licence ([[F1-13]]); the 120k UPTI-2.0 release is text-only synthetic ground truth, not real scans ([[F1-09]]). No fetched public real printed Urdu corpus above ~24k lines has a clean commercial licence.
2. **Book-disjoint print evaluation is reconstructable only at page level.** The Diachronic corpus exposes `BookNumber_PageNumber` for 328 books, 1800-1950, but is page-aligned and CC BY-NC-SA ([[F1-11]], [[F1-12]]); UTRSet publishes no book/edition IDs.
3. **Handwriting has three open-licensed families but only one clean writer-disjoint release.** NUST-UHWR (10,606 lines, no writer IDs), OUHD-L (2,403 lines, 311 writers, writer-disjoint), and IIIT words (1.02M words, only 8 writers) are CC BY 4.0 ([[F2-01]], [[F2-05]], [[F2-09]]). CLE has writer/page IDs but is paid/non-commercial; PUCIT is non-commercial research only ([[F2-07]], [[F2-08]]).
4. **Published handwriting error rates are far below Qalam's 40.08%/46.39%, but the units are not matched.** ET-Network reports 5.27% test CER on a combined NUST+MMU+UPTI-2.0 split (5.70% on NUST alone); a 2025 HTR paper reports 96.24%/92.05% character recognition on NUST/PUCIT, i.e. 3.76%/7.95% implied error ([[F2-04]], [[F2-11]]). The size of the gap makes a simple data-floor explanation implausible, but protocol and unit differences prevent attributing it to the model alone without a matched rerun.
5. **Archival sources are image-only or book-level.** EAP566/EAP839 hold 5,748 and 4,605 Urdu periodical archives (1805-1947; EAP839's 36 titles are predominantly 1866-1923), respect research-only access, and refuse bulk image supply ([[F3-01]], [[F3-02]], [[F3-03]]). No archival Urdu newspaper line-transcription benchmark was found ([[F3-07]]).
6. **UNB is the only public Urdu newspaper block benchmark found, but its date/era is unverified and it cannot be certified as modern or archival.** It has 829 blocks, no licence, no issue/publication dates, one train split and no independent reproduction ([[F4-01]], [[F4-03]], [[F4-05]], [[F4-06]]). No date-certified modern or archival score may be published from it.
7. **The local 350-line evaluation is not the 829-block benchmark and is not clean held-out text.** It is 350 line crops from 39 of the 829 blocks; the UNB fine-tune used 3,882 lines from 380 blocks. A post-fine-tune 829-block score is mixed on 45.8% of blocks, and 8 distinct whitespace-normalized text strings duplicate between train and eval, so eval labels must be quarantined pending a near-duplicate/image audit (local reconciliation below).
8. **Licences conflict inside single projects.** UTRSet is CC BY-NC-SA 4.0 in the repo, CC BY-NC 4.0 on the HF card, and its paper is CC BY-NC-ND 4.0 ([[F1-05]], [[F1-06]], [[F1-07]]). ViLanOCR code is MIT but its weights are CC BY-NC-ND 4.0 ([[F10-11]]). Unknown licence therefore means **no affirmative training, redistribution or commercial claim**.

## Crawl and verification gate

| field | value |
|---|---|
| state (outside repo) | `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr-research/sources-state` |
| goal | target 84 pages |
| verified pages | 84 |
| errors / robots-skipped | 22 / 8 |
| dataset SHA-256 | `955f0d9cfd630901c276ae439b102764c0b0194e` |
| verified_at | 2026-12-06T19:50:19Z |
| target history | 70-page draft expanded to 84 before final verify; `state.db` meta and `DONE.json` now agree on 84 |
| `scrape verify` | exit 0; final `DONE.json` copied to `scrape-done.json` |
| politeness | delay 1.5 s; `--no-follow` after the first over-broad frontier was discarded; no `--ignore-robots`, login, CAPTCHA/paywall/WAF bypass, proxy or Rekhta automation |

Blocked or unreadable sources are listed honestly in `coverage.json`. Rekhta (robots/timeout), Nawaiwaqt (HTTP 503), HathiTrust AUP (403/307) and Kaggle UNHD (CAPTCHA) were **not** bypassed and are not cited as evidence.

## F1 - printed books, datasets and book/edition-disjoint evaluation

**Answer.** The fetched real printed-line evidence is limited to UTRSet-Real 11,161 lines (non-commercial, no book IDs) plus TrainingData's 24k ALTO lines (no licence). Larger numbers are either synthetic text renders (UPTI-2.0) or page-level historical corpora (Diachronic, MAKHZAN). No fetched public source supplies a 100k+ real printed Urdu line corpus with a commercial licence, or a line-level corpus that publishes book/edition IDs for a locked, book-disjoint test.

| source | exact unit and size | label provenance | book/edition IDs | licence | safe role |
|---|---|---|---|---|---|
| UTRSet-Real [[F1-01]][[F1-02]] | 9,065 train + 2,096 val = 11,161 lines; 22,964-char vocab | manually annotated printed lines | none published | CC BY-NC-SA (repo) vs CC BY-NC (HF) | non-commercial train/dev; no book-disjoint claim |
| UTRSet-Synth [[F1-02]] | 20,000 synthetic lines | renderer | n/a | same ambiguous terms | excluded by project policy |
| IIITH Urdu lines [[F1-03]] | 1,610 validation lines only | corrected by UTRNet authors | none | IIIT terms not re-fetched | evaluation-only |
| UrduDoc [[F1-04]] | 478 page images, 358 train / 120 val | detection boxes | pages, not books | release only after a no-cost agreement | line-detection research, not transcription |
| jugaadcolab TrainingData [[F1-13]] | 24k lines, 1860-1940, Image-ALTO | ALTO pairs | not published as a split | **no licence file** | no affirmative training/redistribution claim |
| OpenITI arabic_print_data [[F1-14]] | ALTO by typeface; size not stated | ALTO | typeface folders | **no licence file** | no affirmative claim |
| OpenITI MAKHZAN [[F1-10]] | 6.1 GB, four languages | print + manuscript ground truth | source-level metadata not read | CC BY-NC-SA 4.0 | non-commercial only |
| Diachronic Urdu corpus [[F1-11]][[F1-12]] | 328 books, 1800-1950, ~1M words, 3.2 GB, 140k POS | page images + transcriptions | `BookNumber_PageNumber` | CC BY-NC-SA 4.0 | best book-disjoint candidate; non-commercial |
| UPTI 1.0 [[F1-08]] | >10,000 synthetic images | rendered | n/a | CC BY 4.0 field; re-deposit provenance unresolved | synthetic diagnostics only |
| UPTI 2.0 [[F1-09]] | 120,000 text-only synthetic lines; images absent | synthetic text only; image generation not in deposit | n/a | CC BY 4.0 field; re-deposit provenance unresolved | text corpus, not real-line evidence |

**Counter-evidence and falsifiers.**

- The 120k UPTI-2.0 figure cannot be used to claim a large real-line corpus: the deposit states it contains **ground truth text only** and that the rendered line images are not present ([[F1-09]]). ET-Network's description of UPTI-2.0 as images culled from web/print/books conflicts with the Zenodo scope and is marked disputed.
- UTRSet's public package is image+label only; no book/page manifest is published, so a book-disjoint split cannot be reconstructed from it. This is a structural limitation, not a missing download step.
- UTRSet's three licences conflict. The conservative reading is non-commercial, attribution, share-alike where the repo applies; the HF card omits ShareAlike. A release must choose the strictest applicable terms or obtain written clarification ([[F1-05]], [[F1-06]], [[F1-07]]).
- TrainingData is internally inconsistent: 24k lines in the headline, but also '~28K lines from 24 texts plus ~10K OpenITI lines' in the training description ([[F1-13]]). Neither figure is a licence grant.
- The local checkpoint lineage is **not** externally reconstructable. The identifier `mha_aab_e_hyaat_1913` did not resolve on archive.org during this crawl (the details page returned an Internet Archive error and the metadata endpoint returned 10 bytes), so it should not be cited as external provenance until a resolving record is produced. A checkpoint-bound manifest covering pretrain, replay, initialization, every fine-tune stage and LM corpus remains a local prerequisite, not a finding of this shard.

**Unknowns (F1).** Urdu share of MAKHZAN; per-book rights of the Diachronic source books; whether TrainingData's ALTO labels are book-disjoint; whether UTRSet-Real's 11,161 lines overlap any known Qalam training pool; the actual pretrain/replay/LM lineage of the current checkpoint.

## F2 - handwriting resources and writer/page-disjoint development

**Answer.** There are real options, but not one that simultaneously gives open commercial rights, scanned offline pages, many writers and published writer/page grouping. OUHD-L is the only fetched release with explicit writer-disjoint manifests (CC BY 4.0) but it is online pen data. CLE has writer/page IDs and 250 writers but is paid/non-commercial by default. NUST has 10,606 lines and CC BY 4.0 but no writer IDs. PUCIT has 7,309 lines, is non-commercial, and publishes train/test labels but no published writer IDs. NUST/PUCIT stay locked evaluation by project policy regardless of licence.

| source | exact size | writers / metadata | writer+page grouping | licence | role |
|---|---|---|---|---|---|
| NUST-UHWR [[F2-01]][[F2-02]][[F2-03]] | 10,606 JPEG lines, height 64 px, width 200-2,170 px | ~1,000 writers; official 8,484/1,061/1,061; **no writer IDs** | not reconstructable | CC BY 4.0 | locked evaluation |
| OUHD-L [[F2-05]][[F2-06]] | 2,403 lines, 500 Hz online strokes, 22.1 GB | 311 writers; train/val/test 1,911/239/253 = 248/31/32 writers | yes, manifests | CC BY 4.0 | development candidate; online modality |
| CLE Urdu Handwritten Lines [[F2-07]][[F10-06]] | 8,903 lines, 300 DPI, 250 writers | filename `aaaa_bbbb_cc.jpg` (writer/page/line) | yes, from filenames | academic non-commercial; commercial on request; 30,000 PKR / 250 USD | purchase required |
| PUCIT-OHUL [[F2-08]] | 7,309 lines, 78,870 words, 200 DPI | 100 writers; train/test label files; **no writer IDs published** | not from release | non-commercial research only | locked evaluation |
| IIIT-INDIC-HW-WORDS-Urdu [[F2-09]] | 1,020,630 word images, 600 DPI, 71,207/13,906/15,517 | **8 writers**; word-level | writer IDs not published | CC BY 4.0 | auxiliary pretraining only; low writer diversity |
| UOHTD [[F2-10]] | 8,000 lines, 40,000 word patches, 800 writers | claimed multi-resolution | not published | unknown | not plannable until access is shown |

**Counter-evidence and falsifiers.**

- NUST cannot support a writer-disjoint claim: the card explicitly says the deposit lacks writer identifiers ([[F2-02]]). The official 8,484/1,061/1,061 split is therefore not demonstrably writer-disjoint.
- NUST totals disagree: 10,606 images and 10,605 manifest records in Zenodo, 10,602 in the independent PLOS ONE table, with one unreferenced image `03598.jpg` ([[F2-01]], [[F2-04]]). Any exact-total claim must state which count it uses.
- IIIT's million words are only 8 writers. It is useful for glyph/word coverage, not for writer generalisation, and it is word-level ([[F2-09]]).
- CLE and PUCIT are not open: CLE charges and defaults to academic non-commercial; PUCIT says non-commercial research only ([[F2-07]], [[F2-08]]).
- OUHD-L is online stroke data, not scanned offline lines; rendered offline images are not equivalent to 300-600 DPI page scans ([[F2-05]]).
- Published results make a 40-46% data floor implausible, but they do not isolate a model cause. ET-Network reports 5.27% test CER on a combined NUST+MMU+UPTI-2.0 split, 5.70% on NUST alone ([[F2-04]]); a 2025 HTR paper reports 96.24%/92.05% character recognition on NUST/PUCIT ([[F2-11]]). Different units/normalisation and protocols prevent a direct comparison; a matched rerun is required before attributing the gap to the model.
- NUST is CC BY and PUCIT is research-only, but the project's locked-evaluation policy is stricter than the licences. That policy must be preserved: licence permission is not benchmark-role permission ([[F10-02]], [[F10-05]]).

**Unknowns (F2).** Writer IDs for NUST and PUCIT; page-level scan resolution for OUHD-L renders; CLE's commercial price/terms; whether UOHTD is downloadable; prompt overlap in IIIT word forms; writer demographics for CLE beyond age range; PUCIT writer grouping.

## F3 - archival newspapers and books

**Answer.** The British Library's EAP programmes are the strongest archival Urdu periodical/newspaper leads: 5,748 archives in EAP566 (1805-1947) and 4,605 in EAP839, including 36 titles / 3,832 issues predominantly from 1866-1923. But they are page images, research-access only, not bulk-supplied, and have no transcriptions. MAKHZAN and the Diachronic corpus provide archival book ground truth (NC-SA). No archival Urdu newspaper corpus with line-level transcriptions was found. This is the central F3 negative: archival and modern newspaper evidence cannot be conflated.

| source | exact holdings | dates | text/transcriptions | rights | usable role |
|---|---|---|---|---|---|
| EAP566 [[F3-01]][[F3-02]] | 5,748 archives | 1805-1947 | no; page images | PD-only online presentation; research access only; no bulk; commercial by permission | evaluation images at most, with manual label work |
| EAP839 [[F3-03]] | 4,605 archives; 36/40 titles; 3,832 issues | predominantly 1866-1923 | no; page images + catalogue | same EAP research terms | same |
| EAP660-1 [[F3-04]] | Nur-i-Afshan collection | 1873-1944 | no; digital images | same EAP terms | same |
| MAKHZAN [[F3-05]] | 6.1 GB, four languages | not summarized; print/manuscript | yes, ground truth | CC BY-NC-SA 4.0 | non-commercial archival experiments |
| Diachronic [[F3-06]] | 328 books, 3.2 GB | 1800-1950 | page-aligned transcriptions | CC BY-NC-SA 4.0 | book-disjoint archival development |
| TrainingData [[F1-13]] | 24k ALTO lines | 1860-1940 | ALTO pairs | none | no affirmative use |

**Counter-evidence and falsifiers.**

- EAP explicitly refuses to supply large numbers or whole collections and routes commercial reuse to the archival partner ([[F3-02]]). Without that permission, EAP cannot be a training corpus.
- EAP's public-domain filter is a rights judgement for online consultation, not a training licence ([[F3-01]]).
- MAKHZAN and Diachronic are non-commercial and do not publish per-book publisher permissions; their uploader licences are the only grant ([[F1-10]], [[F1-12]]).
- No fetched source contains archival Urdu newspaper line images with ground-truth text. EAP is image-only, and UNB publishes no date/publication metadata, so its era cannot be certified; the two cannot be conflated. A line-level archival benchmark therefore has to be built, not downloaded ([[F3-07]]).

**Unknowns (F3).** Urdu subset size of MAKHZAN; whether any EAP collection has IIIF manifests suitable for page-level alignment; whether the HathiTrust Urdu newspaper holdings have page images that can be lawfully aligned; publisher rights for Diachronic's 328 books.

## F4 - modern newspapers and temporally held-out benchmarks

**Answer.** UNB is the only public Urdu newspaper block benchmark found: 829 blocks, 9,982 sentences, 9,758 unique words, 707 MB, low+4x high resolution ([[F4-01]]). Its publication date/era is **unverified**; the release has no issue/publication/edition metadata, so it cannot serve as a certified modern or archival locked benchmark. It also has no licence, one train split, a two-pass review but no inter-annotator CER, and no independent reproduction ([[F4-02]]-[[F4-06]]). DAWN and Jang grant no reuse ([[F4-07]], [[F4-10]]). No fetched public source supplies a temporally isolated, independently labelled benchmark.

| source | exact unit and size | dates/publication | labels | licence | role |
|---|---|---|---|---|---|
| UNB [[F4-01]][[F4-02]][[F4-03]][[F4-05]] | 829 blocks / 9,982 sentences / 9,758 words / 707 MB | **none published; era unverified** | two-pass review; no IAA | **none** | research-only block benchmark; no certified modern/archival role; never train |
| UNB paper baselines [[F4-06]] | TrOCR 15.9%, Kraken 22.1%, EasyOCR 24.6%, UTRNet 30.6% CER; Gemini 13.3% WER | 2026 | authors' own split | paper only | reference numbers, not independent |
| DAWN e-paper [[F4-08]] | current issue 2026-12-06 | daily date | publisher | personal non-commercial, no derivatives | date-anchor only |
| DAWN terms [[F4-07]] | n/a | n/a | n/a | no copying/adapting/derivatives | **no training/eval use** |
| Daily Jang [[F4-10]] | homepage footer | 2026 | publisher | all rights reserved; no terms page found | no reuse |

**Counter-evidence and falsifiers.**

- `metadata.csv` has exactly three columns, `HR Image,LR Image,Transcription`; there is no date, publication, edition or page field ([[F4-05]]). A publication-and-issue-date split therefore cannot be built from the release.
- The paper's 500/329 train/test split is a one-off GPT experiment, not an official manifest ([[F4-04]]). Independent groups cannot reproduce the official split.
- Two-pass review is not two independent transcriptions: the first annotator produced the text and the second corrected it; no inter-reader CER is reported ([[F4-02]]). This fails the 'two genuinely independent readers plus adjudication' condition.
- All published UNB numbers come from the dataset authors. No third-party reproduction was found ([[F4-06]]). This is single-family evidence, not independent corroboration.
- Publisher terms deny the needed rights: DAWN forbids copying/downloading/adapting except personal non-commercial use; Jang reserves all rights ([[F4-07]], [[F4-10]]).
- **Era correction:** no fetched source establishes UNB's publication date or era. The paper calls the samples 'Urdu newspaper scans' from online archives but publishes no dates. Absence of evidence for the 1930s-40s does not establish that UNB is modern, and current-looking preview/typography is not a primary issue date. The '1930s-40s archival' label is therefore unsupported, and UNB cannot serve as a certified modern or archival locked benchmark. No current Qalam number is a certified modern or archival score.

**Rule.** No date-certified modern or archival score may be published until (a) issue date plus publication/edition are recorded, (b) a temporal split holds out whole issues/publications, (c) two independent readers transcribe and adjudicate a locked subset with inter-reader CER reported, and (d) the split is independent of every training/LM corpus. UNB can at most be a whole-set block benchmark, never a training pool, until a licence and dates exist ([[F4-09]]).

## F10 - licensing, provenance, leakage and adversarial review

**Answer.** Rights are the binding constraint, not page counts. The sources with affirmative licence fields are NUST-UHWR, OUHD-L, IIIT words, AOCP model weights and Noto Nastaliq; UPTI 1/2 carry CC BY 4.0 fields but their 2026 re-deposit chain-of-title is unresolved, so training rights are not verified. The non-commercial or unlicensed sources are UTRSet/UTRNet, MAKHZAN, Diachronic, PUCIT, CLE (default), UNB, DAWN, Jang and EAP. TrainingData and arabic_print_data have no licence at all. Code licences do not cover weights (ViLanOCR), and weight licences do not cure unlicensed training data (AOCP). NUST/PUCIT remain evaluation-only by project policy even where a dataset record says CC BY.

| source / artifact | licence | verified | commercial | redistribution | train | eval_only | SA/attribution | robots/ToS |
|---|---|---|---|---|---|---|---|---|
| UTRNet repo (data/code/weights) [[F10-01]] | CC BY-NC-SA 4.0, research only | yes | no | no | no | no | attribution + SA | public repo |
| UTRSet-Real HF card [[F1-06]] | CC BY-NC 4.0 | yes | no | no | no | no | attribution | public |
| UTRNet paper [[F1-07]] | CC BY-NC-ND 4.0 | yes | no | no | no | n/a | attribution, no derivatives | arXiv |
| NUST-UHWR [[F10-02]] | CC BY 4.0 | yes | yes | yes | licence-permitted; project policy evaluation-only | yes (project policy) | attribution | Zenodo |
| OUHD-L [[F10-03]] | CC BY 4.0 | yes | yes | yes | yes | no | attribution | Zenodo |
| IIIT words [[F10-04]] | CC BY 4.0 | yes | yes | yes | yes | no | attribution | public page |
| PUCIT-OHUL [[F10-05]] | non-commercial research only | yes | no | no | no | yes | citation | public; non-commercial |
| CLE lines [[F10-06]] | academic NC; commercial on request | yes | no | no | no | no | CLE terms | paid order |
| OpenITI MAKHZAN [[F10-07]] | CC BY-NC-SA 4.0 | yes | no | yes | no | no | attribution + SA | Zenodo |
| Diachronic corpus [[F10-08]] | CC BY-NC-SA 4.0 | yes | no | yes | no | no | attribution + SA | GitHub |
| TrainingData [[F1-13]] | none | no | no | no | no | yes | none | public repo, no terms |
| arabic_print_data [[F1-14]] | none | no | no | no | no | yes | none | public repo, no terms |
| AOCP weights [[F10-10]] | Apache-2.0 (model repo) | yes | yes | yes | yes | no | NOTICE | GitHub |
| ViLanOCR weights [[F10-11]] | CC BY-NC-ND 4.0 (weights); MIT code | yes | no | no | no | yes | attribution, no derivatives | HF + GitHub |
| UNB [[F10-09]] | none | no | no | no | no | yes | none | HF/GitHub, no terms |
| DAWN [[F10-12]] | personal NC, no derivatives | yes | no | no | no | no (no reuse grant) | written permission | public terms |
| EAP [[F10-13]] | research access; commercial by permission | yes | no | no | no | yes | attribution/permission | viewer only |
| Noto Nastaliq [[F10-15]] | SIL OFL 1.1 | yes | yes | yes | yes | no | OFL notice | GitHub |
| UPTI 1.0 / 2.0 [[F1-08]][[F1-09]] | CC BY 4.0 field | yes | unverified | unverified | **unverified (chain of title)** | evaluation/diagnostic | attribution | Zenodo re-deposit |

Notes:

- **Unknown licence = no affirmative claim.** UNB, TrainingData and arabic_print_data stay evaluation-only at most, and TrainingData/arabic_print_data have no evaluation grant either.
- **CC BY-NC-SA obligations** are attribution, non-commercial use and ShareAlike on adaptations ([[F10-14]]). Treat a model or data release derived from NC-SA material as carrying the same restrictions unless counsel says otherwise.
- **NUST/OUHd/IIIT are CC BY**, which contradicts the earlier assumption that their rights were evaluation-only. The project nevertheless keeps NUST and PUCIT evaluation-only by policy; that is a benchmark-role decision, not a licence restriction. Do not convert the CC BY field into permission to train on NUST ([[F10-02]], [[F10-05]]).
- **UPTI 1.0/2.0 chain-of-title is unresolved.** The 2026 Zenodo records are re-deposits of 2013/2018 datasets and list the original authors, but no deposit-authorisation document was read. A CC BY field is not enough to verify training or redistribution rights; keep UPTI evaluation/diagnostic only until provenance is documented ([[F1-08]], [[F1-09]]).
- **Weights vs code vs data**: ViLanOCR's MIT code does not license its NC-ND weights; AOCP's Apache-2.0 weights do not license the underlying ALTO data ([[F10-10]], [[F10-11]]).
- **Fonts**: Noto Nastaliq is OFL 1.1, but no verified licence was found for other Nastaliq fonts commonly used in Pakistan; do not assume they are redistributable ([[F10-15]]).
- **archive.org**: 'Possible copyright status: NOT_IN_COPYRIGHT' is a US-centric possible status, not a worldwide PD finding or a licence grant ([[F10-16]]). Per-item rights still need review.

## UNB reconciliation: 829 blocks vs the local 350-line evaluation

This is the required conflict. It is a **unit and subset mismatch**, not a disagreement about model quality. Rows marked local are direct file measurements, not external independent evidence.

| artifact | blocks | lines | unit of score | source |
|---|---|---|---|---|
| UNB benchmark | 829 | 9,982 sentences (paper) | paragraph/block | [[F4-01]] |
| Local 829-block run | 829 | 9,236 detected lines | macro CER over 829 blocks | `data/evals/unb829-os.journal.jsonl` (829 rows; sum of `lines` = 9,236) |
| Local line-crop pool | 419 | 4,232 | line crops | `data/unb-lines/pool.jsonl` |
| Local 350-line evaluation | 39 | 350 | macro CER over 350 lines; 8 lines have exact train-text duplicates | `data/unb-lines/eval.jsonl`, `data/unb-lines/split.json`; local audit |
| Local UNB training set | 380 | 3,882 | line crops | `data/unb-lines/train.jsonl` |
| Prior shard claim | 829 | 9,682 | stated but not reproducible | `research/urdu-ocr-sota/claims.jsonl` c04 |
| Local exact-text duplicates | n/a | 8 strings (8 eval lines) | train/eval shared text | local file audit; duplicates sit in eval blocks 0082, 0114, 0160, 0183, with zero shared image paths |

Exact local checks (2026-12-06):

- `data/unb-lines/pool.jsonl` = 4,232 lines across **419** distinct `block` IDs; eval = 350 lines across **39** blocks; train = 3,882 lines across **380** blocks; eval and train block sets are disjoint and both are subsets of the 829 journal block IDs (`unb-0001`..`unb-0829`).
- 39/829 = **4.7%** of blocks; 350/4,232 = **8.3%** of line crops; 380/829 = **45.8%** of blocks were used for UNB fine-tuning; 419/829 = **50.5%** of blocks have any line crop.
- Exact whitespace-normalised text audit: **8 distinct train/eval duplicate strings** affect 8 eval lines in 4 eval blocks (0082, 0114, 0160, 0183). Eval block 0160 shares a 5-line contiguous run with train blocks 0240 and 0332; eval 0183 shares one line with train 0030; **zero image paths are shared**. This is a near-duplicate text caveat, not proof of image duplication.
- The 829 journal sums to 9,236 detected lines, not 9,682. The prior 9,682 figure matches neither 9,236 nor 4,232 and should be withdrawn.

Consequences:

1. **350-line and 829-block numbers are not comparable.** One is macro CER over 350 line crops from 39 blocks; the other is macro CER over 829 blocks. Neither is a random subsample of the other.
2. **The 350-line evaluation is not the benchmark.** It covers 4.7% of blocks and 8.3% of the crop pool, and its blocks are not documented as a random or stratified sample.
3. **A post-UNB-fine-tune 829-block score is contaminated.** The UNB-dense/combined arms trained on 3,882 lines from 380 of the 829 blocks. Only 449 blocks are unseen; the rest were in training. Any 'UNB 24.67%' after that training is a mixed seen/unseen number, not a clean held-out result.
4. **The 350-line held-out claim is block-held-out, not book/issue-held-out.** All 39 eval blocks come from the same 829-block release as the training blocks, with no issue/publication metadata.
5. **UNB's date/era is unverified.** No fetched source publishes an issue date, and the 1930s-40s archival label is unsupported; absence of evidence for that label does not prove a modern date. UNB therefore cannot serve as a certified modern or archival locked benchmark. Both the 'archival 18.80%' UNB-dense result and the v4 24.67% UNB result are undated UNB numbers, and the project currently has **no certified archival newspaper benchmark**.
6. **Required fix before any score:** quarantine the 8 duplicated eval strings (and any image near-duplicates found by audit), then either lock all 829 blocks (no UNB training) or publish a block-disjoint split listing the 380 training blocks, and report the number of unseen blocks alongside macro CER. Never present the 350-line subset as an 829-block result or claim issue/publication temporal isolation.

## Where sources disagree

| topic | source A | source B | treatment |
|---|---|---|---|
| UTRSet licence | repo: CC BY-NC-SA 4.0 ([[F1-05]]) | HF card: CC BY-NC 4.0 ([[F1-06]]); paper: CC BY-NC-ND ([[F1-07]]) | **disputed**; assume strictest non-commercial/attribution/SA until written clarification |
| NUST total | Zenodo: 10,606 images, 10,605 manifests ([[F2-01]]) | PLOS ONE: 10,602 samples ([[F2-04]]) | **disputed**; state which count is used; withdraw exact-total claims |
| UPTI-2.0 provenance | Zenodo: synthetic, text-only, no images ([[F1-09]]) | ET-Network: images culled from web/print/books ([[F1-09]] counter) | **disputed**; treat as synthetic text, not real scans |
| UNB size/unit | 829 blocks and 9,982 sentences ([[F4-01]]) | 9,236 detected lines locally; 4,232 crops; prior 9,682 | **units differ**; never convert silently |
| UNB train/eval text | zero shared image paths (local) | 8 distinct normalized strings shared across 8 eval lines (local) | **near-duplicate caveat**; quarantine eval labels until image/near-dup audit |
| UNB date/domain | local docs: 1930s-40s archival | no fetched source publishes an issue date; current-looking preview is not a primary date | **era unverified**; remove both the archival and certified-modern labels |
| OpenITI licence wording | Zenodo: CC BY-NC-SA ([[F10-07]]) | OpenITI Terms: 'Creative Commons Attribution-Non-Commercial (CC BY-SA) 4.0' | **ambiguous**; both restrict commercial use; do not treat as plain CC BY-SA |
| TrainingData size | 24K lines headline ([[F1-13]]) | ~28K lines/24 texts + ~10K OpenITI in the same README | **internal inconsistency**; no exact total |
| Prior handwriting size | earlier dossier: NUST/OUHd ~2,403 | NUST is 10,606; 2,403 is OUHD-L ([[F2-05]]) | prior conflation; corrected here |

## What would change these answers

- A written commercial/derivative licence for UNB, EAP, CLE, DAWN or Jang.
- A dated, publication/issue-level modern Urdu benchmark with two independent transcriptions, adjudication and inter-reader CER, plus an independent reproduction.
- A public 100k+ **real** printed Urdu line corpus with book/edition IDs and a commercial or CC BY licence.
- Writer IDs and page IDs for NUST/PUCIT, or a CLE licence that covers commercial training.
- A UTRSet licence clarification resolving SA vs no-SA, and explicit permission to use it for model training.
- An independent third-party evaluation of UNB baselines and of UTRNet/UTRSet.

## Unknowns / could not verify

- HathiTrust acceptable-use/bulk policy (403/307 this round); its Urdu newspaper holdings and page-level rights.
- Rekhta terms (robots/timeout) and Nawaiwaqt terms (503); neither was bypassed or used as evidence.
- Wikimedia Commons licensing page (fetch failed twice), so no Commons claim is made.
- CLE commercial price/terms; UOHTD availability; PUCIT writer IDs/split; NUST writer IDs.
- Urdu subset size of MAKHZAN; Diachronic per-book publisher rights; UTRSet-Real book/page provenance.
- Whether UPTI 1.0/2.0 2026 Zenodo re-deposits were authorised by the original authors; they list the original authors, but no chain-of-title document was read.
- The `mha_aab_e_hyaat_1913` identifier did not resolve; no external provenance claim is made.
- The archive.org terms page is JavaScript-only; the per-item rights field was not re-read this round.

## Consequences for leakage-safe Pro experiments

1. **Do not train on UNB while evaluating the 829 blocks.** If UNB training is required, exclude all 380 training blocks from evaluation and report only the 449 unseen blocks; better, lock all 829 and train on other data.
2. **Stop assigning UNB a publication era.** Its date is unverified; it cannot be certified as modern or archival. There is no certified archival newspaper benchmark; any archival claim must wait for a labelled archival set (EAP/MAKHZAN/Diachronic are candidate image sources, not benchmarks).
3. **Use the Diachronic book IDs, not random page splits, for print book-disjoint development.** It is NC-SA, so it cannot enter a commercial/OS pool ([[F1-12]]).
4. **Use OUHD-L writer-disjoint manifests for handwriting development**, while treating it as an online-modality proxy; keep NUST/PUCIT locked and never train on them ([[F2-06]], [[F10-02]], [[F10-05]]).
5. **CLE is the only fetched 250-writer offline set with writer+page IDs**, but it is paid and non-commercial by default; no commercial training until a written licence exists ([[F2-07]], [[F10-06]]).
6. **Keep OS/permissive and Pro/non-commercial tracks separate.** CC BY-NC-SA/NC sources (UTRSet, MAKHZAN, Diachronic, CLE-default, UNB, EAP) cannot support an OS release; NUST/OUHd/IIIT are CC BY but NUST/PUCIT remain locked evaluation by policy.
7. **Treat code/weights/data licences separately** for ViLanOCR (MIT code, NC-ND weights) and AOCP (Apache-2.0 weights, unlicensed data) ([[F10-10]], [[F10-11]]).
8. **No model-improvement or SOTA claim follows from this shard.** These are source, rights and leakage findings; the only safe release statement is what the evidence above supports.

## Coverage and saturation

| facet | claims | independent domains | source families | counter-evidence rounds | saturation |
|---|---|---|---|---|---|
| F1 printed | 14 | 6 | 4 | 2 | partial (0 verified / 12 single / 2 disputed) |
| F2 handwriting | 11 | 8 | 5 | 2 | partial (0 verified / 10 single / 1 disputed) |
| F3 archival | 7 | 3 | 4 | 2 | partial (0 verified / 6 single / 1 exhausted) |
| F4 modern | 10 | 5 | 3 | 2 | **exhausted** (public search space; evidence bar still unmet; 0 verified / 9 single / 1 exhausted) |
| F10 licensing | 16 | 11 | 9 | 2 | partial (0 verified / 14 single / 2 disputed) |

All facets clear the >=3 independent sources / >=2 domains floor **at facet level**, but after the status audit no record reaches `verified`: the multi-domain records are either disputed (F2-01) or exhausted (F3-07), and the remaining primary facts are single-source. This is not saturation. F4 remains exhausted over the public search space but fails the independence and date-certification bars. The last two fetch rounds added new domains (`pmc.ncbi.nlm.nih.gov`, `openiti.org`, `www.jang.com.pk`) and new falsifiers (NUST count conflict, UPTI-2.0 text-only, UNB date columns absent), so saturation cannot be claimed (see `coverage.json`).

## Sources (verbatim short quotes)

1. UTRSet-Real size: https://arxiv.org/html/2306.15782v3 - "we have introduced the UTRSet-Real, a large-scale annotated real-world dataset comprising over 11,000 lines" [[F1-01]]
2. UTRSet split: https://arxiv.org/html/2306.15782v3 - "UTRSet-Real  | 9,065  | 2,096  | 22,964  | Real" [[F1-02]]
3. UTRNet repo licence: https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition - "for Noncommercial (academic & research) purposes only" [[F1-05]]
4. UTRSet HF licence: https://huggingface.co/datasets/abdur75648/UTRSet-Real/raw/main/README.md - "license: cc-by-nc-4.0" [[F1-06]]
5. NUST size: https://zenodo.org/records/21674269 - "The uploaded archive contains 10,606 grayscale JPEG images" [[F2-01]]
6. NUST no writer IDs: same - "The deposited files do not include writer identifiers" [[F2-02]]
7. OUHD-L: https://doi.org/10.5281/zenodo.20642161 - "It contains 2,403 handwritten text lines from 311 writers" [[F2-05]]
8. CLE: https://cle.org.pk/clestore/cle_urdu_hardwritten_image_dataset.htm - "8,903 distinct images, all of which were penned by 250 individuals" [[F2-07]]
9. PUCIT: http://faculty.pucit.edu.pk/nazarkhan/work/urdu_ohtr/pucit_ohul_dataset.html - "This dataset can be used for non-commercial research purpose only." [[F2-08]]
10. IIIT: https://ilocr.iiit.ac.in/dataset/24/ - "This dataset consists of 1,020,630 word images" [[F2-09]]
11. EAP566: https://eap.bl.uk/project/EAP566 - "Only periodical issues which are in the public domain will be presented for consultation via the internet." [[F3-01]]
12. EAP reuse: https://eap.bl.uk/reuse-collections-and-takedown-policy - "Requests to use any images or recordings for commercial, non-academic purposes must be referred back to the EAP project holder or archival partner" [[F3-02]]
13. UNB size: https://arxiv.org/html/2505.13943 - "829 paragraph images with a total of 9,982 sentences" [[F4-01]]
14. UNB metadata: https://huggingface.co/datasets/ULRs/Urdu-Newspaper-Benchmark/raw/main/metadata.csv - "HR Image,LR Image,Transcription" [[F4-05]]
15. DAWN terms: https://www.dawn.com/terms/ - "You shall not adapt, alter or create a derivative work from any content of this website except for your own personal, non-commercial use." [[F4-07]]
16. ViLanOCR: https://huggingface.co/musadac/ViLanOCR - "License: cc-by-nc-nd-4.0" [[F10-11]]
17. CC BY-NC-SA: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode - "NonCommercial means not primarily intended for or directed towards commercial advantage or monetary compensation." [[F10-14]]
18. Noto: https://github.com/notofonts/nastaliq - "This Font Software is licensed under the SIL Open Font License, Version 1.1." [[F10-15]]

_No copyrighted book, newspaper or dataset body is retained here; only short quotations needed to verify the claims._