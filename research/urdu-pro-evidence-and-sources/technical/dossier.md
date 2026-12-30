# F5-F9 technical research: geometry, decoding, fine-tuning, segmentation, deployment

Status: technical shard research, 2026-12-06; round-2 review/correction applied 2026-12-06. Owner: DeepSeek
V4.1 Flash worker. Release/state/code integration belongs to Kimi.
Evidence lives in `claims.jsonl` (36 records, 34 with a verbatim quote, all 53 quotes machine-verified as
exact substrings of the fetched crawl text). This dossier's source evidence comes ONLY from claims in that file;
the small number of Qalam-local diagnostics are explicitly labelled as local, unit-mismatched and
selection/training-contaminated, and are never presented as web evidence or as Qalam improvement claims. Nothing
here is a Qalam improvement claim: every cited source number was measured by another team on another benchmark.

## 0. Evidence gate, read this first

| item | value |
| --- | --- |
| crawl pages (unique, navigation pages removed) | 93 |
| distinct hosts | 20 |
| crawl target / verify exit | 90 / **0** |
| dataset SHA | `9bb3b675594f28b011e2e3db249782211790bd07` |
| verified_at | 2026-12-06T19:52:39Z |
| errors | 15 |
| attestation | `scrape-done.json` (byte-identical to the crawl-state DONE.json) |
| crawl state (outside repo) | `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr-research/technical-state` |
| claims | 36 (0 `verified`, 34 `single-source`, 2 `exhausted`, 0 `disputed`) |

**Saturation was NOT reached, and this dossier does not claim it.** Round 3 added a controlled decoder-ablation
study and round 5 added a production CTC+LM decoder with a confidence gate; both brought new source families and
new falsifiers. The review/correction round added no new source. What is genuinely absent is not more of the same
evidence but a different *kind* of evidence: no public study measures a Nastaliq line recogniser's CER with (a)
matched geometry/preprocessing ablations at a fixed checkpoint, (b) a per-line paired bootstrap, and (c) an
independent-source-retention set. That gap is reported as an unknown, not filled with proxy numbers.

**Attestation history.** The crawl originally fetched 102 pages, including 11 polluted arXiv navigation pages
(contact/search/audio/prevnext/list) produced by round-1 following. Those 11 pages were deleted, leaving 93
non-navigation pages; the success target was then fixed at 90 rather than leaving the inflated 102 target in
place. An earlier verify at 18:58:40Z and the final verify at 19:52:39Z both reported 93 pages. The final copied
attestation is the later DONE. The page-count gate is necessary but is not research saturation.

Two records are `exhausted` on purpose. `F7-c02` (a DAS 2020 freeze-vs-full fine-tuning study) is on a host
that failed DNS resolution twice; nothing from it is asserted. `F7-c01` (MAESTRO) only ever yielded a
bibliographic record, so it carries no verbatim quote and is not used for any recommendation.

### Dirty-worktree and scope compliance

- Only these files were created: `technical/claims.jsonl`, `technical/dossier.md`, `technical/coverage.json`,
  `technical/scrape-done.json`, `technical/seeds.txt`.
- The SQLite DB, extracted page text and all PDF working copies live outside the repository.
- No commit, no upload, no Kaggle job, no training launch. Legacy Haiku handoff was not used.

## 1. Answer in eight lines

1. **No facet has a clean, transferable, controlled result.** F6 has the strongest *evidence base* (nine claims,
   including two peer-reviewed controlled studies plus a benchmark paper and production decoder code), but every
   F6 claim is single-source and the controlled studies measure Arabic handwriting or printed words, not Urdu
   Nastaliq. That controlled non-Urdu evidence supports a **testable
   hypothesis** - decoder/LM choice may matter - not a Qalam recipe. It does not establish that language modelling
   is the dominant lever, and no Qalam decoder effect has been measured.
2. **F5**: the public record supports 32px being LOW for Nastaliq, but no matched ablation exists. The only
   Arabic-script preprocessing ablation found shows binarisation/denoise/CLAHE *hurt* and only sharpening helped.
3. **No independent web evidence gives a Qalam UNB score.** LREC-26 publishes stock UTRNet at CER 0.306 / WER
   0.602 on its 829 paragraph images under its own normalization; that is second-weakest of its five baselines,
   not the weakest. Qalam's retained local numbers are explicitly **local, unit-mismatched and
   selection/training-contaminated diagnostics**: full 829-block UNB newspaper OS about 85% macro CER; UNB-dense
   18.80% on the separate 350-line/39-block block-held-out subset; failed v4 all-829 mixed seen/unseen block
   diagnostic 24.67%; ref400 in-sample retention 51.76% vs OS 18.18%. They cannot be compared with LREC-26. The
   full 829 is not locked after 380 blocks entered training; the 350-line subset participated in checkpoint
   selection and has 8 exact normalized train/eval duplicate text strings pending image/near-duplicate audit.
4. **F7** is the weakest facet for a positive recipe: the strongest recent controlled result says parameter-efficient
   tuning does *not* beat full fine-tuning in text recognition, and the replay-dose literature is contradictory.
   No OCR study was found that measures source-domain retention while adapting to a new print domain. Every F7
   claim is single-source.
5. **F8**: in-domain block-detection mAP@50 is high (about 0.97), but the paper reports no error attribution;
   reading order is a *documented failure mode*, not a measured dominant one. No Urdu line-level P/R/F1 baseline
   was found, and the tools' docs scope their default segmenter to *undegraded* surfaces, excluding archival scans.
6. **F9**: int8 quantisation is not free - 11.5 points lost under full-ops INT8, recovered only by per-op
   exclusions or QAT; and device/PC int8 kernels can agree on aggregate accuracy while 16-25% of lines flip.
7. The single highest-value next move is **zero-training diagnostics on val-select**: a 2x2 geometry x decoder
   factorial and a confidence-gated beam on retained artifacts. These are val-select diagnostics only; a new,
   genuinely untouched test is required before any locked-test certification.
8. Nothing here justifies a training launch. F7 in particular gives a *retention requirement*, not a recipe.

## 2. Method and source classes

- Tooling: local crawl4ai/Chromium via `~/.agents/skills/scrape/scripts/scrape`, robots-respecting, `--delay`
  1.2-1.5 s, `--no-follow` after round 1 (round 1 auto-followed into arxiv navigation pages, which were deleted
  and are excluded from the 93).
- PDFs that the headless browser cannot parse were fetched with a small polite `curl` (>=1.2 s delay) and their
  extracted text inserted with `scrape put`, so every claim URL exists in the crawl dataset.
- Source classes actually used: 5 peer-reviewed papers (LREC-26, IJDAR, EURASIP JIVP, J. King Saud, Applied
  Sciences), 4 PubMed Central originals, 43 arXiv/ar5iv papers and HTML versions, 2 official tool docs
  (OCR-D spec, Kraken), 1 official framework issue report (PaddlePaddle), 1 upstream PR, 2 open-access
  conference PDFs (WACV workshop, Interspeech), 2 Hugging Face measurement cards, 2 source files
  (indecis-ocr `beam.go`, UTRNet repo README), 1 dataset paper (UTRNet/UTRSet/UrduDoc).
- Language coverage: English + Urdu/Arabic-script and Latin-script OCR literature. No Urdu-language scholarly
  source (e.g. Pakistani university theses) was systematically harvested; one NUST FYP PDF was retrieved but is
  not cited because its split methodology could not be established from its text.

## 3. Per-facet findings

### F5 - Geometry, preprocessing, and failure attribution

**What the evidence supports**

- UTRNet's design rationale is feature-map resolution, not input height: the paper says standard CNN backbones
  produce a "low resolution representation" that "lacks low-level feature information, such as the dots (called
  'Nuqta')" (F5-c01). Qalam already runs HRNet, so this rationale is already satisfied - it is not an argument
  to raise the 32px input.
- Two distinct Urdu Nastaliq recognisers normalise line height well above 32px: 46px (MDLSTM, aspect ratio
  locked; F5-c03) and 64px x 1600px (EfficientNet+Transformer handwriting; F5-c03). Both papers are PMC-hosted,
  so they are two sources in one domain, not independent-domain corroboration.
- Width is the safer axis in the only controlled evidence found: a cross-encoder study found CTC recognisers
  **insensitive to image width** while Transformer decoders degrade past ~2x the trained max width (F5-c02).
  Qalam is CTC, which makes the fixed 800px right-pad a lower-risk hypothesis than height, but this has not been
  measured on Nastaliq; height remains the untested risk.
- Preprocessing is not free accuracy: on Arabic-script manuscript lines, binarisation (70.4 -> 72.8), denoise
  (72.4) and CLAHE contrast (71.3) all degraded CER, and only sharpening helped (67.2); the authors attribute
  this to destroyed dot/diacritic/thin-stroke cues (F5-c04).
- Diacritics are a scoring problem as much as a recognition problem: retained-diacritic CER is +16.3 points for
  Qwen and +16.9 for Fanar-2, while Tesseract's flat +0.4 is because it rarely emits tashkeel at all (F5-c05).

**Counter-evidence and gaps**

- F5-c01 is confounded: UTRNet's ablation swaps backbone families, so it does not isolate pixels from features.
- F5-c04 was measured on a VLM, and the same paper notes sharpening did not help Tesseract - so the
  preprocessing direction is *model-class specific* and must be measured on Qalam's CTC model, not assumed.
- No matched 32-vs-46-vs-64px ablation on any fixed Urdu CTC checkpoint exists in the record found.

**What this does to Qalam's geometry question**: treat 32x800 as unproven and 32px as low-end precedent. The
cheapest discriminating test is a 3x1 height sweep at the retained checkpoint with everything else frozen.

### F6 - CTC decoding, LM, confidence, metrics (strongest evidence base, not a transferable result)

**What the evidence supports**

- **A controlled non-Urdu result supports a hypothesis, not a Qalam claim.** A 2026 controlled Arabic-handwriting
  study held encoder, training protocol and setup constant and varied only the decoder across five
  configurations; CTC + a character n-gram LM won on both benchmarks (CER 7.76% KHATT, 11.67% Muharaf), beating
  attention, two CTC-attention hybrids and CTC greedy, with no extra neural parameters (F6-c09). The same paper
  says "decoder design alone offers limited gains" and that dot-related confusions persist. This is a **testable
  hypothesis** that a character LM might help Nastaliq print; it is not evidence that LM is the dominant lever for
  Qalam, and no matched Qalam control exists.
- **Beam width is a weak knob in that study; alpha is more sensitive.** CTC total variation across the beam sweep
  was only 0.13 (KHATT) and 0.27 (Muharaf) CER points; all systems gained from K=1 to K=3 and K=5 added little.
  The LM interpolation weight alpha had the largest sensitivity and both corpora selected alpha*=0.5 (F6-c10).
  Qalam's local alpha 0.2 / beta 0.0 / beam 25 is a reason to *test* alpha first, not evidence that the local
  setting is mistuned: the source is Arabic handwriting with a different LM.
- A decoding-aware printed-Arabic study states LM-guided decoding gives "substantial improvements over greedy
  decoding" while Unicode-preserved scoring introduces "systematic orthographic inflation driven by deterministic
  diacritic mismatch" (F6-c11).
- Metric discipline from the same study: all decoder hyperparameters were fixed on a held-out *synthetic
  validation* subset and "never tuned on APTI" (F6-c12). Locally, the full 829-block UNB run is not a locked test
  (380 blocks entered training), and the 350-line subset participated in checkpoint selection and contains 8 exact
  normalized train/eval duplicate text strings pending image/near-duplicate audit; no local score is independent
  evidence.
- Blank handling is standard CTC: multiple frames map to one character, blank marks a transition to an identical
  character, baseline beam width typically 30, weights optimised on a development set (F6-c08).
- A production decoder (indecis-ocr) gates beam on greedy confidence: "a line whose greedy reading is at least this
  sure is kept as is (0.9): the search costs time and only helps where the recognizer hesitates", defaults
  Alpha 0.2 / Beta 1.0 / Beam 4 / Top 3 / Gate 0.9 (F6-c13).

**Counter-evidence, and where this contradicts the plan**

- **Beam/LM gains are not universal.** The controlled Arabic study itself finds decoder design alone gives limited
  gains and that its LM gain may reflect writer/topic coverage (F6-c09 counter). The historical-newspaper
  benchmark deliberately uses greedy decoding for all CTC arms because beam+LM "would complicate comparison
  across paradigms" (F9-c04). The production decoder's confidence gate means its output can be a hybrid of greedy
  and beam, not a clean decoder comparison (F6-c13 counter).
- **The source's own prose contradicts its Table 3.** LREC-26 says "all models exhibit significant performance
  degradation", but UTRNet *improves* from Naskh CER 0.741 to UNB 0.306 while EasyOCR, Kraken and TrOCR degrade. The
  paper also says all models do better on Naskh than Nastaliq, but UTRNet is better on Nastaliq (0.638) than Naskh
  (0.741). Report the source wording versus its table; do not use the blanket sentence as a domain-shift result
  (F6-c07).
- **No Urdu/Nastaliq paired decoder result exists.** F6-c10's alpha* and F6-c09's LM win are Arabic handwriting;
  F6-c11/c12 are Arabic printed words. A Qalam LM arm must be evaluated for absolute regression on val-select,
  then read once on a genuinely untouched test, not tuned on the reported journal.
- **Local decoder/geometry numbers are diagnostics, not evidence.** The full 829-block journal, the 350-line
  block-held-out subset and ref400 in-sample retention are all contaminated or unit-mismatched as locked tests
  (brief facts; see section 8).

**Comparability caveats you must state whenever these numbers travel**

| source | metric | unit | normalisation |
| --- | --- | --- | --- |
| LREC-26 (F6-c05) | CER/WER | **block/word-crop**, 829 UNB blocks | its own; not Qalam macro-per-block |
| J. King Saud (F6-c09/c10) | CER/WER | **line**, handwriting | per-corpus normalisation protocol |
| MDPI (F6-c11/c12) | CER | **word**, printed Arabic | Unicode-preserved vs stripped, reported separately |
| Applied Sciences / OCR-D (F6-c08) | definitions | character/word edit distance | OCR-D defines CER as edit distance / GT length |

None of these is Qalam's per-line edit distance macro-averaged over blocks, and none of the local Qalam
diagnostics is a substitute. A 'CER' from any of them may not be subtracted from Qalam's number or added to it.

### F7 - Fine-tuning, replay, freezing, retention (the facet that blocks a launch)

**What the evidence supports**

- Catastrophic forgetting in OCR is treated as a measured, named problem: MAESTRO reports OCR systems "suffer
  from catastrophic forgetting when adapting to new document types" and claims -73% forgetting vs standard
  fine-tuning (F7-c01, abstract-level only).
- The forgetting symptom Qalam fears is documented verbatim by practitioners on the reference fine-tuning repo:
  "my finetuned model stops recognizing the old data the pretrained model recognizes", with feature-extraction
  freezing as the proposed but unvalidated remedy (F7-c07, low confidence, anecdotal).
- Real Urdu evidence for mixture rather than dose: single-domain NUST-UHWR fine-tuning "was slightly overfit",
  while a NUST+MMU-OCR-21+UPTI-2.0 mixture improved test CER 5.70 -> 5.27, though its validation CER actually
  worsened 5.11 -> 5.14 (F7-c06).
- Continual-pretraining evidence that the *ratio* is not the only lever: an 'on-demand replay' schedule matched a
  32% fixed-replay baseline's retention at equal adaptation, cut validation-loss forgetting 43% vs 10% fixed
  replay, and showed model merging buys adaptation only at much higher forgetting (F7-c03).

**Counter-evidence (the strongest part of this facet)**

- **PEFT is not a shortcut.** A peer-reviewed replication found LoRA/DoRA on TrOCR does *not* outperform full
  fine-tuning, contrary to a prior claim, and is not substantially faster; only at rank 256 did it reach parity,
  and plain 90%-data fine-tuning beat both PEFT methods on runtime and CER (F7-c05).
- **Replay dose advice is contradictory.** One study: 5-10% replay suffices, >10% gives no benefit and even costs
  task data, and training past ~1e8.5 tokens slightly *reduced* retention (F7-c04). Another reports monotone
  improvement from 0% to 25% to 50% replay. This is exactly why repeating a dose-only newspaper arm is not
  evidence-driven.
- Nothing found measures *source-domain CER retention* during OCR domain adaptation with a paired bootstrap.

**Consequence**: F7 yields a **requirement list** (retention set, freezing/PEFT arm, mixture schedule, val-select
only), not a recipe. A dose-only v5 would be contradicted by both F7-c04 and F7-c05.

### F8 - Page-to-line segmentation and document structure

**What the evidence supports**

- Nastaliq breaks Naskh segmentation by construction: "existing methods used for Naskh would not work for
  Nastalique", because of "compactness, cursiveness, higher context sensitivity and diagonality" and letters
  "horizontally overlapping each other"; hence most Nastalique work was non-segmentation (F8-c01, IJDAR).
- In-domain block detection reports high scores: YOLOv11x article/column precision 0.963/0.970, recall
  0.971/0.997, mAP@50 0.975/0.975, mAP@50:95 0.866/0.854 on Urdu newspaper scans (F8-c03). These are detection
  metrics, not line-level segmentation or end-to-end OCR.
- **Reading order is a documented failure mode, not a measured dominant one.** Without column segmentation,
  readers "extract text across columns non-sequentially, resulting in jumbled and incoher- ent output" (F8-c03).
  The paper reports no quantitative attribution among detection, reading order and recognition.
- The paper places super-resolution before column segmentation because sharper edges "improves the accuracy
  col- umn segmentation" (F8-c06), and mAP@50 rose 0.928 -> 0.975, but there is no factorial ablation isolating
  resolution from segmentation. This is the authors' design rationale, not a measured causal coupling.
- Segmentation quality is model-bound, and the popular default is scoped to clean surfaces: Kraken's docs say the
  default model "works reasonably well on printed and handwritten material on undegraded ... paper or parchment"
  (F8-c05), and that "the primary determinant of segmentation quality is the segmentation model employed".
- Evaluation vocabulary is available: Kraken's `ketos segtest` reports per-class pixel accuracy/IoU and baseline
  detection precision/recall/F1, and its docs describe a trainable baseline/region segmenter (F8-c02). It is not a
  measured Urdu result.
- Historical context: ligature systems reported 92% recognition on 6,000+ synthetic UPTI queries, and a
  Tesseract-based system reported 86.15% end-to-end ligature accuracy on 224 documents (F8-c07). Synthetic subunit
  accuracy is no proxy for line CER.

**Counter-evidence and gaps**

- UrduDoc detection numbers (ContourNet h-mean 86.99 best) come with the authors' own admission that detection
  "was not the primary focus" and was not thoroughly examined (F8-c04); the dataset is licence-on-request.
- IJDAR body text is paywalled; its 97.11%/87.44% figures are abstract-level and are *main-body* accuracy, not
  line CER (F8-c01 counter-note).
- **No Urdu line-baseline P/R/F1 figure was found**, and no study quantitatively attributes Urdu end-to-end error
  between segmentation, reading order and recognition. F8-c03's reading-order statement is qualitative.

### F9 - Deployment, efficiency, reproducible controls

**What the evidence supports**

- Quantisation is a real accuracy risk with an operational fix: full-ops INT8 cost 11.52 accuracy points for 2.38x
  speed (86.91 -> 75.39), while excluding single/double conv2d from quantisation retained 86.23 (-0.68) at 2.15x
  (F9-c02); a second bundle found conv/CTC models lose only "about 1 to 4 points" under int8 while LSTM models
  lost 26-48 (F9-c05), and QAT recovered +1.6 to +4.9 exact-line points over PTQ (F9-c05).
- Cross-platform int8 drift is measurable: device and PC agreed within 1.7 points on aggregate exact-line
  accuracy, yet "16 to 25% of the decoded lines differ ... because the device's int8 kernels round differently"
  (F9-c06).
- Serving-geometry inconsistencies are real in shipped OCR: a PaddleOCR PR fixed SVTR "inconsistent performance
  when inferring SVTR ONNX" by resizing "based on the input aspect ratio" plus padding (F9-c03).
- Accuracy cannot be inferred from latency or parameter count: in a 2026 newspaper benchmark a CTC model and a
  Transformer landed at CER 2.18 vs 1.85 with 7.74 ms vs 6.19 ms and 543 MB vs 1379 MB inference memory; the
  authors deliberately used greedy decoding for all CTC arms because beam+LM "would complicate comparison
  across paradigms" (F9-c04).
- A zero-training-adjacent lever exists: label-free test-time self-training on a single unlabeled multi-line
  image gave up to 8% absolute CER improvement, and consistent gains of 0.3-8.8 points on a low-resource-script
  dataset across every corruption (F9-c07) - but it mutates the model and reports per-corruption regressions.
- The Urdu newspaper pipeline with the lowest UNB WER in its own comparison is compute-limited by its own
  admission: "significant computational overhead (multiple YOLOv11x models, SwinIR training, and LLM inference),
  which may challenge deployment in resource- constrained environments" (F9-c08). It is the same paper as the
  ACL version, not an independent system.

**Counter-evidence**

- All F9 accuracy/latency evidence comes from non-Urdu models (Japanese manga, Turkish, Paddle detection+recog,
  Latin newspapers). None of it is a Qalam measurement; F9-c06 in particular warns that an aggregate-only audit
  would have missed a quarter of the lines changing.

## 4. Cross-facet contradictions to keep visible

1. **No independent web Qalam score exists.** LREC-26's stock UTRNet CER 0.306 is block-level, stock-weight and
   computed under its own normalization. It is not a Qalam number and cannot be compared with Qalam's local
   diagnostics (full 829-block OS about 85%; 350-line/39-block subset 18.80%; v4 all-829 mixed 24.67%; ref400
   in-sample 51.76% vs OS 18.18%). Those are local, unit-mismatched and contaminated; the 829 run is not locked
   after 380 training blocks, and the 350-line subset was checkpoint-selected and has 8 exact normalized duplicate
   text strings pending audit. No causal explanation of any difference is measured.
2. **Beam search direction is not established for Urdu.** One controlled Arabic-handwriting study finds low
   beam-width sensitivity and more sensitivity to LM weight alpha (F6-c10); printed Arabic reports LM-guided
   gains over greedy (F6-c11); a historical-newspaper benchmark decodes all CTC arms greedily for comparability
   (F9-c04). None is Nastaliq, and none is a Qalam test.
3. **LM fusion has no universal sign**: it wins across two Arabic-handwriting corpora in one controlled study
   (F6-c09), but that study says decoder design alone gives limited gains and its gain may reflect writer/topic
   coverage. No Qalam or Nastaliq paired measurement exists.
4. **Replay dose**: 5-10% enough (F7-c04) vs monotone to 50% (counter-cited in F7-c04).
5. **Preprocessing**: helps in principle, hurts in measurement for Arabic-script cues (F5-c04).
6. **Resolution/segmentation causal order**: argued and plausible, never isolated by a factorial (F8-c06).
7. **LREC-26 internal inconsistency (fine-tuning)**: abstract says GPT-4o fine-tuning gives a "6.13% absolute
   WER improvement" while Section 4.4 reports 0.330 -> 0.269 as a "6.13% relative improvement". The numbers are
   usable; the wording is not (F6-c06 counter).
8. **LREC-26 internal inconsistency (UTRNet direction)**: the prose says "all models exhibit significant
   performance degradation" on UNB, but Table 3 shows UTRNet improving 0.741 -> 0.306 while EasyOCR, Kraken and
   TrOCR degrade. Both the source sentence and the table are retained (F6-c07).

## 5. What would change these answers

- A paired Urdu Nastaliq ablation at a fixed checkpoint on the SAME locked test, reporting per-line CER with
  bootstrap CIs. This does not exist publicly; it would supersede F5-c02/c03 and F6-c10 for Qalam immediately.
- Any published Nastaliq-specific alpha/beta/beam sweep. Today F6-c10's alpha* = 0.5 is Arabic handwriting.
- A retention-measured OCR domain-adaptation study (same model, source CER before/after, paired test).
- A line-level Urdu segmentation benchmark with baselines, or UrduDoc opening without a licence request.
- Evidence that a Qalam-class CTC model (not a transformer) reproduces the F5-c02 width-insensitivity at
  Nastaliq line heights.

## 6. Blocked or unreadable sources (reported, not bypassed)

| url | why | how handled |
| --- | --- | --- |
| `cvit.iiit.ac.in/.../AdaptingOCR_Deepayan_DAS2020_final.pdf` | DNS `ERR_NAME_NOT_RESOLVED` x2 | recorded `exhausted` (F7-c02), no claim |
| `dfki.de/.../2448_publ-INMIC06.pdf` | HTTP 403 to curl and crawler | not bypassed; layout work not cited |
| `dl.acm.org/doi/fullHtml/10.1145/3476887.3476888` | HTTP 307 loop | OCR-D spec used instead for CER/WER |
| `link.springer.com/.../tables/10` | JS client challenge (WAF) | **not bypassed**; only prose-summary values used (F6-c10) |
| `link.springer.com/.../s10032-015-0250-2` | paywall | abstract-level citation only (F8-c01) |
| `doi.org/10.1109/icpics66386.2025.11347239` | DOI landing page not rendered | abstract-level only (F7-c01) |
| `eprints.lancs.ac.uk/id/eprint/150454/` | navigation timeout | not cited |

No login, no CAPTCHA solving, no paywall or WAF circumvention, no paid proxy, `--ignore-robots` never used.

## 7. Ranked hypotheses (all zero-training unless labelled)

Each row is a *hypothesis with a kill criterion*, not a Qalam result. Every arm inherits the mandatory
experiment contract in section 8. **No arm may treat the local full 829-block UNB run (380 blocks in training),
the 350-line/39-block subset (participated in checkpoint selection; 8 exact normalized duplicate text strings
pending audit) or ref400 in-sample retention as a locked test.** They are diagnostics. All selection is on a
disjoint val-select; a new, genuinely untouched test is read once for certification.

| rank | id | hypothesis | evidence behind it | kill criterion (after val-select) | cost |
| --- | --- | --- | --- | --- | --- |
| 1 | Z1 | **Confidence-gated decoding**: run greedy for high-confidence lines and beam+LM only where greedy hesitates; log which policy produced each line. | F6-c13 (production gate at 0.9), F6-c10 (beam width low-sensitivity), F9-c04 (comparability hazard) | paired per-line 95% LB < 3 CER points on locked test, or the gate changes <10% of lines (then the hybrid is not a meaningful arm) | CPU-only, same checkpoint |
| 2 | Z2 | **Alpha/beta re-sweep at fixed beam**: Qalam's local alpha 0.2 is below the alpha* 0.5 selected in two Arabic-handwriting corpora; this is a reason to test, not evidence of mistuning. | F6-c10, F6-c09 | val-select winner fails to beat the frozen baseline by >=3 points paired 95% LB on locked test | CPU-only |
| 3 | Z3 | **Greedy/beam/LM parity audit**: on retained artifacts, measure greedy vs beam(25) vs beam(25)+LM per line, and check Nastaliq-specific LM failures. | F6-c09 (LM gain is Arabic handwriting), F9-c04 (greedy for comparability), F6-c13 (hybrid policy) | if LM regresses on any domain, LM stays opt-in; no locked-test certification without a new untouched set | CPU-only |
| 4 | Z4 | **Height factorial** 32/46/64 px at fixed width policy, decoder greedy, same checkpoint. | F5-c03 (46/64 precedent), F5-c02 (width ok) | <3 points paired 95% LB on locked test, or a retention/domain regression | GPU-hours, inference only |
| 5 | Z5 | **Preprocessing factorial** (none / deskew / sharpen / binarise) on the same crops. | F5-c04 (binarise/denoise hurt, sharpen helped) | <3 points paired 95% LB on locked test | CPU-only |
| 6 | Z6 | **Normalisation-stripped vs Unicode-preserved CER reported side by side** for every arm, diacritics treated as a first-class diagnostic. | F6-c11, F5-c05 | the two metrics must not be swapped into the frozen release metric | reporting only |
| 7 | Z7 | **Segmentation vs recognition attribution**: score line boxes (baseline P/R/F1) separately from line text (CER) on the same pages. | F8-c02, F8-c03, F8-c05 | if box errors explain most of the block delta, no recogniser change is justified; this is an attribution test, not a dominance assumption | CPU-only |
| 8 | T1 *(training)* | **Retention-aware mixture**: replay schedule chosen by schedule type (not dose alone) + frozen-feature arm + early-stop on a non-contaminated val-select. | F7-c03, F7-c04 (contradictory dose), F7-c05 (PEFT fails) | any source-domain retention regression, or archival gain <3 points paired 95% LB on a new locked test | GPU launch, reviewed |
| 9 | T2 *(training)* | **Writer/page-disjoint newspaper development set before any recipe work.** | F7-c06, contract section 8 | splitting impossible => no newspaper claim | data work |
| 10 | D1 *(deployment)* | **QAT or per-op-exclusion int8** before any CPU-only release; ship paired per-line diff. | F9-c02, F9-c05, F9-c06 | paired diff worse than fp32 by >0.5 points | GPU export |

**Rejected as hypotheses** (do not spend a run): repeat a dose-only newspaper arm (contradicted by F7-c04 and the
v4 evidence); rely on LoRA/PEFT as the retention fix (F7-c05); a binarisation step taken on faith (F5-c04);
publishing any modern score before an issue-date split exists (brief F4/F7); treating any local 829/350/ref400
diagnostic as a locked test.

## 8. Mandatory contract for every proposed Qalam experiment

1. **Independent val-select vs locked test.** Every tuned hyperparameter (alpha, beta, beam, gate threshold,
   height, preprocessing) and every geometry/decoder choice is selected on val-select only; the locked test is read
   once, after the choices are frozen. F6-c12 is the precedent. Locally, the full 829-block UNB run is **not**
   locked after 380 blocks entered training; the 350-line/39-block subset participated in checkpoint selection and
   contains 8 exact normalized train/eval duplicate text strings pending image/near-duplicate audit. Neither is a
   locked test, and neither may certify an improvement. A new genuinely untouched test is required.
2. **Full-lineage dedup.** Normalised-Unicode dedup + perceptual near-duplicate check across pretrain, replay,
   initial checkpoint, fine-tunes and LM corpus; no locked test document in any of them (brief falsifier 1-2). The
   350-line duplicate strings must be quarantined or the subset retired before any claim.
3. **Appropriate baseline.** The comparison baseline is Qalam's own retained fine-tuned checkpoint under the
   frozen protocol, never stock UTRNet (F6-c05 counter) and never a weaker self-trained model.
4. **Retention/forgetting check in the same candidate.** Source-domain (print/handwriting) CER before and after,
   on a non-contaminated retention set, plus the archival target. F7-c07 and F7-c03 say a target gain without
   this is not evidence.
5. **Paired per-line bootstrap, reporting the 95% improvement lower bound**, with the pass bar at **>= 3 CER
   points**. Mean-only or corpus-only aggregates are not accepted (F9-c04, F9-c06).
6. **Reproducible artifacts.** Checkpoint id, dataset SHA, commands, and the raw per-line prediction files,
   sufficient for an independent re-run without retraining.
7. **No launch without review.** Research output (this shard) is not permission to train.
8. **Frozen metric.** Micro CER and paired per-line bootstrap are reported separately; EVAL/JIWER/LENIENT are
   diagnostics only and must never silently replace the release metric (brief, F6-c11).

## 9. Coverage table

| facet | claims | verified | independent domains | >=3 sources / >=2 domains | counter-evidence | QC reading |
| --- | --- | --- | --- | --- | --- | --- |
| F5 | 5 | 0 | 3 | yes | yes | **partial** (0 verified; F5-c03's two papers share the PMC host; no matched ablation) |
| F6 | 9 | 0 | 5 | yes | yes | **partial** (all single-source; non-Urdu) |
| F7 | 7 | 0 | 6 | yes | yes | **partial** (2 exhausted; all single-source) |
| F8 | 7 | 0 | 4 | yes | yes | **partial** (single-source; no error attribution) |
| F9 | 8 | 0 | 3 | yes | yes | **partial** (single-source; non-Urdu) |

Claims per facet and domains are in `coverage.json`. Statuses: **0 verified, 34 single-source, 2 exhausted,
0 disputed**. The status rule is in `coverage.json`: multiple quotes from one paper, arXiv/ACL versions of one
paper, and distinct papers on one host do not provide independent-domain corroboration. Lead review downgraded
F5-c03 to single-source because both cited papers are hosted on PMC; their distinct author groups provide
source-family breadth but do not satisfy the required independent-domain bar. No claim is verified.

## 10. Source list with verbatim quotes (selection; full set in claims.jsonl)

Every quote below was verified as an exact substring of the fetched page text. Ellipses are never used inside a
quote; where a sentence was split by PDF line breaks the source hyphenation is preserved.

- `https://arxiv.org/html/2306.15782v1` (2023-06-27) - UTRNet, ICDAR 2023:
  "a significant drawback of using these CNNs is the low resolution representation generated at the output layer."
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC5122597/` (2016-11-25) - MDLSTM Nastaliq:
  "is first converted to gray-scale, and then height is normalized by 46 pixels, keeping the aspect ratio locked."
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC11101039/` (2024-05-17) - ET-Network:
  "All images convert into grayscale images and resize with 64px height and 1600 width however maintain the feature ratio."
- `https://ar5iv.labs.arxiv.org/html/2104.07787` (2021-04-15) - Rethinking Text Line Recognition:
  "that the CERs drastically increase after MM without resizing in both max widths."
- `https://arxiv.org/html/2608.22366v1` - Arabic manuscript OCR:
  "The main pattern is clear. VLMs are strongly penalised when diacritics are retained. Qwen increases by 16.3%, and Fanar-2 increases by 16.9%."
- `https://link.springer.com/article/10.1007/s44443-026-00970-6` (2026-06-29) - controlled decoder study:
  "The results show that language-model-assisted CTC decoding achieves the best recognition accuracy on both datasets, reaching character error rates of 7.76% on KHATT and 11.67% on Muharaf"
- same - beam width:
  "CTC-based models exhibit particularly low sensitivity to beam width, with a total variation of 0.13 CER points on KHATT and 0.27 on Muharaf."
- `https://www.mdpi.com/2076-3417/16/9/4071` (2026-04-22) - decoding-aware Arabic:
  "In particular, language-model-guided decoding yields substantial improvements over greedy decoding, while Unicode-preserved evaluation introduces systematic orthographic inflation driven by deterministic diacritic mismatch."
- `https://aclanthology.org/2026.lrec-1.235.pdf` (2026-05) - From Press to Pixels, LREC 2026:
  "UTRNet 0.989 0.741 0.862 0.638 0.602 0.306"
- same -
  "We perform column segmentation before text recognition to address challenges posed by the multi-column layout of Urdu newspapers."
- same -
  "Without this step, LLMs tend to extract text across columns non-sequentially, resulting in jumbled and incoher- ent output."
- `https://openaccess.thecvf.com/content/WACV2025W/VISIONDOCS/papers/Huttner_Low-Rank_Adaptation_vs._Fine-Tuning_for_Handwritten_Text_Recognition_WACVW_2025_paper.pdf` -
  "We find that (a) LoRA/DoRA does not outperform full fine-tuning as opposed to a recent paper and (b) LoRA/DoRA is not substantially faster than full fine-tuning of TrOCR."
- `https://arxiv.org/pdf/2308.09671` (2023-08-18) - OCR Language Models with Custom Vocabularies:
  "In this application the dual beam search provides a further 16% drop in word error rate."
- `https://github.com/beewii/indecis-ocr/blob/v0.2.1/ocr/beam.go` - production decoder:
  "// Gate: a line whose greedy reading is at least this sure is kept as"
- `https://kraken.re/6.0.0/advanced/segmentation.html` - Kraken:
  "The primary determinant of segmentation quality is the segmentation model employed."
- `https://github.com/PaddlePaddle/Paddle/issues/24461` - INT8 measurement:
  "accuracy: 75.39 % (-11.52 pp)"
- `https://huggingface.co/inviolus/InviolusOCR` (2026-11-24) - QAT vs PTQ:
  "+1.6 to +4.9 points on TS-TR and +3.4 to +6.1 points on Donut"
- `https://arxiv.org/pdf/2308.15037` (2023-08-29) - test-time adaptation:
  "improvements of at least 0.3% and as much as 8.8%."

## 11. Honesty ledger

- Pages fetched and read: 93 unique non-navigation pages (20 hosts), after deleting 11 arXiv navigation pages from
  an original 102. Pages merely seen in search results and not read are not counted as evidence anywhere.
- The final `scrape verify --state .../technical-state` returned **exit 0** with `{"verified": true, "detail":
  {"kind": "target", "pages": 93, "target": 90, "missing": 0, "errors": 15, "dataset_sha":
  "9bb3b675594f28b011e2e3db249782211790bd07", "verified_at": "2026-12-06T19:52:39Z"}}`. `scrape-done.json` is a
  byte-identical copy of the resulting DONE.json. The earlier 18:58:40Z attestation was superseded.
- The page count is necessary but not sufficient: saturation is explicitly NOT claimed (section 0). The correction
  round added no new source.
- Seven attempted sources are reported blocked (section 6); the Springer beam-width table is the one case where a
  numbers table exists but was not read, so only the prose summary is quoted (F6-c10).
- Where sources disagree, the disagreement is retained in both quotes rather than resolved (sections 4 and the
  F6-c07 source-wording/table conflict).
