# Qalam Pro evidence repair, data sources, and decoding research

Status: approved research brief, written before new web searches or fetches on 2026-12-06; evidence corrections added 2026-12-07 without rewriting raw reports.
External URLs below were **UNFETCHED LEADS** when the brief was written, not evidence until a worker retrieved and read them. Execution status and fetched citations live in the source/technical shards.

## Question

Which independently verifiable datasets, evaluation protocols, preprocessing choices, decoding methods,
and training recipes can materially improve Qalam's Pro printed-book, handwriting, archival-newspaper,
and modern-newspaper OCR without leakage, catastrophic forgetting, paid labels, or unsupported licence
claims?

A useful answer must distinguish raw error reduction from release-eligible improvement. A candidate counts
only when it has leakage-safe paired evidence against the appropriate baseline, no catastrophic forgetting,
a paired independent-cluster-bootstrap 95% improvement lower bound of at least 3 CER points under the frozen
protocol's aligned estimands, reproducible artifacts, and a clean `./scripts/verify.sh`. Line-level intervals
are sensitivity diagnostics only. Research, crawling, plans, and raw in-sample scores do not satisfy that model gate.

## Local evidence that frames the search

- Print Pro step 16,500, SHA-256 `680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a`,
  is quarantined. Its ref345 score (36.7952% to 30.3555% micro CER) is a retained raw measurement, not an
  independent held-out-book result. The raw report labels the source `mha`, but original images/edition/
  sampling/upstream-overlap manifests are unresolved. The earlier direct-`mha`-training allegation is
  retracted: preserved drivers identify six other direct ALTO training books and make `mha`/`vqait` the
  validation pair. `w48-ft`, v5, and Print Pro repeatedly selected on that 3,709-line pair (3,234 `mha`,
  475 `vqait`). The paired ref345 baseline is v5 step 22,000; the separate OS 37.26 is unpaired/unreconciled.
- The `vqait` subset is cross-book relative to direct ALTO training but participated in checkpoint selection
  across all three generations and is mined rather than independently adjudicated locked gold. Its
  1.2422-point micro-CER gain and 0.469856-point line-bootstrap improvement lower bound do not meet the
  3-point gate. `phul_1910` produced zero direct rows because its 152 pairs are nested below a non-recursive
  converter glob, but it is not rights/global-exposure cleared; no original ALTO book is a sealed final test.
- Handwriting OS remains unchanged: NUST 40.08% and PUCIT 46.39% macro CER. The existing `hand-pro` runner
  uses `sha256(image_path) % 10` for validation and never evaluates NUST/PUCIT, so it cannot certify a Pro
  handwriting improvement. It must remain untouched while queued.
- Newspaper v2 and v4 are not shippable. Raw v4 UNB 24.67%, UNB-dense 18.80%, and ref400 51.76% versus OS
  18.18% measurements remain diagnostics with their actual cohorts. Full UNB-829 and nominal UNB-350 are
  quarantined for training/selection/image contamination and unverified era; they cannot tune or certify
  candidates or support modern-domain claims. Ref400 is an in-sample forgetting check only. There is no clean
  temporally/publication-isolated modern-newspaper benchmark or modern score.
- Existing dossiers under `research/urdu-ocr-sota/` and `research/urdu-pd-commercial-sources/` are leads and
  partial prior work. Both expressly say that saturation was not reached; their claims must be rechecked
  before reuse.

## Facets and required evidence

### F1 — Printed-book lineage, datasets, and book-disjoint evaluation

Resolve full pretrain/replay/initial-checkpoint/fine-tune/LM provenance; locate real Urdu printed-line and
ALTO/PAGE datasets; determine book/edition duplication across mirrors; identify independently curated gold
and published baselines. Require exact row counts, unit (line/block/page), resolution, label provenance,
licence, access mechanism, and whether each source is train-, validation-, or evaluation-only.

Source classes: original dataset repositories and papers; Hugging Face/Zenodo institutional records;
independent academic evaluations; rights holders. Compare original records against mirrors rather than
counting mirrors as independent corroboration.

### F2 — Handwriting data and writer/page-disjoint development

Find real Urdu handwriting resources beyond the preserved NUST/PUCIT evaluation sets; establish writer,
page, prompt, and collection-date metadata; determine whether writer-disjoint train/val-select/locked-test
partitions are reconstructable. Seek evidence on transfer from Arabic/Persian handwriting without allowing
cross-script test leakage. NUST and PUCIT remain evaluation-only.

Source classes: original dataset/publisher pages and papers; university repositories; independent
benchmark papers; metadata/catalogues. Counter-evidence must address path/hash splits, repeated prompts,
same-writer pages, synthetic or model-generated labels, and missing writer IDs.

### F3 — Archival newspapers and books

Locate archival Urdu newspaper/book scans with usable transcriptions or independent alignment potential;
record date, publication, edition, scan provenance, layout, and licence. Distinguish UNB-style archival
benchmark data from modern issues and from training pools. Seek additional evaluation sets that do not
share documents or transcriptions with UNB/ref400 or any training/LM corpus.

Source classes: libraries and archives; original datasets; academic corpora; IIIF/API documentation;
independent users/critiques. Treat public availability as neither training permission nor redistribution
permission.

### F4 — Modern newspapers and temporally held-out benchmarks

Find legitimately independent modern Urdu newspaper data and higher-resolution official sources. Define a
temporal split by issue date and publication, with no same-issue/page/near-duplicate crossing partitions.
Establish how two genuinely independent blinded human readers can label or verify crops and how inter-reader
CER and adjudication are recorded. Model-generated transcripts are not gold. No modern score may be published
before those conditions are met.

Source classes: official publisher documentation; original research datasets; institutional archives;
independent annotation methodology. Do not crawl or retain modern article bodies in tracked research files.

### F5 — Geometry, preprocessing, and failure attribution

Research Nastaliq line height, aspect-ratio preservation, variable-width serving, deskewing, binarization,
diacritic preservation, and fixed-800 versus variable serving geometry. Seek matched-controls evidence that
separates geometry gains from data, checkpoint, normalization, and decoder changes. Treat geometry as a
zero-training/control hypothesis until rescored on retained journals or images.

Source classes: UTRNet and related original papers; Arabic/Persian/Urdu OCR studies; preprocessing libraries'
official documentation; independent reproductions. Require counter-evidence for resolution gains and label
noise caused by cropping or normalization.

### F6 — CTC decoding, language models, confidence, and metrics

Investigate greedy/beam parity, CTC blank handling, width/geometry effects, lexicon/LM interpolation,
right-to-left normalization, confidence calibration, and OOV/diacritic failure. Require zero overlap between
LM/lexicon corpora and locked-test transcripts. Compare EVAL/JIWER/LENIENT only as diagnostics; never change
the frozen release metric silently. Report micro CER and paired per-line bootstrap intervals separately.

Source classes: original decoder/LM papers and official implementations; Urdu/Arabic-script evaluations;
independent benchmarks. A published gain on another script or benchmark is a hypothesis, not a Qalam claim.

### F7 — Fine-tuning, regularization, replay, and retention

Research parameter-efficient or freeze-capable fine-tuning, lower-layer freezing, regularization, replay,
mixture schedules, and checkpoint selection under domain shift. Prioritize evidence that can change the
newspaper recipe rather than repeating the falsified dose-only arms. Require conjunctive retention in every
domain under the frozen protocol and a non-contaminated val-select set for every tuned hyperparameter.

Source classes: original continual-learning/domain-adaptation papers; OCR-specific fine-tuning studies;
independent ablations and negative results. Explicitly seek evidence that replay/freezing fails or damages
target-domain gains.

### F8 — Page-to-line segmentation and document structure

Evaluate layout analysis, line segmentation, reading order, deskew, and block-to-line conversion for books,
handwriting, and newspapers. Establish whether segmentation or recognition is the dominant error source and
how to score end-to-end versus cropped-line CER without conflating them. Preserve RTL reading order and avoid
using base-model agreement as gold repair.

Source classes: original segmentation datasets/tools; Urdu/Arabic document-analysis papers; independent
comparisons; official ALTO/PAGE documentation. Record licensing for models as well as data.

### F9 — Deployment, efficiency, and reproducible controls

Find evidence for inference-cost/latency tradeoffs, variable-width batching, quantization/export constraints,
and reproducible zero-training controls. Any recommended decoder or geometry change must be testable on the
same retained checkpoint/images/references before another training launch. No deployment service, external
upload, or paid infrastructure is in scope.

Source classes: official framework/export documentation; OCR deployment studies with measurements;
independent reproductions. Do not infer accuracy from latency or parameter count alone.

### F10 — Licensing, provenance, leakage, and adversarial review

Maintain separate OS-permissive and Pro non-commercial/research tracks. For every source record:
`license_verified`, `source_url`, `access_date`, `commercial_ok`, `redistribution_ok`, `train_ok`,
`eval_only`, `share_alike_or_attribution`, and `robots_tos_status`. Unknown or absent licence means
evaluation-only/non-commercial at most, never an affirmative training or redistribution claim.

Specifically recheck UTRNet/UTRSet CC BY-NC-SA 4.0 obligations; ambiguous `jugaadcolab/TrainingData` rights;
IIIT-Urdu form/testing restrictions; UNB's absent licence; ViLanOCR weight restrictions; font rights; and
modern publisher terms. UTRNet/CC-BY-NC model-repaired or pseudo-labelled transcripts must never enter an
OS/permissive pool. Seek licence changes, takedowns, restricted bulk access, mirror duplication, and
counter-evidence to every apparently favourable source.

## Falsifiers

1. If a checkpoint-bound full-lineage manifest shows that a purported locked test book/writer/issue appeared
   in pretraining, replay, fine-tuning, checkpoint selection, LM text, or label repair, its score is not
   independent evidence regardless of the raw delta.
2. If writer/page or issue/date groups cross partitions, or normalized text/perceptual near-duplicates cross
   partitions, the corresponding handwriting/newspaper improvement claim is falsified until re-evaluated.
3. If zero-training greedy/beam or geometry controls do not reproduce a reported serving/validation gap on
   the same inputs, the decoder/geometry hypothesis for that gap is rejected.
4. If resolution/preprocessing gains disappear under matched checkpoint/data/decoder controls, resolution is
   not established as the cause.
5. UNB is quarantined and cannot certify a recipe. If a replay/freezing candidate regresses any untouched
   retention domain or fails the protocol's independent-cluster 3-point lower bound, it is not a Pro improvement.
6. If a source lacks an explicit usable licence, forbids automation/bulk access, or merely mirrors an existing
   dataset, it cannot be counted as new permissive training data.
7. If published gains rely on synthetic data, different normalization, in-sample validation, or incompatible
   line units, they are not directly comparable to Qalam's real-line CER.
8. If independent readers cannot produce reliable labels at native resolution, modern benchmark construction
   remains blocked; upscaling or model agreement cannot rescue it.
9. If two independent domains contradict a dataset size, licence, or benchmark number, mark the claim disputed
   and retain both quotes rather than selecting the convenient value.
10. If new-source rounds add no new domains, source families, or falsifiers across two consecutive rounds,
    report the facet exhausted; do not manufacture saturation.

## Unfetched seed leads

These are starting points inherited from prior partial research/recon, not newly verified facts:

- `https://arxiv.org/abs/2306.15782` — UTRSet/UTRNet paper lead.
- `https://huggingface.co/datasets/ULRs/Urdu-Newspaper-Benchmark` — UNB dataset-card/API lead; prior claims
  about 829 blocks, absent licence, and exact local scores conflict and must be reconciled.
- `https://github.com/jugaadcolab/TrainingData` — ALTO source/provenance lead; no licence is assumed.
- Original NUST/PUCIT/OUHd-L publisher, paper, and catalogue pages — handwriting metadata leads only.
- IIIT-Urdu original institutional page and access terms — evaluation-only lead, not a training grant.
- Internet Archive per-item metadata/API and rights documentation; Wikisource/Commons licence and export
  documentation; HathiTrust/HTRC official access policies; Panjab Digital Library custodian policy.
- Official Urdu newspaper e-paper/help/terms pages — resolution and evaluation-source leads only; no article
  corpus will be retained in tracked output.
- Original CTC beam/LM, continual-learning, document-layout, and Arabic-script OCR papers plus independent
  reproductions. Search-result snippets are never evidence.

## Crawl and research execution

Two DeepSeek-max workers own disjoint workstreams and output shards. Kimi reviews and integrates; neither
worker edits release/state/code files or spawns another agent. Legacy Haiku handoff instructions in older
skills are retired and must not be followed.

- Sources workstream: F1–F4 and F10. Its crawl state is external to the repository at
  `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr-research/sources-state`.
- Technical workstream: F5–F9. Its crawl state is external to the repository at
  `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr-research/technical-state`.
- Each worker uses the installed local crawl4ai/Chromium `scrape` tooling, obeys robots and terms, uses
  `--delay 1.0` or greater, never uses `--ignore-robots`, and never shares SQLite state with the other worker.
- Each worker defines a concrete successful-page target after seed review. Exit 4 means incomplete: widen
  sources or the frontier and rerun. Completion requires `scrape verify` exit 0 and `DONE.json`; the final
  report includes pages, target, dataset SHA, and verification time. A page-count gate is necessary but not
  sufficient for research saturation.
- Preserve only structured claims, short quotations, citations, coverage/saturation tables, and the DONE
  attestation under `research/`. Keep SQLite databases and full crawled bodies outside the repository. Do not
  dump copyrighted books, newspapers, or dataset payloads into tracked research files.

## Evidence and output contract

For every claim retain a stable ID, exact claim, verbatim short quote, URL, page title, publication/update
date or `unknown`, access date, source class, facet, confidence, corroboration count, counter-evidence, and
`verified` / `single-source` / `disputed` / `exhausted` status. Every cited URL must have been fetched and
read. Search snippets and unfetched leads cannot enter `claims.jsonl` as evidence.

Each facet needs at least three independent sources across at least two independent domains, at least one
explicit counter-evidence search, and a statement of what remains unknown. Mirror repositories and repeated
copies are not independent corroboration. The integrated dossier must include a coverage table and say
`partial` wherever the bar is not met. Research is complete only when the counter-evidence hunt is done and
two consecutive new-source rounds add nothing new; otherwise it remains open.

## Hard red lines and out of scope

- No Kaggle launch, re-push, deletion, stop attempt, commit, external upload, or publication. The existing
  queued `hand-pro`, completed failed v4, and parked `pro-merged` remain untouched.
- No paid labels, paid proxies, accounts, cloud scraping service, CAPTCHA/login/paywall/WAF bypass, Rekhta
  automation, or robots/ToS circumvention.
- No model-generated or base-model-agreement gold. No silent changes to normalization, CER definitions,
  benchmark roles, paired-bootstrap implementation, or release gates.
- No synthetic render pipeline in this round; any later synthetic arm requires separate approval and a clear
  non-gold role. No VLM zero-shot accuracy claim.
- No training on NUST/PUCIT or any locked test set; no LM/lexicon overlap with test transcripts; no evaluation
  labels produced by `realign_labels.py` or another recognizer.
- Mandatory three-way partitions: book+edition for print, writer+page for handwriting, issue-date+publication
  for newspapers. Checkpoint/decoder/LM selection may touch val-select only, never locked-test.
- Require normalized Unicode text deduplication and perceptual/near-duplicate image checks across splits and
  mirrors. Full lineage includes pretrain, replay, initialization, every fine-tune stage, and LM corpus.
- No commercial-use, permissive-provenance, redistribution, or SOTA claim without explicit evidence and human
  authorization. UTRNet/UTRSet remains CC BY-NC-SA 4.0.
- Raw crawl state stays outside the repository. Do not stage, diff, delete, or redistribute `data/` or
  `logs/`; preserve all unrelated dirty-worktree changes.

## Immediate experiment priorities after evidence repair

1. Reconstruct checkpoint-bound print lineage and rescore genuinely untouched book/edition tests before any
   new print fine-tune. Run zero-training normalization, decoder-parity, geometry, and OOV diagnostics on the
   retained artifacts.
2. Build writer+page-disjoint handwriting train/val-select partitions from eligible development data while
   preserving NUST/PUCIT as evaluation-only touched regression monitors, not locked certification sets.
   Do not interpret the queued path-hash run as Pro evidence.
3. Specify retention-aware newspaper replay/freeze controls with an independent modern retention set and
   archival locked test. Do not repeat dose-only v4 or launch `pro-merged` from failed evidence.
4. Launch no training until the relevant source rights, lineage, splits, paired baselines, retention tests,
   and acceptance artifacts are explicit and independently reviewed.
