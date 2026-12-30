# Qalam Urdu OCR — master summary and execution checklist

Written 2026-11-30 for a fresh agent in a new chat. It contains: the mission, what exists,
every measured number (including failures), the data and licence ledger, the architecture ruling,
the operating rules, and a 15-item checklist to execute in order.

---

## 1. Mission

Build Urdu (Nastaliq) OCR that is **state-of-the-art in quality while remaining fully ownable** —
permissively licensed weights and data — and ship it as a product (an MCP server plus standalone
checkpoints). Beating weak open baselines is not the goal; closing the gap to the non-permissive
state of the art is.

## 2. What already exists

| artefact | location | state |
|---|---|---|
| Pipeline code (segmenter, beam+LM decoder, boundary tooling, MCP server, eval harness) | GitHub `HassanNizami/qalam-urdu-ocr` (MIT) | live, ~590 tests |
| Research checkpoint (UTRNet-Large fine-tune, CC BY-NC) | HF `has-niz/qalam-urdu-ocr` | **6.76 CER / 23.79 WER** on UNB 829 |
| MCP server | repo, package `qalam-urdu-ocr` | serves the research checkpoint; registry + `UtrnetBackend` + router v0 |
| Owned recogniser | `src/qalam_ocr/engine/hrnet_ctc.py` | HRNet-w32/w40/w48/w64 + BiLSTM + CTC (33.7M / 50M / **70M** / 120M) |
| Owned pretrain checkpoint | HF `has-niz/qalam-w48-ckpts` (private) | **5.11 %** val line CER on renders |

## 3. Measured numbers — every one of them

```
research model + beam + char LM + 3-variant selector   6.76 CER / 23.79 WER   (UNB 829)
research model, beam only                                8.65 CER
greedy, aspect fix                                      10.45 CER
greedy default                                          11.11 CER
step-2000 continuation (rejected, overfit)               6.97 / 27.50

owned w32 33.7M, renders                                18.42 % line CER
owned w48 70M, renders                                   5.11 % line CER
owned w48 on 829 UNB (pre-fine-tune, 100 blocks)        67.12 CER / 98.55 WER / len_ratio 0.595
owned w48 fine-tuned on ALTO, held-out books            47.04 % line CER (still falling at 8k steps)

baselines (measured here, same normalisation):
  EasyOCR  ALTO historical lines (200)   44.81 % CER
  EasyOCR  UTRSet-Real (200)             38.56 % CER
  EasyOCR  NUST-UHWR handwriting (200)   46.51 % CER
```

Published, for context (not re-measured): Gemini-2.5-Pro 3.2/13.3 on UNB; TrOCR 15.9/42.2;
UTRNet 7.03 % on UTRSet-Real and 11.99 % on IIIT (implied from character accuracy); ViLanOCR
1.10 % on NUST-UHWR (weights CC BY-NC-ND, out of the permissive class).

## 4. Data and licence ledger

| source | volume | licence | usable for a commercial model |
|---|---|---|---|
| Noto Nastaliq renders (own) | 27k + **81k augmented** | font OFL, our text | yes |
| Wikisource Urdu (harvested) | **163,863 clean lines** | CC BY-SA (attribution, share-alike) | yes with care |
| ALTO historical corpus (`jugaadcolab/TrainingData`) | 8,372 lines, 9 books | no LICENSE file; author's sibling repo `rohanchn/bengali-ocr` is MIT | yes with attribution + caveat |
| NUST-UHWR | 8,482 train / 1,060 val / 1,060 test | **CC BY 4.0** | yes |
| mined newspaper lines | 24,771 (labels partly repaired) | our transcripts | yes |
| archive.org Urdu harvest | 90,000 records; 6,072 PD mark; 4,768 pre-1930 non-NC | mixed | scans only, no transcripts |
| `urdu-ocr-1M` | 499,845 Nastaliq renders | MIT card, **gated**, Jameel font unverified | pending access |
| UTRSet-Real | 11,161 lines | CC BY-NC | **evaluation only** |
| UNB 829 | 829 paragraphs | no licence declared | **evaluation only** |
| IIIT-Urdu | 1,610 lines | CC BY 4.0 but testing-only; download form-gated (404) | evaluation only, unreachable |

## 5. Failures worth remembering (do not repeat)

- Iterating `next(batches)` over a finite subset killed a pretrain at step 8,334; the iterator must cycle.
- The fine-tune pool loader silently kept only rows under a `train/` directory, dropping all 7,930 ALTO rows.
- A kernel 
  exited 0 at every stage but lost its outputs to a stdout flush error; write result JSON atomically *before* printing.
- Moving 33M to 70M did not fix the UNB collapse (90.71 -> 67.12 CER); capacity was not the cause.
- Boundary post-processing is exhausted: perceptron -0.09 WER, lexicon DP -0.07 WER.
- `urdu-ocr-1M` became gated mid-project; do not depend on it.
- Colab sessions die; every long run must checkpoint externally (HF) and resume.
- 2B VLM zero-shot on UNB: Qwen3.5-2B 29.36 %, Qwen3-VL-2B 48.25 % CER.

## 6. Architecture ruling (Carbon, 2026-11-30)

**Two-stage checkpoint factory, 70M CTC specialists, no 3B VLM.**

1. Freeze the 5.11 % render checkpoint as the immutable **Stage 1** base. Build a **permissive LM**
   from the 163,863 CC BY-SA Wikisource lines for beam+LM+selector decoding. Ban CC BY-NC weights
   from product serving.
2. Build compact, single-archive **Stage 2 shards** (clean real lines + small Noto replay) that fit
   kernel disks and checkpoint externally every 30 minutes.
3. Fine-tune three independent Stage-2 checkpoints; promote each into MCP serving only when its
   held-out CER beats EasyOCR on the same lines (ALTO 44.81, UTRSet 38.56, NUST 46.51).

Carbon explicitly rejected a standalone 3B VLM and a CTC+VLM hybrid router: they overflow kernel
disk, stall on 30 T4-h/week, hallucinate on low-resource scans and force GPU-only hosting.

**Data targets (Carbon):** printed/historical 12,000 clean real lines for a permissive lead,
25,000 for near-SOTA; handwriting 12,000 / 30,000; newspaper 20,000 / 40,000. We currently hold
8,372 printed, 8,482 handwriting and 24,771 noisy newspaper lines — below target on the first two.

## 7. Operating rules for the next agent

- Use Kimi K3.1 Pro through NVIDIA NIM as the lead. DeepSeek is the bounded read-only worker;
  Gemini 4 Neon owns the direction/acceptance control plane; Kimi implements; Claude Fable 5.2 is architecture-only.
  Theos are guarded globally; never silently fall back to a paid model.
- Kimi implements and verifies. Run `./scripts/verify.sh` after changes; there is no Haiku coder.
- No number without an on-disk eval JSON tied to a checkpoint SHA and a frozen split.
- Never claim SOTA without the licence class, the benchmark, zero-shot status and the stronger
  out-of-class number beside ours.
- Every report states: what changed, the command, the result, and what failed.

## 8. The 15-item execution checklist (Fable)

Execute top to bottom. Each item has a pass/fail gate; do not proceed past a failed gate.

1. **Eval output is atomic.** Eval script writes its result JSON to disk before any stdout print.
   Gate: a test with stdout closed still produces a complete JSON.
2. **Data ledger.** Per-line manifest (source, licence, label origin) for all training data.
   Gate: a check exits non-zero if any train row comes from UTRSet-Real, UNB or IIIT, or was
   labelled/repaired by the CC BY-NC UTRNet model.
3. **Frozen splits.** Train/dev/test per domain, disjoint by book (ALTO), writer/page (NUST) and
   issue (newspaper). Gate: committed SHA256 manifest, zero group overlap, zero exact-text duplicates.
4. **Owned newspaper test.** Hand-verify 500 mined lines from held-out issues; UNB stays secondary.
   Gate: a second pass on 50 lines finds at most 1 % character label error.
5. **One frozen metric.** Rerun EasyOCR and the shipped UTRNet on the full frozen test sets.
   Gate: reproduces 6.76/23.79 on UNB within 0.05; every JSON carries n and a bootstrap 95 % CI.
6. **Fix the truncation.** Diagnose len_ratio 0.595 before more training. Gate: CTC time steps >= label
   length on 99 % of train lines; paragraphs line-segmented before recognition; dev len_ratio 0.95-1.05.
7. **Vocabulary.** Charset from the union of licensed training text. Gate: OOV <= 0.1 % per dev set.
8. **Compute discipline.** Non-interactive runs checkpointing model/optimiser/step every <= 30 min.
   Gate: kill-and-resume continues at the same step and loss; runs project inside 30 T4-h/week.
9. **Clean newspaper labels.** Filter the 24,771 lines and audit 300 survivors. Gate: audited label
   error <= 2 %; record surviving count; if under 20k the card says "below lead data target".
10. **Shared pretrain v2.** Render the 163,863 Wikisource lines, train one shared pretrain.
    Gate: render val CER <= 5 %, eval JSON + checkpoint SHA on disk.
11. **Documents.** Resume ALTO fine-tune to plateau. Gate: held-out-book CER beats EasyOCR with
    non-overlapping CIs; re-measure the lost 829 number to disk.
12. **Handwriting.** Fine-tune on NUST train from the shared pretrain. Gate: plateau rule, and
    writer-disjoint test CER beats EasyOCR with non-overlapping CIs.
13. **Newspaper.** Fine-tune on the cleaned lines from item 9. Gate: CER on the item-4 test set
    beats EasyOCR with non-overlapping CIs; UNB 829 reported separately.
14. **Final evaluation, once.** One script over all checkpoints and test sets, greedy and beam+LM
    separate. Gate: LM corpus has zero test transcripts; decode/selector tuned on dev only.
15. **Ship.** Three HF model cards + MCP wiring. Gate: a claims lint traces every published number
    to an on-disk JSON with matching checkpoint SHA; each card states licence, counts and the
    shortfall; a fresh HF download reproduces CER within 0.1 on 50 lines.

## 9. Current blockers

- Printed data caps at ~10k lines (ALTO has only 9 books); handwriting caps at 10.6k (NUST).
  Reaching 12k/12k needs either more licensed corpora or the IIIT form (user signature required).
- `urdu-ocr-1M` gated (user click required); not on the critical path.
- Kaggle/Colab sessions are the practical ceiling: 30 T4-h/week, sessions die, disk limits ~20 GB.

## 10. What "done" looks like

Three checkpoints in the MCP server, each with a model card that states the licence class, the
test split, n, the bootstrap CI, the permissive baseline rerun on the same lines, and the stronger
non-permissive number beside it — plus a frozen manifest that lets anyone reproduce every number.

## 11. The data factory — how to turn scraped sources into training data (user directive, 2026-11-30)

Someone built the datasets we use by hand; we do the same, deliberately, one source at a time.
The scraper only collects; conversion is a painstaking pipeline and it is the main work of the
next phase. Order of work, per source:

1. **Collect** with `~/.agents/skills/scrape/scripts/scrape` (crawl4ai) for HTML sources, or the
   archive.org JSON APIs for bulk metadata (`services/search/v1/scrape`, `advancedsearch.php`).
2. **Fetch the artifacts**: for archive.org items, the `_djvu.xml` (word boxes + text), `_djvu.txt`,
   and page images (`*_jp2.zip` or the `page/n.jpg` endpoints). Record the item identifier and the
   rights field (`possible-copyright-status`, `licenseurl`).
3. **Build line boxes** from `_djvu.xml` word coordinates (group words by baseline, merge into lines),
   crop at 2 px margin, write one PNG + one TXT per line. This is the same shape as `kaggle/alto_lines.py`.
4. **Score the labels**: Tesseract's Urdu is weak (258 % CER on UNB), so treat `_djvu` text as a draft.
   Measure agreement between the draft and a small human sample; if character error is above ~10 %,
   the source needs human correction before it can be training data.
5. **Human correction**: transcribe or verify a sample (the gold-dev protocol in this project used two
   independent readers plus the stored label, majority-adjudicated). Budget ~150-250 verified lines/hour.
6. **Ledger**: every line records source id, rights field, label origin (draft vs human), and the
   conversion script version. Nothing enters training without a ledger row.
7. **Only then** add to the Stage-2 shard and retrain.

Templates already in the repo: `kaggle/alto_lines.py` (XML boxes -> line crops), `kaggle/clean_labels.py`
(label repair), `kaggle/make_synth_lines.py` + `kaggle/augment_synth_lines.py` (renders),
`kaggle/owned_finetune.py` (training), `kaggle/owned_eval.py` (evaluation).

## 12. Deferred: the 3B all-in-one model ("Qalam Pro")

Explicitly deferred until the three 70M checkpoints exist and meet their data targets. Carbon's
ruling stands: a 3B VLM (standalone or as a hybrid tail) overflows kernel disk, stalls on 30 T4-h/week,
hallucinates on low-resource scans and forces GPU-only hosting. Revisit only after:
three shipped checkpoints, 25k/30k/40k clean real lines, and a permissive LM in place.

## 13. Session 2026-11-30 (b) — PD harvest, line pipeline, run 3

Measured in this session; every number below came from a command whose output is quoted in the
session log.

**Harvest (scrape skill, gate passed).** `scrape/urdu-pd-items`: 101 pages, 0 errors,
`DONE.json` dataset_sha `c55ebe24c52085ce6cde21aeffc6905d1e6125db`, verified_at
2026-11-30T03:16:31Z. Query: `mediatype:texts AND language:urd AND
possible-copyright-status:NOT_IN_COPYRIGHT`. All 101 items carry `_djvu.xml`. Script detection:
Arabic 61 (20,638 pages, median conf 0.91), null 29, Japanese 7, Latin 3, Cyrillic 1 — so only the
61 are Urdu candidates. Note for the record: a 6,072-item PD claim from an earlier session could
not be reproduced with this query; the honest figure here is 101.

**Ledger and converter.** `kaggle/archive_items.py` (pages.jsonl -> items.jsonl, 17 fields) and
`kaggle/archive_lines.py` (DjVu word boxes -> line crops + ledger row). Coordinates were verified
1:1 against `page/n<N>.jpg` (page 31 of `divanisaib00saibuoft`, 1950x4048). Pilot, 15 pages: 169
crops, 59 near-blank drops, 38 split lines. Known defect: the column split fires on ruled table
pages (e.g. 0010_L002), so split output is not yet training-grade.

**Label reality (blocks training use).** archive.org's OCR of Nastaliq lithographs is noise
(`0 ا`, `ں 1 اوا را` for visible poetry). These books are therefore *scan* sources; their text
labels need human transcription (factory step 5) before they can train anything. The converter's
value now is fast, licensed line cropping, not labels.

**Training run 3.** `qalam-w48-ft` v3: `--steps 20000 --save-every 2000 --max-hours 8.5`, ALTO
book split unchanged, init `w48_4k.pt`, from commit `f275e1a`. `owned_finetune.py` now has
`--save-every` (writes `<out>.last.pt` only; `--keep-steps` for per-step files) and `--resume`.
The 47.04 % held-out figure from run 2 has no on-disk eval JSON and its checkpoint was never
exported; run 3 re-measures it.
