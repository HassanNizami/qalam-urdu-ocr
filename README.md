# Qalam Urdu OCR

Toolkit for building and shipping a **2B-parameter Urdu (Nastaliq) OCR system** — plus the
evaluation, layout handling and MCP server it needs to be usable, not just a checkpoint.

**Status: Phase 3 validated on a real Kaggle T4; Phase 4 SFT code exists but is
not shipped.** The working model is **Qwen3.5-2B zero-shot + RTL line
segmentation**: **25.7% vs 33.9% CER on UNB-300** and **19.3% vs 42.9% on
Qaari-400** (n=100, paired bootstrap, both significant), repetition down from
21–40% to 5–14%, 6–10 s/page. See
[phase3-line-pipeline.md](benchmarks/phase3-line-pipeline.md).

The LoRA adapter is deliberately **not** claimed: Qwen3.5-2B SFT on a 16 GB T4
required repeated fixes for `torchao`, `TrainingArguments`, `mm_token_type_ids`,
`image_grid_thw`, fp16 master weights and image OOM, and the available
`qaari-train` shard is 707×1000 **page scans** while inference is line crops.
Training a page-level model and serving it per line repeats the exact mismatch
that made Qaari-0.1 collapse. Ship the zero-shot line pipeline; mine
`qaari-train` into aligned line crops before resuming SFT. The evaluation, layout and
MCP layers plus the data pipeline are done. Training and benchmarking are wired
for Kaggle T4×2 (`kaggle/`); no weights are checked in, so the OCR tools still
answer with an actionable error until a model is trained or `QALAM_MODEL_ID` is set.

---

## Why each piece exists

Urdu OCR fails in ways English OCR does not, and most of them have nothing to do with
the model:

| Problem | Consequence | What this repo does |
| --- | --- | --- |
| Arabic-keyboard letters (`ي ك ه`) instead of Urdu (`ی ک ہ`) | Up to ~15% phantom CER against a correct reading | `normalization.py` folds them; reports `raw` **and** `eval` scores |
| PDF/skewed-source text layers emit Arabic presentation forms | Garbage labels, silent score inflation | NFC + NFKC unfolding, plus label QA diagnostics |
| Nastaliq cascades diagonally, no baseline | General VLMs collapse on Urdu; tiny glyphs in full-page input | RTL column/line segmentation + conditional upscaling before decoding |
| Autoregressive VLMs emit repetition loops on dense ligatures | Confidently wrong pages | Loops/hallucinations measured, not ignored (`repetition_rate`, `hallucination_rate`) |
| Public Urdu OCR numbers use different normalization | Nobody can compare results | One scoring protocol, paired bootstrap CIs, Markdown leaderboard tables |

**Deliberate choices.** `ھ` (do-chashmi heh) is never merged into `ہ` — it marks aspiration
(`بھائی`, `پھول`) and folding it would report a *better* score by destroying a phoneme.
`ے`, `ں`, `ۂ`, `ئ`, `ؤ` are preserved. `ة` and friends are flagged for review instead of
silently rewritten.

---

## Install

```bash
pip install -e ".[mcp]"          # MCP server + core (numpy, Pillow)
pip install -e ".[mcp,transformers,pdf]"   # + GPU inference and PDF input
```

Core canonicalization and metrics are **stdlib-only**, so they install anywhere
(a Kaggle data worker, a CI runner, a laptop).

## Quick start

### Score two systems honestly

```python
from qalam_ocr import normalize, EVAL, evaluate_all_presets, format_table, compare_systems

reports = evaluate_all_presets(references, predictions, split="unb_eval")
print(format_table(reports.values()))
print(compare_systems(references, system_a, system_b).summary())
```

Observed on a reference containing Arabic-keyboard letters, a presentation form, a BOM
and a kashida — same visual text, different encoding:

```
| split       | preset | n | CER % | 95% CI      | WER % | chrF  |
| unspecified | raw    | 4 |  0.86 | 0.00–2.59   |  4.17 | 0.976 |
| unspecified | eval   | 4 |  0.00 | 0.00–0.00   |  0.00 | 1.000 |
```

The `raw` row is the error a model would be charged for an encoding artifact. Report both;
quote `eval` as the headline and `raw` as the surface number.

### Clean labels before training on them

```python
from qalam_ocr import diagnose
for d in diagnose(label):           # arabic_variant, presentation_form, bom, empty, review_char…
    print(d.code, d.count, d.to_dict()["codepoints"])
```

### Why per-line decoding

A 2B VLM asked to transcribe a whole newspaper page must emit 20–40 lines in one
sequence; that produced 21–40% repetition and 34–43% CER. Decoding one line at a
time (192-token cap, mild repetition penalty) cuts it to 5–14% repetition and
19–26% CER, and is ~2× faster.
`qwen35-2b-lines` wraps the same model in the RTL projection segmenter and decodes
one line crop at a time. The segmenter thresholds each column's row-ink profile
relative to its upper quartile — an absolute "any ink" threshold collapses dense
Nastaliq pages into a single region — and reads the rightmost column first.
The leaderboard reports three CERs so the failure is attributable: page CER,
order-insensitive (`CER sorted`), and line-matched (`CER line`). A large page-CER /
line-CER gap means the recognizer is fine but the reading order is wrong.

### Layout-aware OCR

```python
from qalam_ocr.engine import PagePipeline, build_backend
pipeline = PagePipeline(build_backend())          # QALAM_BACKEND=transformers
result = pipeline.run(page_image, mode="auto")    # auto | direct | columns
result.text, result.blocks[0].bbox, result.preprocessing
```

`auto` switches to `columns` for multi-column pages or tall documents: regions are
detected with projection profiles, read **right-to-left**, upscaled only when the text is
below the encoder's useful resolution, decoded in batches, and rejoined in reading order.

## MCP server

```bash
qalam-urdu-ocr                      # stdio, for local clients
qalam-urdu-ocr --transport streamable-http --port 8000
QALAM_BACKEND=echo qalam-urdu-ocr   # no model needed (dry run)
```

Client config (Claude Desktop, Cursor, Windsurf, Zed, DeepAI Code):

```json
{
  "mcpServers": {
    "qalam-urdu-ocr": {
      "command": "uvx",
      "args": ["qalam-urdu-ocr", "--transport", "stdio"],
      "env": { "QALAM_BACKEND": "transformers", "QALAM_MODEL_ID": "your-org/Qalam-Urdu-OCR-2B" }
    }
  }
}
```

| Tool | Purpose |
| --- | --- |
| `urdu_ocr_image` | Transcribe an image → text / Markdown / JSON lines, with per-region bounding boxes |
| `urdu_ocr_pdf` | Rasterize pages and OCR a scanned PDF (`pages="1-5,8"`) |
| `urdu_ocr_batch` | Folder → resumable JSONL corpus with timings |
| `urdu_normalize` | Canonical Urdu Unicode + label diagnostics |
| `urdu_score` | CER/WER/chrF per preset, with CIs and worst-error examples |

Working across SDK generations: `mcp` **2.x** (`MCPServer`) and **1.x** (`FastMCP`) are both
supported via `mcp_server/_compat.py`.

Returned structure (abridged):

```json
{ "ok": true, "text": "…", "resolved_mode": "columns",
  "preprocessing": {"regions": 6, "columns": 2, "upscaled_regions": 2},
  "blocks": [{"order": 0, "bbox": [440, 34, 660, 56], "column": 1, "text": "…"}] }
```

### Calibrated confidence and abstention

The differentiator: every region comes back with a confidence, and a page can be
flagged for human review instead of trusted. Raw `exp(mean token logprob)` is
systematically over-confident, so `qalam_ocr.calibration` fits a temperature or
isotonic map on labelled data and reports ECE before/after.

```python
from qalam_ocr import Calibrator, expected_calibration_error
cal = Calibrator().fit(confidences, correct, method="temperature", threshold=0.7)
result = pipeline.run(image, abstain_threshold=cal.threshold)
if result.abstained:
    ...  # route to human review; result.confidence and per-block confidence are set
```

`urdu_ocr_image` exposes the same `abstain_threshold` parameter. Confidence is
`None` when a backend cannot score (the default `echo` backend is certain by
construction), so older backends keep working unchanged.

## Safety and defaults

- **Remote fetching is off** — `urdu_ocr_image` refuses `http(s)` URLs unless
  `allow_remote=true` or `QALAM_ALLOW_REMOTE=1`.
- `QALAM_ALLOWED_ROOTS` confines file access to listed directories (`:`-separated).
- Scores are always reported per preset; `lenient` is labelled an ablation, not a substitute.

## Data pipeline (`qalam-data`)

```bash
pip install -e ".[data]"          # fonttools + pyarrow + fsspec

qalam-data fonts --install        # 6 OFL Urdu fonts -> ~/.cache/qalam/fonts
qalam-data sources                # registry: role, licence, verification notes
qalam-data generate --count 5000 --out data/synth     # synthetic documents
qalam-data ingest unb --limit 100 --eval-set --out data/unb   # real benchmark
qalam-data ingest urdu_ocr_1m --limit 20000 --out data/lines  # real training lines
qalam-data ingest local --dir /scans/urdu --out data/my_scans # your own scans
qalam-data verify data/synth/manifest.jsonl
qalam-data stats data/synth
```

**Rendering uses Pillow's Raqm engine, not a headless browser.** Raqm *is*
HarfBuzz + FriBiDi — the shaping stack a browser uses for `dir="rtl"` — so the
Nastaliq ligatures and vertical stacking are identical, without a 400 MB Chromium
download per training worker. Two guards run before any label is emitted:

- **glyph coverage** via `fontTools` cmap: a missing glyph would render a `.notdef`
  box while the label still claimed the letter, teaching the model to read boxes;
- **clipping detection**: Nastaliq descends far below nominal line metrics, so the
  canvas is measured from real glyph bounds and grown when ink reaches an edge.

Layouts: wrapped lines, paragraphs, multi-column pages (right-to-left, headlines),
Markdown-tables, key/value forms, and code-switched lines (`COVID-19`, `Rs. 14,500/-`,
`2026ء`) — the cases that actually break Urdu OCR.

**Verified against real data.** Ingesting 100 manually annotated newspaper
paragraphs from the Urdu Newspaper Benchmark (ranged parquet reads, ~21 MB
transferred, no full download):

```
kept=100  blocked=0  labels_repaired=13  images_dropped=0
root_digest=5354627b3ae47815…
```

13 of 100 *published* annotations carried Arabic-keyboard or presentation-form
damage and were repaired — the encoding problem is real, not theoretical.

**Policy guardrails, enforced in code:** benchmark and evaluation-only sources
never reach training shards (`role:benchmark`, `role:eval_only` are counted and
reported), non-commercial licences require an explicit opt-in, and eval sets are
written as `images/ + references.jsonl` so "did anyone train on the test set?" is
answerable from the directory layout.

Splits hash the *source group*, never the row: every line from one article or book
page lands in exactly one split, and each manifest carries a root SHA-256 digest to
publish with a model card.

## Training (`qalam-train`)

```bash
pip install -e ".[train]"          # torch + transformers + peft + accelerate (+ trl for GRPO)

qalam-train check --data-root data/train       # split counts, skip reasons, char stats
qalam-train sft --data-root data/train --output-dir checkpoints/qalam-sft --dry-run
qalam-train sft --data-root data/train --output-dir checkpoints/qalam-sft --epochs 2
qalam-train grpo --data-root data/train --output-dir checkpoints/qalam-grpo   # needs trl
```

> **SFT blocker (honest):** the code trains and saves an adapter, but the
> Kaggle T4 + transformers-5 Qwen3.5 path is not production-stable. The
> validated artifact is the zero-shot per-line pipeline above, not an adapter.
> Before resuming, install the Qwen3.5 fast path (`fla-core` **and**
> `causal-conv1d` for sm_75) and convert `qaari-train` pages into line crops
> whose labels are aligned to the detected boxes.

Training is **line-level by design**. Real page crops are scarce, so datasets whose
name looks real (`qaari*`, `real*`) are repeated `--real-repeat` times (default 3)
in the train mix, and each real crop is pasted onto a white canvas with random
detector-like margins (`line_context`, on by default; disable with `--no-augment`).
Synthetic-only training teaches a tight, centered layout the segmenter never
produces, which is the second half of the Qaari out-of-domain failure.

The SFT path is LoRA on Qwen3.5-2B (or `Qwen/Qwen3-VL-2B-Instruct` as a fallback),
bf16 where the GPU supports it and fp16 on T4, gradient checkpointing, resumable
via `--resume-from`. The GRPO reward is `-CER` under the `eval` normalization, so
it optimizes the number the leaderboard reports. Heavy imports are lazy: `check`
and `--dry-run` run in a bare venv.

### Kaggle (T4×2)

`kaggle/benchmark.py` (Phase 3) and `kaggle/qalam_train.py` (Phase 4) are
self-contained, resumable Kaggle scripts; `kaggle/README.md` has the dataset and
metadata setup. The fine-tuned adapter is scored as the `qalam-ft` candidate.

## Layout

```
src/qalam_ocr/
├── normalization.py      Urdu canonicalization + label QA (stdlib)
├── metrics.py            CER/WER/chrF, loops, paired bootstrap (stdlib)
├── preprocess/           deskew, RTL layout segmentation, upscaling (numpy+Pillow)
├── data/                 fonts, renderer, degradation, QA, ingest, splits, shards
├── engine/               backend protocol + page pipeline
└── mcp_server/           MCP tools, schemas, compatibility shim
tests/                    410 tests: normalization, metrics, layout, pipeline, MCP, data, training, calibration
```

## Verify

```bash
pip install -e ".[dev]" && pytest -q      # 410 passed
ruff check src tests                      # clean
```

Font-dependent tests skip (rather than mock shaping) when the font cache is empty:
`qalam-data fonts --install` first.

Tests check behaviour that matters, not just smoke: `ھ` survives normalization, the `/`
or `-` in mixed text survives, presentation forms unfold, a 3° tilt is detected and
corrected, two-column pages come back right-column-first, and a real MCP `stdio`
subprocess handshake lists all five tools.

## Roadmap

1. **Phase 1 (done)** — canonicalization, metrics, layout preprocessing, MCP server, tests
2. **Phase 2 (done)** — real ingest (UNB, `urdu-ocr-1M`, page set, local pairs), 6-font Nastaliq renderer with coverage/clipping guards, degradations, QA gate, leakage-free splits + manifests, chat-format shards, licence/role policy
3. **Phase 3 (done for the architecture decision)** — page vs per-line at n=100: 33.9→25.7% CER on UNB-300, 42.9→19.3% on Qaari-400, both significant (`benchmarks/phase3-line-pipeline.md`). Qaari-0.1 remains out-of-domain on full pages; a fair line-level Qaari run is still open.
4. **Phase 4 (code done; adapter not shipped)** — LoRA SFT on real detector-shaped line crops mixed with synthetic lines, then GRPO with a CER reward. Do **not** train on whole pages: the measured page-level loop rate is the reason. The next concrete plan and consultation briefs are in [docs/sota-plan.md](docs/sota-plan.md).
5. **Phase 5** — merge/quantize (GGUF + mmproj), publish model card + benchmark, ship MCP release

Apache-2.0.
