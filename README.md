# Qalam Urdu OCR

Toolkit for building and shipping a **2B-parameter Urdu (Nastaliq) OCR system** — plus the
evaluation, layout handling and MCP server it needs to be usable, not just a checkpoint.

**Status: Phase 1 complete.** The GPU-free foundation is implemented and tested
(149 tests). Model fine-tuning (Qwen3.5-2B LoRA/GRPO on Kaggle T4×2) lands in later
phases; until weights exist, the OCR tools answer with an actionable error instead
of a traceback.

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

## Safety and defaults

- **Remote fetching is off** — `urdu_ocr_image` refuses `http(s)` URLs unless
  `allow_remote=true` or `QALAM_ALLOW_REMOTE=1`.
- `QALAM_ALLOWED_ROOTS` confines file access to listed directories (`:`-separated).
- Scores are always reported per preset; `lenient` is labelled an ablation, not a substitute.

## Layout

```
src/qalam_ocr/
├── normalization.py      Urdu canonicalization + label QA (stdlib)
├── metrics.py            CER/WER/chrF, loops, paired bootstrap (stdlib)
├── preprocess/           deskew, RTL layout segmentation, upscaling (numpy+Pillow)
├── engine/               backend protocol + page pipeline
└── mcp_server/           MCP tools, schemas, compatibility shim
tests/                    149 tests: normalization, metrics, layout, pipeline, MCP
```

## Verify

```bash
pip install -e ".[dev]" && pytest -q      # 149 passed
ruff check src tests                      # clean
```

Tests check behaviour that matters, not just smoke: `ھ` survives normalization, the `/`
or `-` in mixed text survives, presentation forms unfold, a 3° tilt is detected and
corrected, two-column pages come back right-column-first, and a real MCP `stdio`
subprocess handshake lists all five tools.

## Roadmap

1. **Phase 1 (done)** — canonicalization, metrics, layout preprocessing, MCP server, tests
2. **Phase 2** — real-data ingest (UNB, UTRSet-Real, UPTI 2.0, `urdu-ocr-1M`) + Chromium Nastaliq synthetic generator
3. **Phase 3** — baseline benchmark: `Qaari-0.1` vs Qwen3.5-2B vs TrOCR on held-out real Urdu
4. **Phase 4** — Qwen3.5-2B 16-bit LoRA SFT → full pages → GRPO with a CER reward
5. **Phase 5** — merge/quantize (GGUF + mmproj), publish model card + benchmark, ship MCP release

Apache-2.0.
