# Clean-room Qalam OS models (Hugging Face release)

Clean-room Urdu OCR checkpoints published at:
https://huggingface.co/has-niz/qalam-urdu-ocr-cleanroom

The MCP server (`qalam-urdu-ocr`) exposes seven tools: `urdu_models`,
`urdu_normalize`, `urdu_format_text`, `urdu_score`, `urdu_ocr_image`,
`urdu_ocr_pdf`, and `urdu_ocr_batch`. Five model choices are registered:
`newsprint`, `docs`, `print`, `handwriting`, `newspaper`, plus `auto`.

## Published model files

Download these four files into one directory and point `QALAM_MODELS_DIR` at it:

| MCP model | File in the HF repo | Bytes | SHA256 | Training data / score |
| --- | --- | ---: | --- | --- |
| `docs` | `qalam-os-docs.pt` | 135,735,389 | `c29728b96f86b06bc7a1aa3bf7ecca8ad511eeea6c49eeb076cf86961cd6948a` | r6 clean-room high-res (64px, 335-class, MMU-OCR-21 CDLA-Permissive-1.0 + clean OFL synthetic lines; dev600 texts excluded). **2.6163% corpus CER** on balanced MMU dev600 text-disjoint (262 edits / 10,014 chars); **3.5109% CER / 369/600 exact** on clean OFL synthetic 600-line eval. Independent CPU re-runs reproduced both. |
| `print` | `qalam-1-print-v5-replay-70m.pt` | 280,595,453 | `13db19181fd779bb2ac016336d675faeeb9af3b48abb5c38d8e4d9d3376e95c7` | Qalam-1 print v5, 32% replay, 24k steps. **37.17% ALTO line CER** with the checkpoint-selection caveat; EasyOCR 44.81% was measured on a different held-out line subset — indicative, not paired. |
| `handwriting` | `qalam-2-handwriting-v2-70m.pt` | 280,595,453 | `2a7e39ce60d481c7c7e2984eefdf11c4db65fe2c5be3fddc3de9270207753f0c` | Qalam-2 handwriting v2. **40.08% NUST** (1,061 lines), **46.39% PUCIT** (1,241 lines) internal writer-disjoint CER; EasyOCR 46.51% was on a 200-line NUST sample — not paired. |
| `newspaper` | `qalam-3-newspaper-70m.pt` | 280,589,597 | `6ed6f6ea1c7af7cd1ae9173c608a36df67bc1d7c42c27c73bb1cdbe5277edb3b` | Qalam-3 newspaper. **33.53% beam / 34.84% greedy** on 200 newspaper val lines — **in-sample** per 2026-12-04 audit, not a held-out benchmark. |

Score caveats: `docs` r6 numbers are internal dev/synthetic evaluations, not locked-test results; `print` has checkpoint-selection contamination disclosed in [MODEL_SCORE_REPORT.md](MODEL_SCORE_REPORT.md); the `newspaper` 200-line evaluation pool was found in training on 2026-12-04, so its absolute score must not be quoted as held-out.

`newsprint` is the optional UTRNet-Large research backend (CC BY-NC-SA 4.0,
not clean-room/permissive). Its fine-tuned checkpoint and character LM remain
published at https://huggingface.co/has-niz/qalam-urdu-ocr (`utrnet-ft-step1000.pt`,
`charlm6.json`, `beam_params.json`). Point `QALAM_UTRNET_REPO` at the vendored
UTRNet code and `QALAM_UTRNET_CKPT` at the checkpoint to enable it.

## MCP usage

```bash
pip install "qalam-urdu-ocr[mcp,data,pdf]"
# Download the four clean-room weights from the HF repo above into ./models, then:
export QALAM_MODELS_DIR="$PWD/models"
export PYTHONPATH=src
python -m qalam_ocr.mcp_server
```

`QALAM_MODELS_DIR` resolves the standard filenames above; individual overrides are
`QALAM_MODEL_DOCS`, `QALAM_MODEL_PRINT`, `QALAM_MODEL_HANDWRITING`,
`QALAM_MODEL_NEWSPAPER`, and `QALAM_MODEL_NEWSPRINT` / `QALAM_UTRNET_CKPT`.
The `docs` backend reads checkpoint `img_h`/`img_w` metadata and uses adaptive
content width (default max 800). `auto` prefers `docs` for clean lines and
`newsprint`/`newspaper` for scanned newspaper input when installed.

## Evidence

Published in the HF repo under `evidence/`:

- `r6-balanced-600-text-disjoint.json`, `r6-verify-balanced600.json`
- `r6-clean-synth-600.json`, `r6-verify-cleansynth600.json`
- `qalam-os-mmu-pretrain-r6-highres.run-card.json`, `.result.json`, `.log`
- `dev600-excluded-texts.txt`, `charset-extra.txt`
- `mcp-all-models-results.json` (real stdio MCP check with all five models + `auto`
  and all seven tools; `docs` and `auto` transcribed `فہد نے کہا` exactly)
- `clean-synth-eval.parquet` (600-line clean OFL synthetic eval set)

Full retained evidence and detailed methodology: [MODEL_SCORE_REPORT.md](MODEL_SCORE_REPORT.md),
`data/evals/`, and `.ai/CEO_STATE.md`.

## Honest scope / SOTA caveat

These are internal clean-room measurements on public/permissive data, not a
locked-test certification, a commercial-clearance statement, or a SOTA claim.
The older UTRNet research pipeline scored **6.76% macro CER / 23.79% macro WER**
on the 829-block UNB benchmark (with layout-selection thresholds chosen on that
benchmark, disclosed in `docs/RESULTS.md`), while the UNB paper reports
Gemini-2.5-Pro at **3.2% CER / 13.3% WER**. The new r6 model reaches
**2.6163% CER** on the internal text-disjoint MMU dev600 line set and **3.5109%**
on clean OFL synthetic lines; that is a strong internal line-set result, but it
has **not** been evaluated on UNB-829 or a locked test set and uses different
data/metrics, so it is not directly comparable to those numbers.

Training data sources retain their own attribution/licences (MMU-OCR-21
CDLA-Permissive-1.0; ALTO historical corpus with attribution; NUST-UHWR CC BY
4.0; PUCIT-OHUL CC0; Noto Nastaliq OFL renders). No UTRNet/UTRSet or quarantined
Pro-descendant weights were used for the four clean-room checkpoints. The original
Qalam code is Apache-2.0; UTRNet-derived code/weights are CC BY-NC-SA 4.0 and
come with the separate research checkpoint.

## Local disk cleanup after backup

Published and verified on 2026-12-30:

- GitHub: https://github.com/HassanNizami/qalam-urdu-ocr (`main`)
- Hugging Face models: https://huggingface.co/has-niz/qalam-urdu-ocr-cleanroom
  (four `.pt` files: remote LFS SHA256 and byte sizes matched the manifest exactly)
- `newsprint` research checkpoint: https://huggingface.co/has-niz/qalam-urdu-ocr

The transient HF staging directory was removed. Local `data/` and `logs/` were left
untouched (repository rule). To free the remaining local project space after you are
satisfied with the remote copies, run from the repo root:

```bash
# Dry run: shows the ~63.8 GiB of ignored/untracked data + logs that would be removed.
# Tracked evidence under data/evals/ (~0.8 MiB) stays.
git clean -ndx -- data logs
git clean -fdx -- data logs

# Qalam scratch artifacts (model copies/eval intermediates, ~2.3 GiB) and small
# worker scratch copies (~0.4 GiB); the published evidence is already in the HF repo.
rm -rf ~/.deepai-code/scratch/qalam-os-artifacts
rm -rf ~/.deepai-code/scratch/qalam-urdu-ocr-*worker \
       ~/.deepai-code/scratch/qalam-urdu-ocr-research \
       ~/.deepai-code/scratch/qalam-test-tmp-mem2

# Optional: inspect cached Hugging Face downloads before clearing anything shared.
du -sh ~/.cache/huggingface/hub/*
```

Restore a working local MCP setup later with:

```bash
git clone https://github.com/HassanNizami/qalam-urdu-ocr.git
cd qalam-urdu-ocr
python -m venv .venv && .venv/bin/pip install -e ".[mcp,data,pdf]"
.venv/bin/hf download has-niz/qalam-urdu-ocr-cleanroom --include "*.pt" --local-dir data/models
export QALAM_MODELS_DIR="$PWD/data/models"
# optional newsprint (CC BY-NC-SA research backend):
# git clone https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition data/external/utrnet/repo
# .venv/bin/hf download has-niz/qalam-urdu-ocr utrnet-ft-step1000.pt --local-dir data/kaggle-push/ft-ckpt
```
