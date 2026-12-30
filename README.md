# Qalam Urdu OCR

[![Model on Hugging Face](https://img.shields.io/badge/model-has--niz%2Fqalam--urdu--ocr-yellow)](https://huggingface.co/has-niz/qalam-urdu-ocr)
[![Clean-room models](https://img.shields.io/badge/models-has--niz%2Fqalam--urdu--ocr--cleanroom-blue)](https://huggingface.co/has-niz/qalam-urdu-ocr-cleanroom)

A hardware-friendly Urdu (Nastaliq) OCR pipeline for printed newspaper text: a
line segmenter, a UTRNet-Large recogniser fine-tuned on our own line crops, and a
CTC prefix beam search with a character language model. It runs on one T4 GPU, or on
CPU at lower speed.

## Quickstart

Install with `pip install -e .` and `pip install -e ".[mcp]"`, run the MCP server against a
checkpoint, or score the UNB benchmark from the CLI. Step-by-step commands are in
[QUICKSTART.md](QUICKSTART.md). Data and licence attribution are in [CREDITS.md](CREDITS.md).

The MCP server exposes `urdu_models` (inventory of every configured model),
`urdu_ocr_image` / `urdu_ocr_pdf` / `urdu_ocr_batch` with `model` in
`newsprint`, `docs`, `print`, `handwriting`, `newspaper` or `auto`, plus
`urdu_normalize`, `urdu_format_text` and `urdu_score`. See [QUICKSTART.md](QUICKSTART.md)
for checkpoint environment variables and the model table.

The research checkpoint is CC BY-NC-SA 4.0 and is not for commercial use.

## Clean-room line models (HF: `has-niz/qalam-urdu-ocr-cleanroom`)

Four permissive clean-room checkpoints are published for the MCP server's
`docs`, `print`, `handwriting`, and `newspaper` models; download the files into
one directory and set `QALAM_MODELS_DIR` to it. Details, hashes, evidence and
MCP setup are in [docs/CLEANROOM_MODELS.md](docs/CLEANROOM_MODELS.md).

| MCP model | HF file | Score | Evidence |
| --- | --- | --- | --- |
| `docs` | `qalam-os-docs.pt` | **2.6163%** internal MMU dev600 (text-disjoint) CER; **3.5109%** clean 6-font OFL synthetic CER, **369/600 exact** | r6 clean-room high-res (64px); internal dev/synthetic only, not a locked test; independent CPU re-runs matched |
| `print` | `qalam-1-print-v5-replay-70m.pt` | **37.17%** ALTO line CER (checkpoint-selection caveat; EasyOCR 44.81% was measured on a different held-out line subset — indicative, not paired) | `data/models/MANIFEST.json` |
| `handwriting` | `qalam-2-handwriting-v2-70m.pt` | **40.08%** NUST (1,061 lines) / **46.39%** PUCIT (1,241 lines) internal writer-disjoint CER; EasyOCR 46.51% was on a 200-line NUST sample — not paired | `data/models/MANIFEST.json` |
| `newspaper` | `qalam-3-newspaper-70m.pt` | **33.53%** beam / **34.84%** greedy on 200 newspaper val lines — **in-sample** per 2026-12-04 audit (not a held-out benchmark) | `data/models/MANIFEST.json`; `data/evals/news-headline-insample-2026-12-04.json` |

`newsprint` remains the optional CC BY-NC-SA research UTRNet backend whose
checkpoint and character LM are at
https://huggingface.co/has-niz/qalam-urdu-ocr.

## What works today

| Setup | Benchmark | CER % | WER % | Status |
| --- | --- | ---: | ---: | --- |
| Qalam pipeline: released checkpoint + CTC beam + char LM, with 3-variant layout selection | 829 UNB blocks, macro | **6.76** | **23.79** | Works. The selector thresholds were chosen on this benchmark (disclosed in [docs/RESULTS.md](docs/RESULTS.md)). |
| Released checkpoint: CTC beam + char LM, no layout selection | 829 UNB blocks, macro | 7.24 | 25.57 | Works. |
| Clean-line ceiling: beam search | 294 UTRSet-Real lines | 4.68 | not reported | Line-level only, not a page result. |
| Owned model (own pretrain + fine-tune) | 829 UNB blocks, greedy | 90.71 | not reported | under development, 90.71 CER - do not use |

## Results

Evaluation on the 829 UNB newspaper blocks, macro-averaged per block, using the
project's scoring protocol.

| System | CER % | WER % | Source |
| --- | ---: | ---: | --- |
| **Qalam pipeline** (UTRNet-Large fine-tuned, step 1000 + CTC beam + char LM) | **7.24** | **25.57** (computed from the step-1000 829-block journal, JIWER-compatible normalisation) | measured here |
| TrOCR | 15.9 | 42.2 | UNB paper |
| Kraken | 22.1 | 55.8 | UNB paper |
| EasyOCR | 24.6 | 80.2 | UNB paper |
| UTRNet, published run | 30.6 | 60.2 | UNB paper |
| Gemini-2.5-Pro | 3.2 | 13.3 | UNB paper |

Other measurements:

- Length ratio (hypothesis / reference): 0.943.
- Speed: 1.86 s per block on one T4.
- Clean-line ceiling on 294 UTRSet-Real lines: 4.68 % CER with beam search, 5.55 % greedy.

**This pipeline is not SOTA; frontier VLMs are stronger.** Gemini-2.5-Pro is better on both CER and WER
in the UNB paper's numbers. This pipeline is a small, local, auditable alternative,
not a leaderboard entry.

## Reproduce the 829-block evaluation

Requirements: Python 3.10+, PyTorch with CUDA (T4) or CPU, the UTRNet repository
under `data/external/utrnet/repo`, and the UNB 829-block set under
`data/eval/unb-829/` (not redistributed; obtain it from the UNB release).

```bash
# Install the pipeline (from the repo root)
pip install -e .

# Point the evaluator at the UTRNet code and the fine-tuned checkpoint
export QALAM_UTRNET_REPO=$PWD/data/external/utrnet/repo
export QALAM_UTRNET_CKPT=$PWD/data/kaggle-push/ft-ckpt/utrnet-ft-step1000.pt
export PYTHONPATH=src

# 829 blocks, CTC beam search with the frozen parameters and char LM
python kaggle/utrnet_eval.py \
  --references data/eval/unb-829/references.jsonl \
  --limit 829 --batch 16 --device cuda \
  --beam-config data/lm/beam_params.json \
  --journal logs/utrnet-journal829.jsonl \
  --out logs/utrnet-829.json
```

Frozen decode parameters (`data/lm/beam_params.json`): CTC prefix beam search,
`alpha=0.2`, `beta=0.0`, `beam=25`, LM `data/lm/charlm6.json`. Pass `--device cpu`
for the CPU path. Omit `--beam-config` to use greedy decoding. The run journals each
block, so an interrupted run resumes on the next invocation.

## Pipeline

```
page ─► segmenter ─► line crops ─► CTC recogniser ─► beam + char LM ─► text
        (RTL line     (height 32,    (UTRNet-Large,     (prefix beam,     (joined
         detection)    aspect kept)   fine-tuned)        alpha 0.2, beam 25) by line)
```

- **Segmenter:** `src/qalam_ocr/preprocess/layout_rtl.py` finds right-to-left text
  line bands and crops them.
- **Recogniser:** UTRNet-Large (HRNet + BiLSTM + CTC), fine-tuned from the released
  weights on our line crops (`kaggle/qalam_utrnet_ft.py`).
- **Decoder:** `src/qalam_ocr/ctc_beam.py` (prefix beam search) with an order-6
  character LM (`src/qalam_ocr/lm.py`).

## Hardware

- Model: 47.3M parameters.
- Speed: about 1.9 s per newspaper block on one T4 (1.86 s measured over 829 blocks).
- CPU: the evaluator runs on CPU (`--device cpu`), slower but without a GPU.

## Licences

- **Pipeline code** (`src/`, `tests/`, and the rest of non-derived `kaggle/` files): Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Derived from UTRNet**, CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike):
  `kaggle/utrnet_eval.py`, `kaggle/qalam_utrnet_ft.py`, UTRNet's model code, the UTRNet-Large
  weights, and the fine-tuned checkpoint. These are research-only, non-commercial and
  ShareAlike, with attribution. This repository does not relicense them; any redistribution
  of the fine-tuned checkpoint must keep the same terms. See [NOTICE](NOTICE).
- **UTRSet-Real / UTRSet-Synth**: CC BY-NC-SA 4.0 (per the upstream README). Any model
  trained on them inherits the non-commercial and ShareAlike terms.

## Citation

If you use this pipeline or its numbers, cite UTRNet and the UNB benchmark:

```bibtex
@inproceedings{rahman2023utrnet,
  title     = {UTRNet: High-Resolution Urdu Text Recognition in Printed Documents},
  author    = {Rahman, Abdur and Ghosh, Arjun and Arora, Chetan},
  booktitle = {Document Analysis and Recognition -- ICDAR 2023},
  publisher = {Springer},
  pages     = {305--324},
  year      = {2023},
  doi       = {10.1007/978-3-031-41734-4_19}
}

@misc{arif2026press,
  title        = {From Press to Pixels: Evolving Urdu Text Recognition},
  author       = {Arif, Samee and Farid, Sualeha},
  howpublished = {LREC 2026; arXiv:2505.13943},
  year         = {2026},
  note         = {Benchmark dataset: ULRs/Urdu-Newspaper-Benchmark}
}
```

## Known limitations

- **Space placement:** of the 7.24 % CER, 1.68 points are word-boundary (space) errors.
- **Character errors:** 5.56 points of the 7.24 % CER are character substitutions,
  insertions and deletions.
- **Word boundaries, analysis only:** perfect word boundaries would give 9.6 % WER.
  This is an error analysis, not a result.
- **No gold line boxes:** lines come from the heuristic segmenter; there are no
  annotated line boxes to score it against.
- **Noisy training labels:** the fine-tuning lines were mined from newspaper text, and
  about 22 % of them are noisy.
- **Possible dropped content:** 30 of the 829 blocks are flagged by the diagnostic
  (`suspect_dropped`). They are still scored.
- **Beam tuning:** the beam parameters were chosen on 60 dev-split blocks, not on the
  829.
- **Not a substitute for review:** outputs are for research and triage; a human must
  check anything that matters.

## Keywords and citation

Urdu OCR · Nastaliq OCR · Urdu newspaper OCR · Urdu text recognition · CTC beam search ·
character language model · UTRNet · UNB benchmark · low-resource OCR · offline OCR.

- `CITATION.cff` gives the software citation plus the UTRNet (ICDAR 2023) and UNB (LREC 2026) references.
- `llms.txt` is a compact machine-readable summary for search engines and AI crawlers.
- Weights and language model: https://huggingface.co/has-niz/qalam-urdu-ocr
- Benchmark: https://huggingface.co/datasets/ULRs/Urdu-Newspaper-Benchmark

## Ablation (829 blocks, macro CER)

| configuration | CER | note |
|---|---|---|
| greedy, default layout | 11.11 % | shipped default in earlier versions |
| greedy, line gap 0.08 | 10.53 % | fewer merged lines |
| + aspect-preserving preprocessing | 10.45 % | no 400 px squeeze before padding |
| + CTC beam + character LM | 8.65 % | alpha 0.2, beta 0.0, beam 25 |
| + in-domain fine-tune (step 1000) | 7.24 % | released checkpoint, 25.57 % WER |
| + 3-variant layout selection, beam | **6.76 %** | 23.79 % WER; selector thresholds were chosen on this benchmark, disclosed |
| 3-variant layout selection, greedy | 9.41 % | test-tuned; not the headline |

## Pipeline

```
page image
  -> RTL projection line segmenter (CPU, ~2 ms/page)
  -> line crops: mirror, height 32, keep aspect, pad to the block width
  -> UTRNet-Large CTC recogniser (47.3 M parameters)
  -> CTC prefix beam search (beam 25) + order-6 character language model
  -> lines stitched with newlines -> transcript
```
