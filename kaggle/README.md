# Kaggle runs — baseline benchmark and Phase 4 fine-tuning

Two self-contained, resumable Kaggle scripts:

| Script | Purpose | GPU |
| --- | --- | --- |
| `benchmark.py` | Phase 3: score every candidate on the locked eval sets, write a leaderboard with paired bootstrap CIs | T4 (1×) |
| `qalam_train.py` | Phase 4: LoRA SFT of Qwen3.5-2B, then score the adapter | T4×2 |

Both are jupytext percent-cell files (`# %%`). You can paste them into a notebook
cell-by-cell or run them as Kaggle *scripts*. `kernel-metadata.json` is a template
for `kaggle kernels push` (replace `YOUR_KAGGLE_USER`).

## 1. Upload the data as a Kaggle dataset

The repo's `qalam-data/` directory (or the subset you need) must be attached as a
Kaggle dataset named `qalam-data`:

```
qalam-data/
├── eval/unb-300/{references.jsonl,images/,manifest.jsonl}
├── eval/qaari-test/...
└── train/synth20k/{labels/,train/,val/,test/}
    train/qaari-train/...
```

The scripts symlink `/kaggle/input/qalam-data` to `./data`, so the same commands
work locally and on Kaggle.

## 0. Get the repo onto the Kaggle box

The scripts run from the **repo root** (they call `pip install -e .` and
`python -m qalam_ocr...`). On Kaggle either clone the repo into
`/kaggle/working` and `cd` into it, or upload it as a private dataset. The
`qalam-data` dataset is separate so it can be versioned independently.

## 2. Benchmark (Phase 3)

```bash
# in a Kaggle notebook with GPU + internet, from the repo root
pip install -e ".[bench,transformers]"
python kaggle/benchmark.py
```

`tesseract` is deliberately not in the default list: a stock Kaggle image has no
`tesseract-ocr-urd` traineddata. Install it first if you want that baseline row.

The first real pass (T4, 20 images/set) is recorded in
[`../benchmarks/phase3-baseline.md`](../benchmarks/phase3-baseline.md):
Qwen3.5-2B ~35% CER, and Qaari-0.1 collapsing on full pages because it was
trained on synthetic line images — a line-level `qaari-test` run is the fair
comparison. Use `QALAM_BENCH_LIMIT=all` for the full sets.

Outputs:

```
/kaggle/working/runs/*.predictions.jsonl   # per-sample, resumable
/kaggle/working/runs/benchmark.md          # leaderboard
/kaggle/working/runs/benchmark.json        # full report + paired comparisons
```

Candidate keys: `qwen35-2b`, `qwen3vl-2b`, `qwen25vl-3b`, `qaari`, `tesseract`,
and `qalam-ft` when `QALAM_FT_ADAPTER` is set.

## 3. Fine-tune (Phase 4)

```bash
pip install -e ".[train,bench,data]"
python kaggle/qalam_train.py
```

The trainer writes a LoRA adapter to `/kaggle/working/qalam-lora` and scores it as
`qalam-ft` on `unb-300` and `qaari-test`.

### T4 notes

- T4 is sm_75: **fp16**, not bf16. The config sets `bf16: false` and
  `QALAM_BENCH_DTYPE=fp16`.
- Kaggle sessions are ~12 h with a weekly GPU quota. Every stage is resumable:
  `qalam-train sft --resume-from <checkpoint>` and `qalam-bench run` skips uids
  already present in the predictions file.
- Base-model download needs internet on the first run; cache it as a Kaggle
  dataset afterwards to avoid re-downloading.
- If `Qwen/Qwen3.5-2B` is unavailable, set `QALAM_BASE_MODEL=Qwen/Qwen3-VL-2B-Instruct`
  (the registry's `qwen3vl-2b` fallback).

## 4. What to publish

- `runs/benchmark.md` — the honest leaderboard (CER/WER/chrF + CIs + repetition
  and hallucination rates, raw *and* eval presets).
- `qalam-lora/` — adapter + processor; merge/quantize to GGUF in Phase 5.
- The eval-set `root_digest` from each `manifest.jsonl.sha256` — publish it with the
  model card so the comparison is reproducible.
