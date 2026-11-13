# Phase 3 baseline — first pass (Kaggle T4, n=20/set)

> Historical first pass. The n=100 page-vs-per-line comparison in
> [`phase3-line-pipeline.md`](phase3-line-pipeline.md) supersedes this for the
> architecture decision; this file is kept because it is the run that exposed the
> whole-page loop problem.

Real run, not a mock: Kaggle script kernel `hassannizami2012/qalam-urdu-ocr-baseline-benchmark`,
Nvidia T4, fp16, `unb-300` and `qaari-400`, first 20 images per set. Evaluation preset
`eval` (Urdu canonicalization), paired bootstrap 95% CIs. Eval-set digests:
`2ae1e541…` (`unb-300`), `…` (both sets, see `benchmark.json`).

| model | eval set | n | CER % | 95% CI | WER % | chrF | len ratio | repeat % | halluc % | s/img |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **qwen35-2b** | unb-300 | 20 | **34.87** | 21.36–52.91 | 67.74 | 0.572 | 1.027 | 25.87 | 10.00 | 18.40 |
| **qwen35-2b** | qaari-400 | 20 | **35.92** | 23.46–49.98 | 61.36 | 0.576 | 1.041 | 36.12 | 5.00 | 30.64 |
| qwen3vl-2b | unb-300 | 20 | 38.67 | 27.05–54.42 | 80.33 | 0.510 | 1.056 | 28.10 | 5.00 | 21.81 |
| qwen3vl-2b | qaari-400 | 20 | 86.20 | 70.24–103.23 | 141.26 | 0.195 | 1.099 | 84.99 | 40.00 | 41.11 |
| qwen25vl-3b | unb-300 | 20 | 46.53 | 31.29–64.37 | 69.84 | 0.539 | 1.104 | 32.75 | 15.00 | 26.70 |
| qwen25vl-3b | qaari-400 | 20 | 44.10 | 31.50–58.60 | 74.04 | 0.475 | 0.968 | 39.45 | 10.00 | 39.18 |
| qaari | unb-300 | 20 | 386.79 | 159.95–664.98 | 284.32 | 0.012 | 1.075 | 25.03 | 75.00 | 38.83 |
| qaari | qaari-400 | 20 | 216.31 | 127.80–333.58 | 221.23 | 0.060 | 1.140 | 51.02 | 80.00 | 62.09 |

Paired comparisons (image-level bootstrap, n=10000): qwen35-2b vs qwen25vl-3b on
qaari-400 is +8.2 CER points, p=0.275, CI −6.1 to +23.6; qwen35-2b vs qwen3vl-2b on
unb-300 is +3.8 points, p=0.723. **No pairwise difference is significant at n=20** —
the first pass ranks models, it does not prove a winner.

## What this run actually shows

- **Qwen3.5-2B is the strongest full-page zero-shot base** on both sets (CER ~35%),
  ahead of Qwen3-VL-2B and Qwen2.5-VL-3B. That supports the Phase 4 base choice.
- **Repetition and hallucination are the real problem, not just CER.** 26–85%
  repetition and 5–40% hallucination on full pages is why the calibrated
  confidence/abstention feature exists: a page can look plausible and still loop.
- **Qaari-0.1 collapses out of domain.** Its adapter card says it was trained on
  10k *synthetic line images* (14–40 pt, five Nastaliq fonts) on an
  `unsloth/Qwen2-VL-2B-Instruct-unsloth-bnb-4bit` base. We evaluated full newspaper
  pages with its published prompt on an fp16 `Qwen/Qwen2-VL-2B-Instruct` base. The
  transliteration loops (e.g. Roman "Barar-e 92 nizam pakistan…") are the expected
  out-of-domain failure, not a claim that Qaari is a bad line OCR model. **A fair
  Qaari comparison must use line-level images and its own base/precision** — the
  `qaari-test` split is the right next run.

## Reproduce

```bash
# Kaggle: attach hassannizami2012/qalam-urdu-ocr-source + ...-eval, T4, internet
python kaggle/benchmark.py                       # first pass (limit 20)
QALAM_BENCH_LIMIT=all python kaggle/benchmark.py # full sets (long; resumable)
```

Artifacts: `runs/benchmark.md`, `runs/benchmark.json`, and per-sample
`*.predictions.jsonl` (resume-safe). Full JSON is in `phase3-baseline.json`.
