# Phase 3: page decoding vs segmentation → per-line (T4, n=100/set)

Same base model (`Qwen/Qwen3.5-2B`), same prompt, same 100 images per set. The
only change is the front end: `qwen35-2b` sends the whole page in one decode;
`qwen35-2b-lines` deskews, segments RTL line boxes, filters thin rules/graphics,
and decodes each line with a 192-token cap and a mild repetition penalty.

| model | eval set | n | CER % | 95% CI | CER sorted % | order gap % | WER % | chrF | repeat % | halluc % | s/img |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **qwen35-2b-lines** | unb-300 | 100 | **25.74** | 23.68–28.18 | 14.70 | 11.04 | 58.40 | 0.583 | 5.26 | 1.00 | **5.96** |
| qwen35-2b | unb-300 | 100 | 33.94 | 26.16–43.51 | 22.53 | 11.41 | 63.32 | 0.577 | 21.22 | 8.00 | 14.74 |
| **qwen35-2b-lines** | qaari-400 | 100 | **19.27** | 15.35–23.16 | 13.93 | 5.35 | 35.39 | 0.706 | 14.25 | 10.00 | **10.30** |
| qwen35-2b | qaari-400 | 100 | 42.94 | 35.27–50.89 | 31.60 | 11.33 | 68.87 | 0.542 | 40.47 | 14.00 | 30.45 |

Order gap is page CER minus **multiset CER** (the order-insensitive lower bound
from character counts). It isolates reading-order error from recognition error.

## Paired comparisons (image-level bootstrap on CER, n=10000)

| eval set | better | vs | delta CER | p | 95% CI |
| --- | --- | --- | --- | --- | --- |
| qaari-400 | qwen35-2b-lines | qwen35-2b | +0.2366 | 0.0002 | +0.1654 to +0.3124 |
| unb-300 | qwen35-2b-lines | qwen35-2b | +0.0820 | 0.0466 | +0.0012 to +0.1762 |

A positive delta means the page model errs more. Both improvements are
significant; the UNB interval is just above zero, so it is a smaller but real win.

## What changed, and what almost broke it

- **First line run looked catastrophic on UNB: 91.1% CER.** The segmenter had
  emitted 5–9 px rule/underline regions (median region height 5 px vs 41 px for
  real lines); the model answered those crops in chat mode ("یہاں آپ کے سوال کا
  جواب ہے…"). Dropping regions outside 0.5–2.5× the page median height, plus a
  width ≥ 1.2×height check, fixed it: 25.7% CER, 1% hallucination.
- **Line-level decoding cuts repetition from 21–40% to 5–14%** by bounding the
  sequence. This is the failure the page-level baseline was hiding.
- **Speed improves too**: 5.96 s/page on UNB and 10.3 s/page on qaari-400, vs
  14.7 and 30.5 s/page. Shorter sequences and fewer looped tokens.

## Reproduce

```bash
# Kaggle: attach wheel + eval dataset, T4, internet
QALAM_BENCH_MODELS=qwen35-2b,qwen35-2b-lines QALAM_BENCH_LIMIT=100 \
  python kaggle/benchmark.py
```

Artifacts: `phase3-line-pipeline.json`, per-sample `*.predictions.jsonl`.

## Shipping note

The model shipped from this run is **`qwen35-2b-lines`** (the measured row above).
`qwen35-2b-lines-fast` (64 px lines, width-sorted 8-crop batches, 128-token cap,
loop stripping) is an optimization candidate for the next GPU run; it is **not**
included in these numbers. Do not quote it until it has been measured on the
same n=100 slices.
