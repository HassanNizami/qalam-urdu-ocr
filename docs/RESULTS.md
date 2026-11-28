# Results

All numbers below are from one run of the released checkpoint (step 1000) on the 829
UNB newspaper blocks, scored with the project's JIWER-compatible normalisation, macro
averaged per block. Artefacts: `data/kaggle-push/ft829-out3/utrnet-829-ft.json` and
`journal-829-ft.jsonl`.

## Headline

| metric | value |
|---|---|
| macro CER, released checkpoint alone | 7.24 % |
| macro WER, released checkpoint alone | 25.57 % |
| macro CER, + 3-variant layout selection | **6.76 %** |
| macro WER, + 3-variant layout selection | **23.79 %** |
| length ratio | 0.943 |
| latency | 1.86 s/block on one T4 |

## Distribution over the 829 blocks

| | p10 | p25 | p50 | p75 | p90 | best | worst |
|---|---|---|---|---|---|---|---|
| CER | 2.8 | 3.7 | 5.2 | 7.8 | 15.9 | 1.3 | 58.2 |
| WER | 15.5 | 19.7 | 24.7 | 30.2 | 36.4 | 9.0 | 63.6 |

674 of 829 blocks are under 10 % CER; 381 are under 5 %; 6 are above 30 %.

## Comparison (same benchmark, from the UNB paper)

| system | CER | WER |
|---|---|---|
| Gemini-2.5-Pro (frontier VLM) | 3.2 % | 13.3 % |
| **this pipeline** | **7.24 %** | **25.57 %** |
| TrOCR (best classical baseline in the paper) | 15.9 % | 42.2 % |
| Kraken | 22.1 % | 55.8 % |
| EasyOCR | 24.6 % | 80.2 % |
| UTRNet, published run | 30.6 % | 60.2 % |

## Error decomposition

- Characters only (spaces stripped on both sides): 5.56 % CER.
- Space placement: 1.68 points of the 7.24.
- With word boundaries copied from the reference (oracle, an upper bound, **not a result**):
  9.6 % WER. This identifies word segmentation, not glyph reading, as the dominant
  remaining error mass for a 47 M CTC recogniser.
