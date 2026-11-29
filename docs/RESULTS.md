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

## Negative result: more fine-tuning hurt

Extending the in-domain fine-tune from 1,000 to 2,000 steps improved the held-out
mined-line dev CER (13.38 % -> 11.97 %) but degraded the benchmark: 6.97 % CER /
27.50 % WER versus 6.76 / 23.79 at step 1000 (same 3-variant decode, artefact
`data/kaggle-push/ft2-eval/utrnet-829-ft2.json`). The extra steps overfit the noisy
mined labels (~22 % transcript error). The released checkpoint stays step 1000.

## Negative result: word-lexicon re-segmentation is exhausted

Keeping decoded characters fixed and re-deciding spaces with a 16.5k-word lexicon +
179k word bigrams (`kaggle/word_resegment.py`) does not improve the benchmark: across
lambda-space {0.25, 0.5, 1.0} and lm-weight {0, 0.5, 1.0} the best macro WER is 23.721
versus 23.789 baseline (-0.07) at a CER cost of +0.02. Together with the per-gap
perceptron (-0.09), the space-repair route is closed; the recoverable mass is in
characters (5.56 CER) and label quality, not post-hoc boundary repair.

## Owned model, first real run: collapse (2026-11-29)

```
fine-tune 1200 steps on 18,062 mined lines, val 200 mined lines
  val line CER 41.17 (step 500) -> 36.22 (step 1000, best) -> 36.38 (1200)
829 UNB evaluation (greedy)
  macro CER 90.71, macro WER 99.75, len_ratio 0.101, 0.15 s/block
```

Diagnosis: this is **model quality**, not the page pipeline.
- The in-domain line-level val already sat at 36 % CER, so the model cannot read real scans even
  where segmentation is not involved. UTRNet-supervised fine-tuning reached 13.4 % on the same kind
  of data.
- The page path does pass sane line counts (layout probe: 7-21 line regions on five UNB pages), so a
  segmentation bug is not the primary cause of 90 %.
- len_ratio 0.101 means it emits about a tenth of the reference characters: the CTC head collapses to
  blanks on out-of-domain scans.

Root causes, ranked: (1) pretrain was only ~8,300 steps at 18.42 % render CER - too weak a backbone;
(2) fine-tune was 1,200 steps at batch 8 (~9,600 samples), too little to adapt; (3) the render-to-scan
shift is exactly the risk Fable flagged.

Next: pretrain v2 with the full 499,845-row Nastaliq set, 20k steps, and a real-scan val slice so the
collapse is visible during training, then fine-tune again. Do not ship this checkpoint.
