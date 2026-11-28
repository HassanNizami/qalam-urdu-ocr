# Product and research plan (handover, 2026-11-28)

## What ships now

| artefact | state | licence | number |
|---|---|---|---|
| `HassanNizami/qalam-urdu-ocr` (GitHub) | live, `main` | MIT code + NOTICE | - |
| `has-niz/qalam-urdu-ocr` (HF) | live | CC BY-NC-SA 4.0 (derived from UTRNet) | 6.76 CER / 23.79 WER on 829 UNB |
| MCP server (`qalam-urdu-ocr`) | live | MIT | registry + `UtrnetBackend` + router v0 |
| owned recogniser (timm HRNet + BiLSTM + CTC) | code complete, untrained | Apache-2.0 stack | target 7-9 CER |

## Measured results (829 UNB paragraphs, macro)

```
greedy default                        11.11 CER
greedy + gap 0.08                     10.53
+ aspect-preserving preprocessing     10.45
+ CTC beam + char LM                   8.65
+ in-domain fine-tune (step 1000)      7.24 / 25.57 WER
+ 3-variant layout selector            6.76 / 23.79 WER   <- released
continuation to step 2000              6.97 / 27.50 WER   <- worse, rejected
```

## Closed routes (do not re-run)

- Per-gap boundary perceptron: -0.09 WER.
- Word-lexicon re-segmentation (16.5k lexicon, 179k bigrams): best -0.07 WER at +0.02 CER.
- Full re-segmentation from scratch: CER 8.3 (worse than 7.2).
- 2B VLMs zero-shot (Qwen3.5-2B 29.36 CER, Qwen3-VL-2B 48.25 CER).
- Fine-tuning longer on the noisy mined pool: test got worse while dev improved (overfit).

## Fable's verdict (architecture consult, 2026-11-28)

- 2-of-3 SOTA in 120 T4-hours is not realistic. Pick newspaper (primary) + documents (secondary); drop handwriting.
- Bound: the ~10k clean real lines are UTRSet (CC BY-NC), so a permissive model cannot use them. Permissive-only floor 7-9 CER; with ~10k clean permissive real lines 5.5-6.5; <=6 about 25 %.
- Lever ranking: word-lexicon decoding > teacher pseudo-labels > input height 48/64 > more synthetic renders > attention decoder.
- Dev set must be hand-verified; the 829 should be run once at the end (it has already steered several choices).

## Data inventory

| corpus | size | licence | usable for MIT model? |
|---|---|---|---|
| urdu-ocr-1M Nastaliq | 499,845 renders | MIT | yes |
| UTRSet-Real / Synth | 10,234 / ~20k | CC BY-NC | no |
| mined newspaper lines | 24,771 | ours (labels) | yes (2,172 labels repaired for merged words) |
| UrduDoc | 478 pages + boxes | free, by agreement | boxes yes |
| UNHD / NUST / PUCIT | handwriting | research terms | no for commercial |
| Digital Library of India | 32k books | public domain | scans only, no transcripts |

That last row is the 10k-line problem: there is no public clean permissive Urdu newspaper *transcript* corpus. Buy it (~$0.05-0.15/line) or label it.

## Blocked / next commands

```
# 1. owned pretraining (queued, needs GPU quota)
kaggle kernels status hassannizami2012/qalam-owned-pretrain
# 2. then fine-tune + evaluate
python kaggle/owned_finetune.py --init /kaggle/working/hrnet_pretrain.pt \
    --pool-jsonl <pool> --utrset-dir <utrset> --steps 2000 --out best.pt
python kaggle/owned_eval.py --checkpoint best.pt --limit 829 --out utrnet-829-owned.json
# 3. borrowed-model fine-tune on repaired labels (optional, research tier)
#    use data/train-lines/qaari-lines-clean-m1.0/labels instead of the originals
```

## Licence posture

- Newspaper checkpoint: CC BY-NC-SA 4.0, research only. Commercial use needs written permission from the UTRNet authors (email drafted in this thread).
- Owned checkpoints: Apache-2.0 stack + MIT data; sellable once trained and once the fonts behind urdu-ocr-1M are confirmed.
- MCP server: MIT; safe to sell with an owned checkpoint.
