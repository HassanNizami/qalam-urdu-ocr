# Actual converted ALTO split and lineage correction

**Corrected 2026-12-07.** The previous version of this file did not describe the preserved converted runs. Executable drivers and the retained `data/evals/print-book2-leak-2026-12-03.json` kernel-log correction establish the split below. Printed driver output and retained row counts take precedence over repository layout or stale prose.

Source repository: `jugaadcolab/TrainingData`, nine raw scanned Urdu book volumes with JPG/ALTO pairs. The source checkout is `data/alto-src/`; conversion is `kaggle/alto_lines.py`. Historical commit names `f275e1a`/`347cc29` are documented claims, **not cryptographic bindings to the executed Kaggle clones**.

## Actual eight-book converted split

The drivers sort converted book directory names and reserve the last `max(1, round(0.2 * n_books))` for validation. Eight books produced rows:

| Book | Actual role |
| --- | --- |
| `amrul_lughat_1891` | train |
| `azad_naseehat_1917` | train |
| `darbar_e_akbari_1922` | train |
| `fasana_ajaib_1864` | train |
| `hikayat_i_hind_1875` | train |
| `khatun_1906_3_4` | train |
| `mha_aab_e_hyaat_1913` | validation / repeated checkpoint selection |
| `vqait_e_hind_1864` | validation / repeated checkpoint selection |

The converted pools contain **5,196 training rows** and **3,709 validation rows**. The validation rows comprise **3,234 `mha`** and **475 `vqait`** lines; `mha` is 87.1933% of that pool.

This establishes that direct training on `mha` is **not supported by the preserved drivers**. The release blocker is instead precise: `w48-ft`, v5 replay, and corpus-wide Print Pro repeatedly selected checkpoints on the same `mha`/`vqait` validation books. Direct-train holdout does not make those books independent locked tests.

## Why the ninth raw book produced no rows

`phul_1910` contains 152 paired pages under the nested `phul_vol2_issue1/` directory. `kaggle/alto_lines.py` uses a non-recursive `book_dir.glob("*.xml")` and matches same-directory `.jpg` files. It therefore produced no converted `phul_1910` rows.

Conversion omission alone does **not** prove global non-exposure. `phul_1910` still requires a licence/rights decision and complete text/image/ancestry/replay/LM audit. No original ALTO book, including `phul_1910`, is presently a rights-cleared, untouched final certification test.

## Retained lineage

- `w48_4k.pt`: 4,000-step synthetic-render pretraining; original checkpoint and exact row manifest are not retained locally.
- `w48_ft.pt`: selected at step 18,000 on `mha`/`vqait`, validation line CER 0.3989.
- `qalam-1-print-v5-replay-70m.pt`: initialized from `w48_ft.pt`, added 2,500 replay rows to the same 5,196 ALTO training rows, selected at step 22,000 on the same books, validation line CER 0.3717.
- Print Pro: initialized from that v5 checkpoint; trained on 3,966 repaired rows from the same six training books plus 10,714 corpus rows; selected at step 16,500 on the same books, validation line CER 0.3187395053717637.

The raw corpus-wide report labels `ref345` as `mha`, but the original source/images/sampling manifest is not retained locally. Preserve the label as a report assertion, not an independently established provenance fact. `ref345` was repeatedly inspected across Pro arms and is not a locked test.

The complete hashes, raw metrics, unresolved fields, and statistical corrections are in `research/urdu-pro-evidence-and-sources/print-lineage-audit-2026-12-07.json`; the replacement benchmark requirements are in `research/urdu-pro-evidence-and-sources/pro-candidate-experiment-spec-2026-12-07.md`.

## Retracted historical split

The old file assigned `phul_1910` and `vqait_e_hind_1864` to test, `khatun_1906_3_4` to dev, and included `mha_aab_e_hyaat_1913` among six training books. It also claimed 8,372 converted lines and said the alphabetically last two books were its test pair. Those roles/counts do not describe the preserved converted runs and are retracted as release evidence. They remain recorded only to explain the correction; raw measurement files have not been rewritten.

The former commercial-release language is also not a rights decision. UTRSet is CC BY-NC-SA 4.0, and no commercial, permissive-provenance, redistribution, or SOTA claim is supported by this correction.

## Rule

Do not train or tune on a locked test, and do not treat a validation book as a locked test merely because it was absent from direct training. The existing eight converted books are train/selection diagnostics; `phul` is unresolved research material. Use new rights-cleared, independently labelled, ancestry-traced cohorts under the experiment protocol for any future certification.

Conversion remains:

```bash
python kaggle/alto_lines.py data/alto-src data/alto-lines
```

Running conversion is not a certification audit and must not overwrite retained evidence or restricted data.

Other reporting constraints remain: IIIT-Urdu is testing-only where used; external baselines must be rerun on the full declared split with the same frozen scorer; the historical 38.56% EasyOCR 200-line sample is not a citable full-test comparison.
