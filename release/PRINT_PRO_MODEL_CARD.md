# Qalam Print Pro — corpus-wide, step 16,500

**Status:** quarantined / uncertified; **not release-eligible**. The raw measurements are preserved for audit, but no Print Pro improvement currently meets the certified held-out-book 3-point release gate. The earlier direct-`mha`-training rationale is retracted as unsupported; repeated checkpoint selection on `mha`/`vqait`, repeated `ref345` inspection, unresolved ancestry/data/LM provenance, and the failed `vqait` bound independently preserve the quarantine. No new upload, commit, training launch, or external publication was performed during this correction.

## Artifact

- File: `print_pro.pt`
- SHA-256: `680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a`
- Architecture: HRNet-W48 + BiLSTM + CTC, 260-character charset
- Selected checkpoint: step **16,500**, validation line CER **0.3187395**
- Initial checkpoint: `qalam-1-print-v5-replay-70m.pt`, step 22,000
- Initial checkpoint SHA-256: `13db19181fd779bb2ac016336d675faeeb9af3b48abb5c38d8e4d9d3376e95c7`
- Source kernel: `hassannizami2012/qalam-pro-print-corpus-wide-ipynb`

The checkpoint loaded successfully with `torch.load(weights_only=True)`. The selected checkpoint, ref345 and validation journals, summaries, and evidence JSON are retained locally under a full-SHA, non-overwriting destination.

## Intended use

Quarantined research and human-reviewed transcription experiments on printed Urdu books; this is not a shipped model. It makes **no permissive-provenance claim**, no commercial-use or redistribution-rights claim, and no SOTA claim. Treat it as noncommercial research-only pending resolution of all input licences and share-alike/model-artifact implications. It does not change the shipped OS weights.

Out of scope: handwriting, modern newspaper claims, archival newspaper claims, unreviewed production transcription, and any use requiring a permissive licence.

## Quarantined ref345 measurement — report-labelled `mha`, not held-out evidence

The raw report labels these 345 transcribed lines as **`mha_aab_e_hyaat_1913`**. The attached dataset slug was `hassannizami2012/qalam-print-ref345`, but its original source images, edition, line-selection rule, and upstream text/image/LM overlap manifest were not retained locally. Preserve the report label without treating it as independently established provenance. The preserved drivers show `mha` as a repeated checkpoint-selection book, not a direct ALTO training book:

| Metric | Initial print model | Print Pro |
| --- | ---: | ---: |
| Micro CER | 36.7952% | **30.3555%** |
| Micro WER | 80.7611% | **73.4672%** |
| Mean per-line CER | 37.8860% | **31.0770%** |
| Lines above 50% CER | 11.59% | **3.48%** |

The paired baseline file pins this comparison to the v5 step-22,000 checkpoint with SHA-256 `13db1918…95c7`. A separate legacy `frontier_gap.os_print` value of **37.26% micro CER** has no retained paired journal/config linking it to this interval; it remains disclosed but unreconciled and must not be substituted into the paired comparison. Neither number supplies a clean locked-test comparison for this Pro checkpoint.

### Paired significance

- Paired mean delta (Pro minus initial): **−6.8090 CER points**
- Paired-bootstrap 95% CI: **[−7.5062, −6.1404]**
- Improvement interval expressed positively: **6.1404 to 7.5062 points**
- **282 of 345 lines improved** (81.7%)
- 10,000 resamples, seed 20261202, using the repository's frozen `paired_bootstrap`
- The numerical line-bootstrap improvement lower bound is **6.1404 points**, but this interval does **not** establish leakage-safe improvement or satisfy the release gate.

The 6.8090-point paired estimate is computed from unweighted per-line CER means. The micro-CER delta is 6.4397 points because micro CER weights longer lines; these estimators are related but not interchangeable, and a micro headline cannot borrow a line-macro interval as though they were one estimand. This is a line-level sensitivity interval for one asserted book cluster, not the required independent-cluster certification interval. Repeated inspection across Pro arms, unresolved source provenance, and the selection coupling below make it a diagnostic rather than an independent generalization result.

## Mixed-provenance validation and checkpoint-selection set

On the 3,709-line validation set used every 500 steps to select the checkpoint:

- Raw macro CER: **41.58% initial → 36.23% Pro**
- Raw paired delta: **−5.3452 points**, 95% CI **[−5.6784, −5.0082]**
- The numerical improvement lower bound is **5.0082 points**; because this was the selection set, it is not a locked-test release result.

The selected step 16,500 minimized line CER on this set (0.3187395). Scoring that selected checkpoint back on the same set is selection-contaminated even apart from ancestor-training provenance.

### Per-book validation breakdown

The pooled raw result does not show equal improvement across books:

| Book | Lines | Initial micro CER | Pro micro CER | Micro delta | Paired delta and 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| `mha_aab_e_hyaat_1913` | 3,234 | 36.6568% | **30.8461%** | −5.8107 | −5.8603 [−6.1694, −5.5388] |
| `vqait_e_hind_1864` | 475 | 39.9799% | **38.7377%** | −1.2422 | −1.8381 [−3.2593, −0.4699] |

The 3,234 `mha_aab` rows are **87.2%** of this set. They were absent from the preserved direct ALTO training pool but participated in checkpoint selection for `w48-ft`, v5, and Print Pro; that subset is selection-coupled, not a locked test. The 475 `vqait_e_hind_1864` rows are **12.8%** and are likewise cross-book relative to direct ALTO training but repeatedly used for checkpoint selection and mined rather than independently adjudicated locked gold. `vqait` still fails the numerical gate: its line-bootstrap improvement lower bound is only **0.4699 points**. One book also cannot meet the new independent-cluster certification floor. The pooled result must not be called book-disjoint test evidence or used for a product claim.

The alternate six-book development-selection path is also non-certifying because all six development books overlap the added corpus (127 rows). It cannot rescue the quarantined claim.

## Training data and recipe

- **14,680 merged rows:** 3,966 repaired ALTO rows plus 10,714 corpus rows
- Corpus composition: 6,461 UTRSet rows, 3,809 private rows, 444 additional corpus rows
- Reported stage-2 corpus check: **zero added corpus rows** from either stage-2 validation book. This is not a full-lineage leakage certificate.
- The corrected `docs/ALTO_SPLIT.md` and preserved drivers identify six direct ALTO training books: `amrul_lughat_1891`, `azad_naseehat_1917`, `darbar_e_akbari_1922`, `fasana_ajaib_1864`, `hikayat_i_hind_1875`, and `khatun_1906_3_4`. `mha` and `vqait` are the validation pair. The old direct-`mha`-training statement is retracted; repeated selection on both books across `w48-ft`, v5, and Pro remains proven.
- Repair kept 3,966 of 5,196 rows: 3,961 unchanged plus five shifted. It dropped 1,230 (23.6721%). Because the repair checkpoint was itself selected on `mha`/`vqait`, this is model-assisted curation with indirect selection bias, not independent gold.
- 18,000 steps, batch 8, learning rate 3e-5, input geometry 32×800, greedy decoding.
- UTRSet/UTRNet-derived material is **CC BY-NC-SA 4.0**. Treat the resulting artifact as noncommercial research-only; no permissive-provenance, commercial, redistribution-rights, or SOTA claim is supported. Share-alike/model-artifact implications and all other input rights require human resolution before distribution.
- The original `w48_4k` checkpoint/row manifest, 2,500 replay identities/texts, private/older-corpus lineage, and all LM inputs remain incompletely traced. Until those sources are recovered and audited—or a clean-room candidate is trained—this ancestry is certification-ineligible even on a newly acquired book.

## Limitations

- **No clean locked test currently certifies Print Pro.** Ref345 is repeatedly inspected and source-unresolved; the pooled 3,709-line set was used for checkpoint selection in three generations.
- `vqait_e_hind_1864` is cross-book relative to direct ALTO training but remains selection-coupled mined ALTO. Its small curated reference is not a substitute for an independent multi-book locked test.
- In the larger mined-validation set, `vqait_e_hind_1864` improves by only 1.24 micro-CER points and its paired improvement lower bound is 0.4699, below the 3-point gate. Uniform or certified cross-book improvement is not claimed.
- The raw report estimates **4–6% transcription error** in the 345-line reference; that estimate and the underlying source/sampling have not been independently audited.
- Existing line-level bootstrap intervals do not satisfy the mandatory independent-cluster protocol. No original ALTO book, including the conversion-omitted `phul_1910`, is currently rights-cleared and untouched for final certification.
- Results do not establish performance on modern newspapers, archival newspapers, handwriting, or all printed books.
- The 64 px experiment was worse and is not part of this model or its claims.
- The ≤27% aspirational target was not reached. No scaling, capacity, or resolution breakthrough is claimed.
- Use with human review. Character and word errors remain substantial.

## Local evidence

- Retention manifest: `data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/retained.json`
- Detailed evaluation: `data/evals/pro-print-corpus-wide-2026-12-05.json`
- Ref345 journals: `ref345-journal-base.jsonl` and `ref345-journal-pro.jsonl` in the retention directory
- Per-book validation evidence: `per-book-validation.json` in the retention directory
- Corrected lineage and source hashes: `research/urdu-pro-evidence-and-sources/print-lineage-audit-2026-12-07.json`
- Replacement benchmark and experiment protocol: `research/urdu-pro-evidence-and-sources/pro-candidate-experiment-spec-2026-12-07.md`

The retained JSON artifacts under `data/` remain unmodified to preserve their manifest hashes. Their legacy prose (`held-out`, `book-disjoint`, `PASSES`) is superseded by this quarantine. In particular, the legacy `ship_rule` fields quote 7.5062 and 5.6784—the upper improvement magnitudes—rather than the conservative lower bounds 6.1404 and 5.0082. The headline micro CER and per-line bootstrap estimands must also remain distinct. Neither bound is release-eligible on these repeatedly inspected/selection-coupled sets.

Any future release requires a new rights-cleared, independently labelled, ancestry-traced locked cohort and all-domain retention evidence under the protocol above, in addition to human licence/privacy review, checkpoint-hash verification, clean `./scripts/verify.sh`, and explicit upload/publication authorization.
