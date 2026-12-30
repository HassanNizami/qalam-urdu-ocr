# Pro candidate experiment and certification protocol — 2026-12-07

**Status:** protocol only; no experiment or locked-test read has been run or authorized. There are **zero certified Pro candidates**. External research is **unsaturated**, with zero claims marked `verified` under the two-independent-domain corroboration rule. External decoder, geometry, normalization, and training results are hypotheses, not demonstrated Qalam transfer.

This protocol preserves the existing scorer and all raw reports. It does not silently change normalization, benchmark scoring, CER macros, or historical evidence. The lineage basis and source hashes are in `print-lineage-audit-2026-12-07.json`.

## 1. Non-negotiable gates

A candidate is release-eligible only when **all** of these are true:

1. **Rights gate:** every image, label, synthetic text, replay row, LM corpus, and ancestor has a documented source and licence/permission compatible with the intended use. UTRNet/UTRSet is CC BY-NC-SA 4.0; no commercial, permissive-provenance, redistribution, or SOTA claim is currently supported.
2. **Auditability gate:** the complete ancestor/data/LM chain is recovered, hashed, and audited, or the candidate is trained clean-room from fully audited inputs. An unaudited checkpoint cannot be cleared by testing a new book.
3. **Independence gate:** test clusters, images, and text are disjoint from every training, replay, repair, selection, and LM source. Gold is blinded human work, never model-generated.
4. **Target gate:** on an untouched locked test, the paired independent-cluster bootstrap 95% improvement lower bound is at least **3 CER points** against the pinned domain OS baseline.
5. **Retention gate:** every non-target domain independently passes its pre-locked noninferiority and catastrophic-tail gates. Improvements cannot offset regressions elsewhere.
6. **Reproducibility gate:** immutable run cards, source/data/config/checkpoint hashes, predictions/journals, bootstrap code/output, rights/split/IAA audits, and model-card caveats are retained; `./scripts/verify.sh` passes.
7. **Authorization gate:** no Kaggle launch, re-push, upload, commit, publication, or schedule mutation occurs without explicit authorization. Existing `hand-pro` remains untouched, `pro-merged` unlaunched, and newspaper v2/v4 blocked.

Any missing or malformed required artifact fails closed. No result in this repository currently satisfies these gates.

## 2. Existing sets: permitted roles only

| Set | Permitted role now | Certification status and reason |
| --- | --- | --- |
| `mha_aab_e_hyaat_1913` + `vqait_e_hind_1864` (3,709 lines) | Named **val-select** for debugging and kill criteria | Repeatedly selected across `w48-ft`, v5, and Print Pro; never independent certification evidence |
| `ref345` | Retained paired diagnostic only | Repeatedly inspected across arms; original source/images/sampling manifest is unresolved; one asserted book cluster |
| All nine original ALTO books, including `phul_1910` | Historical lineage/research audit only | Six direct train, two selection-coupled validation; `phul` lacks rights and global-exposure closure. None is a sealed untouched final test |
| UNB-829 and nominal 350-line eval | Quarantined diagnostics only | Training contamination, selection coupling, image near-duplicates, unverified era, and no valid modern-newspaper claim |
| `ref400` | In-sample forgetting diagnostic only | Not temporally or publicly independent; never a locked modern test |
| NUST and PUCIT | Touched, evaluation-only Pro regression monitors | Already measured, not sealed locked evidence; no new Pro training on them |
| UTRSet official split | Licence-constrained research diagnostic only where already used | Missing reliable book-level lineage prevents a new book-disjoint certification claim |

`phul_1910` was omitted by the direct non-recursive converter, but that does **not** establish global non-exposure. Its presence in synthetic text, replay, reader corpus, repair, LM, or other drivers remains unresolved, and its licence is not cleared. It must not be recycled as a supposedly untouched certification set after this audit.

## 3. Clean benchmark construction

### 3.1 Common requirements

- Acquire **new**, rights-cleared material with provenance down to work, edition, page/issue, and source file. Keep licence evidence and acquisition manifests outside any restricted redistribution package as appropriate.
- Assign whole independent clusters to train, val-select, or locked test **before OCR outputs are seen**. No cluster may move after inspection.
- Locked-test transcribers must be blind to baseline and candidate OCR. Use written Urdu orthographic rules. Every locked-test line receives two independent human transcriptions; a third blinded annotator adjudicates disagreements. Retain both original transcripts, adjudication, and inter-annotator CER. Do not discard difficult disagreements after seeing model outputs.
- Model outputs, model-selected alignments, and model-repaired labels are not independent gold. No paid labels/proxies or Rekhta automation are introduced by this protocol.
- Record native pixel dimensions, available DPI/metadata, cropping, and legibility. Never substitute upscaling for native evidence. Two annotators must confirm native-image readability independently of OCR.
- Freeze annotation and exclusion rules before model evaluation. Unreadable/damaged lines are flagged before seeing predictions and remain in the retained manifest with their disposition; no post-hoc hard-line removal.
- Keep test bodies and restricted source material out of public release artifacts. Publish hashes, non-sensitive manifests, and derived metrics only where rights permit.

### 3.2 Domain-specific independent cohorts

| Domain | Independent cluster | Minimum locked-test structure | Required isolation |
| --- | --- | --- | --- |
| Print | A distinct literary work and edition; multiple editions/scans of one work form one cluster | **K ≥ 15** work-edition clusters; **K ≥ 20 preferred**, spanning multiple layouts/fonts | Whole work/edition disjoint from train, val-select, replay text, repair, LM, and prior eval. No alternate edition of a trained work may be called independent merely because its scan differs |
| Handwriting | Writer; pages are nested within writers | **K ≥ 15** writers; **K ≥ 20 preferred**, with multiple pages per writer where available | Writer **and** page disjoint from train/val-select. No writer's lines, page crops, or transcripts may enter training, repair, or LM. NUST/PUCIT remain supplementary touched monitors |
| Modern newspaper | Publication-issue-edition; pages/lines nested within issue | **K ≥ 15** issues; **K ≥ 20 preferred**, from **at least 3 publications**, with at least 5 issues per publication | All test issues post-date every training/val issue, and certification test publications are absent from train/val-select. Record masthead, publication date, edition, issue, and native source. Archival results do not transfer to modern newspapers |

These floors are conservative protocol choices, not a proof that a percentile bootstrap has perfect coverage. Below the floor, certification is ineligible; never fall back to line bootstrap to pass.

Before locking, no cluster may contribute more than **20% of total locked-test reference characters**. Rebalance by acquiring more clusters or by sampling lines using rules fixed before OCR inspection. Both equal-cluster-macro and corpus-micro gates below must pass even when the cap is met.

For modern newspapers, also report per-publication results. A single publication may not supply more than 50% of issues; this is a diversity safeguard, not permission to ignore a failing publication.

## 4. Ancestry and contamination audit

### 4.1 Auditability comes first

The current `w48_4k → w48-ft → v5 → Print Pro` chain is **certification-ineligible** because the original `w48_4k` checkpoint/row manifest, replay row identities, private and older-corpus provenance, `ref345` source manifest, and all LM inputs are not fully retained and traced.

A descendant of that chain can become eligible only by:

1. recovering every upstream source text/image/label manifest, executed code/config, and checkpoint hash; then passing every overlap and rights audit; **or**
2. training a clean-room candidate from a fully hashed, rights-cleared, audited starting point and data pool.

“Book not seen by the last fine-tune” is never sufficient.

### 4.2 Required overlap screens

Run and retain all screens across direct train, ancestor train, synthetic pretrain/replay, repair inputs/outputs, reader corpus, dev/val-select, and every LM corpus:

- exact source-file SHA256 and decoded-pixel hashes at page and line level;
- perceptual pHash/dHash and a frozen image-embedding nearest-neighbour index at page and line level, with thresholds/candidate counts fixed before locked-test scoring;
- geometric near-duplicate confirmation for candidate matches (for example SIFT/RANSAC), retaining match counts and reviewer disposition;
- exact normalized full-line text collisions;
- word **8-shingle** overlap as a sensitive screening signal, with exact normalized lines shorter than eight words checked by the full-line rule. A shingle match is a review trigger, not automatic proof of copying;
- source/work/edition/writer/publication/date joins so renamed files cannot bypass entity-level isolation.

Use the repository's existing evaluation normalization for the exact-text screen and retain the normalization version/hash. Image dedup cannot detect synthetic-text or LM leakage; text/n-gram audits are therefore mandatory even when all pixel hashes are clean.

Every collision/near-duplicate candidate must be resolved before lock. An unresolved overlap makes the candidate or cohort ineligible; do not delete a locked-test line after seeing model performance. Duplicate clusters inside the test set are merged for dependence analysis or removed before lock under the frozen sampling rules.

## 5. Freeze and one-read governance

Before any locked-test inference, create a signed/immutable run card containing:

- candidate name and exactly one candidate checkpoint SHA256;
- domain OS baseline checkpoint SHA256 and why it is the current OS comparator;
- complete parent-checkpoint chain and all source/data/licence manifests;
- repository commit plus dirty-source patch hash, preprocessing/layout code hash, charset hash, and evaluation-normalization hash;
- decoding and geometry configuration, LM SHA256/corpus manifest or explicit `lm: null`;
- train/val-select/test split manifests and contamination-audit outputs;
- primary/secondary estimands, bootstrap implementation hash/version/seed, retention margins, and tail-guard policy;
- planned output artifact paths and acceptance checklist.

The locked test permits **one confirmatory paired read of the baseline and that one frozen candidate**. All domain target and retention reads for that candidate occur under the same frozen run card. After the read, regardless of pass/fail, the cohort becomes `burned_diagnostic` for future candidate selection. A failed candidate, changed checkpoint/decoder/LM/preprocessing, or corrected bug cannot be certified by re-reading that cohort; use a fresh untouched cohort.

## 6. CER estimands and paired cluster bootstrap

### 6.1 Preserve scorer, align estimands

Keep the existing Urdu normalization/scoring implementation unchanged and pin its hash. Report the existing corpus-micro and per-line metrics for continuity, but historical line-level intervals are non-gating sensitivity diagnostics.

For each independent cluster \(c\), compute:

\[
CER_c = \frac{\sum_{i\in c} edit\_distance(reference_i,prediction_i)}
{\sum_{i\in c} reference\_characters_i}.
\]

The **primary certification estimand** is the equal-weight mean of cluster-level micro CERs. The **secondary required estimand** is corpus-micro CER over all lines. Both use the same frozen scorer and denominator rules; neither is replaced by a mean of per-line CERs.

For bootstrap replicate \(b\), resample whole clusters with replacement, include every nested line, and recompute the exact primary and secondary estimands on that resample. For either estimand:

\[
\Delta_b = 100 \times (CER_{candidate,b} - CER_{baseline,b}).
\]

Negative means improvement. Sort the 10,000 deltas. With \(B=10000\), use zero-based order statistics:

- `q025 = sorted_delta[floor(0.025 * (B - 1))]`
- `q975 = sorted_delta[floor(0.975 * (B - 1))]`

The two-sided 95% percentile interval is `[q025,q975]`. The certification improvement lower bound is:

\[
LB_{improvement} = -q975.
\]

**Both** primary equal-cluster-macro and secondary corpus-micro results must satisfy `q975 <= -3.0`, equivalently `LB_improvement >= +3.0` CER points. Do not use `abs(q025)`; the raw Print Pro `ship_rule` made that endpoint error.

### 6.2 Deterministic implementation

- Sort cluster records by UTF-8 `cluster_id` using Unicode code-point order before sampling.
- Use NumPy `Generator(PCG64(20261207))`.
- For each of 10,000 replicates, draw `K` indices with `rng.integers(0, K, size=K, endpoint=False)`.
- Pin and retain the NumPy/Python versions and bootstrap source SHA256. Seed alone is not cross-implementation provenance.
- Retain cluster assignments, per-cluster edit/reference counts, all 10,000 delta arrays, quantile indices/values, and a machine-readable pass/fail report.
- Report line-paired bootstrap only as a sensitivity diagnostic using the unchanged legacy function; it cannot rescue a failed cluster gate.

A one-book/one-writer/one-issue result has `K=1` and cannot certify, regardless of line count or interval width.

## 7. Retention and catastrophic-forgetting gate

The owner supplied provisional numeric limits on 2026-12-07. They are locked in `research/urdu-pro-evidence-and-sources/owner-operating-policy-2026-12-07.json` and must not be modified without explicit owner authorization. **No locked-test read is currently authorized.** Existing val-select/historical journals remain non-certifying diagnostics and cannot enter gate comparisons.

A gate run requires a signed baseline record with checkpoint/config hashes, current owner approval, `allowed_use: black_box_scoring_only`, an authorized cohort, and fresh aligned predictions with identical manifest/normalization/protocol hashes. Restricted baselines are comparators only: no training, initialization, logits, pseudo-labels, distillation, replay, repair, or error-driven harvesting. Missing/duplicate/misaligned IDs, dropped rows, empty raw/EVAL references, or historical-journal provenance makes the run `INVALID`.

For each domain independently, compute exact-rational CER ratios and absolute-percentage-point deltas `candidate − baseline` (negative is improvement). Corpus micro is pooled edits/pooled EVAL reference Unicode codepoints; equal-cluster macro is the unweighted mean of per-cluster micro CER, never mean-line CER or JIWER block macro. Do not clamp CER at 100%.

| Point-estimate hard gate | Owner limit |
| --- | ---: |
| Equal-cluster-macro CER regression | ≤ +1.0pp |
| Corpus-micro CER regression | ≤ +1.0pp |
| Paired worst-cluster/publication regression `max_c(candidate_c − baseline_c)` | ≤ +2.0pp |

The following are **absolute candidate output rates**, not regressions or deltas. EVAL-empty means `len(eval_hyp)==0`; raw-empty is reported separately. Lengths are EVAL Unicode codepoints. Empty raw/EVAL references are invalid, so every denominator is the full aligned manifest row count.

| Absolute tail gate | Exact rule |
| --- | --- |
| EVAL-empty ≤0.5% | `200 * eval_empty <= N` |
| Length ratio <0.5 ≤1.0% | per row `2*pred_len < ref_len`; corpus `100*under <= N` |
| Length ratio >1.5 ≤1.0% | per row `2*pred_len > 3*ref_len`; corpus `100*over <= N` |

Exact 0.5/1.5 ratios are not tails. EVAL-empty also counts in the under-length tail. Report all numerators/denominators and per-cluster rates; no short-line or small-cluster exemption.

For retention/tail diagnostics only, use 10,000 paired whole-cluster replicates with sorted cluster IDs, `Generator(PCG64(20261207))`, one `(B,K)` draw, multiplicity in both numerators and denominators, and exact `floor(q*(B-1))` quantile indices. K<2 makes the bootstrap undefined. Never bootstrap the maximum/worst cluster or let an interval override a point-gate failure. The separate target-improvement certification rule remains q975≤−3.0pp for BOTH macro and micro on a later explicitly authorized locked test.

Certification eligibility additionally requires `cohort_role=certification`, K≥15 (20 preferred), and no cluster contributing >20% of reference characters. Domain-specific verdicts are independent; a unified PASS requires print, handwriting, and newspaper all to pass. A missing/unapproved newspaper baseline or cohort blocks the unified verdict. Target-domain gains never offset a retention failure.

Non-gating val-select arithmetic found v5 and Print Pro both exceed the absolute EVAL-empty and under-length caps. This is an owner-facing risk observation under the Z0/Z1/Z4 kills, not gate evidence or a reason to relax the limits.

No default restricted-logit capture is authorized. Any future legacy diagnostic capture needs explicit owner approval of its diagnostic need, `legacy_diagnostic_only` tagging, and quarantine outside clean-room roots. Clean-room models never inherit the 260-class charset or restricted outputs by implication.

## 8. Zero-training diagnostics — val-select only

These are falsifiable diagnostics on the already over-selected 3,709-line `mha`/`vqait` val-select set. They are **not** evidence of generalizable improvement. Do not use `ref345`, UNB, NUST/PUCIT, `ref400`, or a locked test to tune these axes.

Freeze the evaluated checkpoint, baseline, source/config hashes, and predictions before each comparison. Reuse identical logits whenever isolating a decoder intervention. No training or external upload is implied.

### Z0 — Reproduction and denominator audit

1. Re-run the pinned baseline on val-select and require exact prediction/journal reproduction under the frozen config.
2. Assert one output per input UID, stable ordering, no duplicates, no silent skips, and identical references across arms.
3. Report micro CER, equal-book macro CER, per-line diagnostic CER, WER, empty-output rate, and length ratio without changing the scorer.

**Stop/kill:** any unexplained nondeterminism, UID/denominator mismatch, missing line, or config/hash drift. Fix before testing any hypothesis.

### Z1 — Unicode normalization audit

Compare raw reference/prediction text with the existing evaluation normalization and, diagnostically, NFC. Inventory changes involving:

- Arabic/Persian yeh and keheh; Urdu/Arabic digits;
- ZWJ/ZWNJ, tatweel, whitespace, and diacritics;
- heh variants `U+0647/U+06C1/U+06BE/U+06C2/U+06C3`;
- alef and hamza forms, teh marbuta `ة/ۃ`;
- bidi controls RLM/LRM/ALM; and
- Urdu punctuation `۔،؟`.

Report per-codepoint counts and exact changed-line IDs. Do not alter scoring or adopt a new normalizer from a CER improvement alone.

**Stop/kill:** any semantic character loss, bidi/order change, target/reference mismatch introduced by normalization, or improvement that disappears when raw and normalized audits are reconciled.

### Z2 — Greedy/beam/LM parity

1. Capture frozen logits and preprocessing hashes.
2. Require `beam_width=1`, no LM, to match greedy token IDs and text **exactly for 100% of lines**.
3. Separately test `beam_width>1`, no LM, including prefix-collapse/blank handling.
4. Only then test `+LM` with a completely traced, rights-cleared, leakage-audited corpus and pinned LM hash. Untraced LM means no run.

**Stop/kill:** any beam-1/greedy mismatch is an implementation bug and stops all decoder claims. Continue wider beam only if val-select corpus-micro CER improves **and** its paired diagnostic interval excludes zero in the improvement direction; kill the axis on a regression or an inconclusive interval. Kill LM immediately on untraced/overlapping corpus or if its incremental effect is not positive under the same frozen decoder comparison. Do not interpret external beam results as Qalam evidence.

### Z3 — Geometry and serving parity

Compare the frozen `32×800` training/evaluation geometry with the actual resolved serving geometry under identical checkpoint/logits-independent preprocessing controls. Audit:

- input/source dimensions and aspect-ratio distortion;
- resize/interpolation and intensity normalization;
- left-versus-right RTL padding and any flip/order transform;
- CTC width/downsampling alignment; and
- wide-line handling and skip rate.

Every input line remains in the denominator. A skipped wide line is a failure, not a removable example.

**Stop/kill:** any padding/flip/order inconsistency, silent wide-line exclusion, or shape/temporal-length mismatch. Do not adopt a geometry change unless it improves val-select corpus-micro CER without increasing skips or catastrophic tails. Any claimed geometry gain requires later independent locked-test confirmation.

### Z4 — Charset/OOV and target integrity

Measure raw-target character coverage **before vocabulary filtering**. Report per-codepoint OOV counts, affected lines, and raw-versus-model-target lengths for train and val-select. Audit Urdu-specific characters from Z1 and empty targets after normalization.

**Stop/kill:** any silent target stripping (`>0%`), unexpected unknown/blank mapping, or empty target created without a retained explicit reason. Fix the data/charset contract before interpreting recognizer errors.

### Z5 — Error decomposition and human-oracle crops

Decompose insertions/deletions/substitutions, empty outputs, length-ratio tails, and worst clusters/books. On pages with human gold line polygons/boxes, compare:

1. the complete `preprocess/layout_rtl.py` page pipeline plus recognizer; and
2. the same recognizer on human-oracle line crops.

Never use model-detected boxes as “oracle” gold. Report page-level reading-order/segmentation failures separately from recognizer-only CER.

**Decision/kill rule:** if human-oracle crops do not recover the page-level gap, stop claiming segmentation is the main bottleneck and prioritize recognition/data; if oracle crops recover it, test only the implicated layout/reading-order component on val-select. Any leakage or non-human oracle invalidates the control.

## 9. Candidate training experiments after authorization

No run card is executable until its exact steps, batch, LR, compute bound, source/data hashes, and val-select acceptance criteria are added and explicitly authorized. One factor changes per comparison; all arms use the same clean benchmark contract.

### P — Print

- **P0:** clean-room reproduction of the pinned print baseline from fully audited data/initialization.
- **P1:** P0 plus new rights-cleared work/edition-disjoint print books; no current `mha`/`vqait` rows in train.
- **P2:** only if Z2/Z3 supports it, P1 plus the single frozen decoder or geometry intervention. Do not combine it with a data increase and then attribute causality.

**Kill:** unresolved ancestor/replay/LM/private-corpus lineage; any work/edition/text/image overlap; no val-select gain over P0; failed retention; or locked-test lower bound below 3. The existing Print Pro remains quarantined regardless of P-arm outcomes.

### H — Handwriting

- **H0:** clean-room handwriting baseline with writer manifests.
- **H1:** H0 plus new rights-cleared writers, with writer/page-disjoint val-select.
- **H2:** H1 plus one pre-specified replay/freeze control intended to preserve print/newspaper behavior; compare against H1 without that control.

NUST/PUCIT remain evaluation-only for Pro and cannot become new training pools.

**Kill:** writer/page overlap, model-generated gold, missing writer lineage, no val-select gain, catastrophic tail, or any retention failure. A page-disjoint split with shared writers is invalid.

### N — Modern newspaper

- **N0:** clean-room modern baseline using native-resolution, date/publication-manifested issues.
- **N1:** N0 plus new temporally earlier training issues from training-only publications.
- **N2:** N1 with one pre-specified modern replay/freeze/mixture control, compared with N1 under identical added modern data.

Do not repeat archival/UNB dose-only tuning. UNB cannot certify or tune these candidates, and archival results cannot establish modern performance.

**Kill:** missing issue date/masthead/edition, inadequate native legibility or adjudicated gold, temporal/publication overlap, modern retention failure, or another archival-only improvement. N2 is unjustified if N1 already fails val-select or retention.

## 10. Required evidence package and final decision

For every executed arm, retain:

1. run card, command, code/config/source hashes, environment and deterministic seeds;
2. complete lineage, rights, data/LM/replay/repair manifests, split assignments, and overlap-audit outputs;
3. blinded transcripts, adjudication/IAA, native-resolution and legibility attestations;
4. all checkpoint hashes and val-select curves/selection logs, not only the best step;
5. baseline/candidate prediction journals with one output per input and no hidden exclusions;
6. cluster assignments, edit/reference counts, all bootstrap delta arrays, quantiles, and pass/fail JSON;
7. all-domain target and retention results, worst-cluster/empty/length tails, and locked-test burn register;
8. an updated model card with raw measurements, limitations, licence constraints, and exact claim scope; and
9. clean focused checks and `./scripts/verify.sh` output.

A target-domain gain with failed retention is **not** a shippable candidate. A statistically significant gain on a touched/selection-coupled set is **not** certification. A new book listed in a repository is **not** proof of non-exposure. No experiment in this specification may be represented as completed until those artifacts actually exist and are audited.
