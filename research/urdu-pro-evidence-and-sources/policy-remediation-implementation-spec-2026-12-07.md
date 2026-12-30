# POL-003 implementation spec — owner policy and clean-room preflight

**Owner:** Kimi, sole spec writer/integrator. **Workers:** two disjoint DeepSeek V4.1 Flash workers, `reasoning_effort:"max"`, `runtimeMode:"full-access"`, separate no-commit worktrees. **Plan:** `.ai/ROADMAP.md` POL-003 was updated before worker launch, as required.

## 1. Authorization and scope

Implement standalone validators and synthetic tests only. No production integration, actual asset approval, inference/capture, training, locked-test read, Kaggle operation, network, external upload, commit, or model certification. Tests must never read `data/` or `logs/` and must generate every fixture under pytest temporary directories.

Owner numbers are immutable: independently per print/handwriting/newspaper domain, point-estimate equal-cluster-macro and corpus-micro CER regression ≤+1.0pp; paired worst-cluster/publication regression ≤+2.0pp; absolute EVAL-empty rate ≤0.5%; absolute length-ratio `<0.5` and `>1.5` tail rates each ≤1.0%. Retention/tail bootstrap intervals are diagnostics only. The separate certification target remains q975(candidate-baseline) ≤−3.0pp for BOTH macro and micro on a later authorized locked test; no such test is read here.

Use neutral `clean-room-candidate-*` naming. Current Pro/UTRNet descendants remain quarantined. Apache-2.0 is only the proposed future target pending owner/legal signoff; no OSAID/Open Source AI claim.

## 2. Disjoint files and worktrees

Worker A worktree `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr-policy-gate-worker`, branch `ai/policy-gate-20261207`:
- `scripts/qalam_policy_gate.py`
- `tests/test_qalam_policy_gate.py`

Worker B worktree `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr-cleanroom-worker`, branch `ai/cleanroom-preflight-20261207`:
- `scripts/qalam_clean_room_preflight.py`
- `tests/test_qalam_clean_room_preflight.py`

Neither worker edits any other file. Kimi reviews every diff before integration.

## 3. Worker A — literal policy gate

### 3.1 Input and API

Standard library plus NumPy only. Do not import or duplicate normalization. Input already contains raw and EVAL text and pins the normalizer hash.

Public functions:

```python
evaluate_document(document: Mapping, *, as_of: datetime,
                  bootstrap_replicates: int = 10_000) -> dict
evaluate_domains(documents: Sequence[Mapping], *, as_of: datetime,
                 bootstrap_replicates: int = 10_000) -> dict
main(argv: Sequence[str] | None = None) -> int
```

CLI: `--input MANIFEST --output NEW_JSON --as-of UTC_ISO [--bootstrap-replicates N]`. For unified evaluation allow repeated `--input`, one per domain. Unknown arguments fail. Results are sorted/indented JSON, finite-number-safe, atomically created without overwrite. Argument/schema errors exit 2; valid computations including FAIL/DIAGNOSTIC_ONLY exit 0; INVALID/BLOCKED exit 3. Production default B=10000; smaller B is permitted only in direct synthetic function tests.

Strict document schema (reject unknown keys at every level):

```text
schema_version = "qalam-policy-evaluation/1"
domain = print|handwriting|newspaper
cohort_role = diagnostic_dev|certification
dataset_manifest_sha256 = lowercase SHA256
eval_norm_version = nonempty string
eval_norm_sha256 = lowercase SHA256
run_protocol_id = nonempty string
evidence_origin = fresh_aligned_predictions   # historical_journal is INVALID
baseline = {
  baseline_id, model_sha256, serving_config_sha256,
  owner_approved: literal bool,
  approved_at: timezone-aware ISO, expires_at: timezone-aware ISO|null,
  allowed_use = black_box_scoring_only,
  dataset_manifest_sha256, eval_norm_sha256, run_protocol_id
}
candidate = {candidate_id, model_sha256, serving_config_sha256,
             dataset_manifest_sha256, eval_norm_sha256, run_protocol_id}
rows = [{
  row_id, cluster_id, cluster_kind, publication_id|null,
  raw_ref, eval_ref
}]
baseline_predictions = [{row_id, raw_hyp, eval_hyp}]
candidate_predictions = [{row_id, raw_hyp, eval_hyp}]
```

All IDs/text fields have the expected types; hashes are exactly 64 lowercase hex, not placeholders. `cluster_kind` is `work_edition|writer|issue|publication`; newspaper rows require nonempty `publication_id`. Cross-run dataset/normalization/protocol fields must exactly match the top level. Require nonempty rows, unique ordered prediction IDs exactly equal to reference row IDs, no missing/extra/duplicate IDs, and consistent reference cluster assignments. Any raw_ref=="" or eval_ref=="" is INVALID; zero rows/zero reference characters in any cluster is INVALID.

### 3.2 Exact metrics and gates

Use unchanged `qalam_ocr.metrics.edit_distance` read-only for edit counts; do not reimplement edit distance or normalization. Python `len()` counts Unicode codepoints, not UTF-8 bytes.

Represent CER internally as `fractions.Fraction(edits, reference_codepoints)` (ratio, not percent). Do not clamp at 1.0/100%. Convert to percentage points only for display: `100 * (candidate_ratio - baseline_ratio)`. Sign is candidate−baseline; negative improves.

- Cluster micro: sum edits / sum reference codepoints within cluster.
- Corpus micro: sum all edits / sum all reference codepoints.
- Equal-cluster macro: unweighted mean of cluster micro ratios, never mean-line CER/JIWER.
- Micro/macro gate: candidate_ratio−baseline_ratio ≤ `Fraction(1,100)` (+1pp).
- Paired worst cluster/publication: `max_c(candidate_cer_c−baseline_cer_c) <= Fraction(2,100)` (+2pp). Never use `max(candidate)-max(base)`. Newspaper evaluates both issue/cluster and pooled publication views.
- EVAL-empty hard gate: `200 * eval_empty_count <= N` (≤0.5%). Report raw-empty separately; EVAL-empty is the conservative gate.
- Under-length: `2 * len(eval_hyp) < len(eval_ref)`; over-length: `2 * len(eval_hyp) > 3 * len(eval_ref)`. Exact boundaries are not tails. Empty eval_hyp counts in EVAL-empty AND under-length.
- Under/over hard gates: `100 * count <= N` (≤1.0%). Report every numerator/denominator and per-cluster rates. Never convert absolute tails to deltas.

Per-domain output includes exact rational values rendered as decimal strings plus finite floats for convenience, gate booleans, failure reasons, `gating_valid`, `certification_eligible`, and bootstrap diagnostics. A valid `diagnostic_dev` document returns `DIAGNOSTIC_ONLY`, never gating PASS or certification_eligible=true. Unapproved/expired/wrong-use baseline returns `BLOCKED_UNAPPROVED_BASELINE`, `gating_valid:false`, `certification_eligible:false`. Missing newspaper baseline/cohort in unified evaluation returns `BLOCKED_MISSING_DOMAIN_BASELINE`.

`certification_eligible` requires cohort_role=certification, approved baseline, valid fresh aligned evidence, K≥15, and every cluster’s reference-character share ≤20%. K<15 or any share violation forces false. Domain PASS requires eligible AND every point gate passes. Domain-specific verdicts are independent; unified PASS iff print+handwriting+newspaper all PASS. Any INVALID/BLOCKED domain fails closed; no cross-domain pooling.

### 3.3 Bootstrap diagnostics

Sort cluster IDs by Unicode codepoint order. For K<2 return `bootstrap_status:"undefined"`, never NaN/crash. Otherwise use `np.random.Generator(np.random.PCG64(20261207))` and one draw `rng.integers(0, K, size=(B,K), endpoint=False)`. Each replicate keeps whole clusters and applies multiplicity to both numerator/denominator. Macro is unweighted mean of the K drawn cluster ratios; micro is pooled drawn edits/pooled drawn refs. Use paired candidate/baseline deltas in pp, sort each metric, and select exact zero-based order indices `floor(q*(B-1))` for q=.025/.975. No bootstrap of max/worst cluster. Intervals never override point-gate failures. Target-improvement interpretation, when later authorized, is q975≤−3.0pp for both macro and micro, not retention.

### 3.4 Required Worker A tests

Cover at minimum: unbalanced macro/micro distinction; exact +1pp pass and >+1pp fail for macro/micro; paired +2pp worst-cluster pass/fail including the misleading max-minus-max case; CER>100% unclamped; 1/200 empty pass and 2/399 fail plus 21/3709 fail; exact under/over 1% rational boundaries; strict 0.5/1.5 row boundaries; empty counts twice; whitespace raw-but-EVAL-empty; Urdu codepoint not byte length; every invalid alignment/hash/empty-ref/historical-journal case; K=1 undefined; K=2/14 ineligible; K=15/20 eligible; >20% cluster cap ineligible; deterministic permutation-invariant bootstrap; bootstrap cannot rescue point failure; one failing/missing domain blocks unified PASS; diagnostic_dev and unapproved baseline cannot PASS/certify.

## 4. Worker B — clean-room registry/preflight

### 4.1 API/CLI

Standard library only; no torch, data decode, network, or production runner import.

```python
preflight(registry: Mapping, run_card: Mapping, *, registry_sha256: str,
          run_card_sha256: str, root: Path, as_of: datetime,
          environ: Mapping[str,str] | None = None) -> dict
main(argv: Sequence[str] | None = None) -> int
```

CLI requires `--registry --registry-sha256 --run-card --run-card-sha256 --root --output --as-of`. Verify actual file SHA256 before parsing. Unknown args/bypass env vars (`QALAM_ALLOW_UNAPPROVED`, `QALAM_BYPASS_PREFLIGHT`, `QALAM_FORCE`) deny. No force/skip/allow-unapproved options. Output `decision:allow|deny`, `training_allowed`, sorted `reason_codes`, registry/run-card/asset digests. Any deny exits nonzero. Empty registry/template denies. `--as-of` must be timezone-aware; naive timestamps are invalid.

### 4.2 Strict registry/run-card contract

Top registry keys only: `schema_version="qalam-clean-room-registry/1"`, `registry_id`, `generated_utc`, `allowlist_version`, `target_license`, `assets`, `denylist`, `approved_dev_val_manifests`, `locked_test_collections`.

Asset keys only: `asset_id`, `asset_class`, `intended_use`, `canonical_source`, `local`, `license`, `provenance`, `negative_attestations`, `owner_approval`, `status`, `added_utc`, `last_reviewed_utc`.

Asset classes: `real_labeled_image_transcript`, `synthetic_text`, `rendering_font`, `pretrained_backbone_or_initialization`, `lm_corpus_or_lexicon`, `background_or_augmentation`, `training_or_preprocessing_code`, `tokenizer_charset`, `shaping_renderer`.

Use the DeepSeek shard-B nested schema supplied in thread context: canonical source/snapshot, local path/hash metadata, license/evidence/rights, parent/ancestor/source-collection provenance, negative attestations, owner approval/expiry. Reject unknown fields everywhere. Every consumable asset requires `status=approved`, owner approval approved/current/scope-matched, all four positive rights true, all NC/ND/share-alike prohibitions false, nonempty hashed evidence, and all mandatory attestations true: `no_restricted_outputs`, `no_restricted_logits`, `no_restricted_pseudo_labels`, `no_error_driven_curation`, `no_locked_test_reads`.

Allowlist by class:
- data/text: `CC0-1.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`, `PD-DOCUMENTED`;
- fonts: `OFL-1.1`, `Apache-2.0`;
- code/renderer/charset: `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`.

Require `attribution_text` for CC-BY/ODC-By; `usage_scope=render_only|redistribute` plus `notice_ref` for OFL; `pd_jurisdiction`, `pd_basis`, and `evidence_refs` for PD-DOCUMENTED. Reject bare PD and every unlisted license (including NC/ND/SA/ODbL/GPL/MPL/unverified).

Require class-specific links: real rows’ collection/split/paired transcript/human or published labels; synthetic text’s source/generator chain and approved text+font+shaping renderer+code; pretrained init’s complete training-data ancestry (random init must state `init_type=random`); LM sources; augmentation provenance; charset independent provenance (never inherited UTRNet vocabulary). No model outputs/pseudo-labels/distillation/error-driven curation or teacher models.

Run-card keys only: `card_id`, `candidate_name` matching `clean-room-candidate-*`, `registry_sha256`, `allowlist_version`, `asset_ids`, `code_asset_ids`, `init_asset_id`, `retention_policy_sha256`, `tail_policy_sha256`, `training_card_id`, `owner_signoff`, `training_authorized`. Owner signoff must be approved/current and scoped to the exact registry digest/card. Every referenced asset must be approved. Empty asset list denies.

### 4.3 Graph, paths, disjointness

Recursively reject dangling parents/ancestors, cycles, and transitive taint. Case-insensitive static denylist covers `utrnet`, `utrset`, `charlm6`, `qalam-pro`, `w48`, `qalam-1/2/3`, `wikisource-cc-by-sa`, `urdu-ocr-1m`, `alto-unlicensed`, `mined-news`, `archive-pd-unverified`, plus registry denylist entries. Check IDs, source IDs, canonical URIs, and full ancestry.

Locked collections include at least `unb`, `ref400`, `ref345`, `nust`, `pucit`, UTRSet, and locked-test collections in the registry. Exclude by metadata/source_collection_id and `Path.resolve()` prefix/symlink checks with ZERO file opens/reads on locked paths. Verify non-locked fixture hashes only under the supplied synthetic root; reject traversal, symlink escape, missing files, malformed hashes. Never inspect real `data/` or `logs/`.

Using only approved dev/val manifests, reject train/dev-val overlap on asset_id, sample_id, image_sha256 when present, cluster_id, and source_doc_id. Missing/unapproved dev/val manifest denies. No locked-test reads for overlap checking.

### 4.4 Required Worker B tests

Valid minimal synthetic registry/run card for every allowed license family; denied license matrix; missing attribution/OFL/PD obligations; deep (3+) transitive taint for UTRNet/Pro/w48/Wikisource; dangling ancestors and 2-/3-node cycles; every mandatory attestation missing/false; pending/revoked/expired approvals; naive time; malformed/placeholder/tampered hashes; unknown registry/run-card keys; locked source IDs; symlink-to-locked rejection with a spy proving the locked target was never opened/read; each dev/val overlap dimension; unknown-argument and env bypass denial; empty template training_allowed=false.

## 5. Policy supersession and future capture boundary

The remediation documentation must include this supersession table without editing historical raw records:

| Legacy source | Superseded claim | Current disposition |
| --- | --- | --- |
| `docs/MASTER_SUMMARY.md` | Wikisource/CC BY-SA usable; only fonts create license risk | DENIED: ShareAlike; text/LM/renderer also require clearance |
| `docs/PRODUCT_PLAN.md` | urdu-ocr-1M/mined news usable for permissive model | DENIED/QUARANTINED pending font/text/scan/label rights |
| `docs/DATA_LICENCES.md` | ALTO usable; archive.org PD books cleared | DENIED until per-source license/PD evidence and owner signoff |
| `CREDITS.md` | Card-level license resolves embedded assets | DENIED: each embedded font/text/asset needs evidence |

No default restricted-logit capture template. Any future legacy diagnostic capture requires explicit owner approval of the diagnostic need, `legacy_diagnostic_only` tagging, and quarantine outside clean-room roots. Clean-room templates never hardcode the 260-class charset and always reject restricted logits/outputs.

## 6. Verification, integration, closure

Each worker runs `../.venv/bin/ruff check <its two files>` and `PYTHONPATH=src ../.venv/bin/python -m pytest <its test file> -o addopts='' -q`. Kimi reviews both complete diffs, integrates only approved files, reruns both suites and `./scripts/verify.sh`, then updates policy/protocol/CEO state and records ai-control. Reserved Neon post-test review receives original findings, research, spec, diff/test results and unresolved objections.

EV-002 may close as `CLOSED_NO_CANDIDATE_SUPERSEDED` only after a named-path audit confirms no unauthorized production/locked-test changes or temporary bypasses, with 70 focused tests/full verify/hash chain cited. No EV-002 rerun.

Rollback removes only POL-003’s new files/edits; preserve all unrelated dirty-worktree and retained evidence.

## 7. Integration review record

Kimi reviewed both implementations and their tests before integration. Worker A’s denominator, worst-cluster/publication, diagnostic, baseline-date and schema interpretations were accepted; its only correction was to make the CLI bootstrap exactly B=10000 (not a minimum), with a 10001 regression. Final A: 138 focused tests; source SHA256 `51f4394a3217436dea09b3682dcf70d8c145e850a59bcb5bd3622731f84bf9c4`, test SHA256 `04e13efe1e398ef3f377f46b5908ddd3923ec76b57248ba817367e717361ab5a`.

Worker B’s strict nested schema, asset-vs-card approval scopes, backbone code/artifact allowlist, required run-card roles, intended-use enum, validation of all registry assets, and exit codes were accepted as fail-closed decisions. Kimi required and reviewed two zero-read fixes: reject symlinked/locked clean-room roots before asset reads and reject symlinked/locked registry/run-card paths before `read_bytes`. Seven regressions plus an old-code negative control passed. R2 integration for B: 213 focused tests; source SHA256 `f40f21a538b165e524cdae88a0466aa5297d2a9467cde5d99539581814ca77d2`, test SHA256 `0cf32938ae2ac75b4a30bb34be628a3ddfabe1ce3ed2215f9218ec1bb8e359e0`.

At R2, parent integration hashes matched the worker files exactly and the combined focused result was **351 passed**; ruff and full `./scripts/verify.sh` passed. `research/urdu-pro-evidence-and-sources/clean-room-registry-template-2026-12-07.json`, SHA256 `d234b132af7183760c1b55c17994b3bb625d54a1e8c269e873784f1684ac6b9e`, was executed through the preflight with `training_authorized:true` in the synthetic card and still returned `decision:deny`, `training_allowed:false`, including `registry_no_assets` and missing dev/val/data/charset/renderer reasons. No real assets or locked tests were read.

EV-002’s bounded named-path audit found only its declared runner/test/research/state files, all frozen no-training/no-inference/no-locked-test invariants, and no temporary bypass. Terminal closure code for state/review: `CLOSED_NO_CANDIDATE_SUPERSEDED`; no EV-002 rerun occurred.

The reserved Neon post-test request returned `403 theos_insufficient`, refresh `2026-12-08T12:17:14+00:00`. No verdict or charge occurred; the paid review remains deferred with no fallback.

### Independent review and R3–R5 closure

Worker A’s independent reviewer returned CLEAN after 400 randomized exact-math documents and 160 exact bootstrap quantile checks. Worker B R3 closed direct class-link, text-provenance, non-object JSON, and nested duplicate-key findings: script SHA256 `5332b8e1d22ce3c5dbedb3d103ba1c7181d3a629db6fde06260811d46009ffb4`, tests `9c8afddd396806ab33ed78b9ab4e3699ed3eecd1ede9ceb04aaf0b906dc322ac`, with 275 B tests and 413 combined tests passing. The R2 reviewer confirmed those fixes but found two remaining false ALLOWs: synthetic `source_chain` was not class-checked, and an acyclic `LM→synthetic→LM` path evaded the direct-only check. R4 implemented both rules with a cycle-safe traversal and 279 passing worker tests. Kimi’s full-diff review accepted the behavior but held integration because the source-chain parametrization still had a text-edge denial path, the end-to-end synthetic→initialization negative control was absent, and R4 removed an older renderer dangling regression. R5 restored/isolated that coverage and corrected the traversal docstring without changing validator semantics. Final integrated hashes are script `2d279394651a805ad835f664c6734ee7b57b0ba609a28a9c3f07c7160008cfa6` and tests `23b9b656b46add92d81dfcd259226ba30ed18e545e22c477a5395bf32f2593f1`; 281 clean-room plus 138 policy tests (419 total), ruff, and full verify PASS. Read-only recon task `qalam-cleanroom-r4-readonly-recon-20261208` returned CLEAN on the exact source hash after checking cycles, malformed refs, shared/deep synthetics, multiple LMs, graph interaction, and run-card links. Final closure review `qalam-cleanroom-preflight-independent-review-20261208-r3` returned CLEAN after independent end-to-end CLI denial probes, valid-fixture ALLOW controls, and all 419 tests. Persistence recon `qalam-pol003-persistence-recon-20261208` independently matched both final hashes and identified the R2 history labels above. Local independent validator closure is CLEAN; this supplements but does not replace the deferred Neon review, and no training/capture/model/asset approval follows.
