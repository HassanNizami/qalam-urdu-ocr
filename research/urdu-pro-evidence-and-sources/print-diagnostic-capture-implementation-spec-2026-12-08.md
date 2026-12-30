# CAP-004 print diagnostic capture implementation specification — 2026-12-08

## 0. Status and authority

**Specification only; no inference has run. Review round 1 found two owner-approval blockers; the owner has now explicitly delegated those choices to Kimi, and Kimi selected the complete source map and Print Pro for diagnostic capture only.** The owner approved `print-val-select-3709` for troubleshooting/diagnostic analysis only and all three named baselines for OCR performance comparison only. Handwriting/newspaper artifacts are not executed on this print cohort. Section 8 and its resolution addendum control.

- Owner decision: `owner-decision-2026-12-08-r1.json`, SHA256 `1b0acf898dc239d2fb4f091ad09acc7580357237d5b3c8c9bd9e906d203e31aa`.
- Policy revision 2: `owner-operating-policy-2026-12-07.json`, SHA256 `afecf352594758148f65b7161f5fc97bf6cc11d69b16edd04daf5794daaf642b` at specification time; rehash and pin the actual final policy when minting the card.
- Capture is `NON-CERTIFYING`, `NON-REPRODUCTION`, `diagnostic_only`, with `interpretation_allowed:false`, `training_allowed:false`, `official_validation_allowed:false`, `model_selection_allowed:false`, `locked_test_read_allowed:false`, `logit_capture:false`, and `scoring_allowed:false` for this runner.
- Numeric policy, EV-002 artifacts/results, production normalization/scoring/decoders/geometry, the six-font registry, and all unrelated dirty-worktree files remain unchanged. No training, locked-test read, Kaggle action, commit/push/upload/publication, or schedule mutation.
- Neon pre-change request `qalam-print-diagnostic-capture-neon-plan-20261208-r1` failed with `403 theos_insufficient`; no verdict or charge occurred. Any later Neon request must obey the owner's scoped no-search rule: one decision, exact inline excerpts/diff/tests, at most three questions, and `READ NO FILES; USE NO TOOLS` at the start. DeepSeek review supplements rather than replaces Neon.

## 1. Deliverables and ownership

1. This Kimi specification and `.ai/ROADMAP.md` CAP-004 entry first.
2. DeepSeek owns only `scripts/qalam_print_diagnostic_capture.py` and `tests/test_qalam_print_diagnostic_capture.py` in a new isolated no-commit worktree. Kimi reviews the complete diff before integration.
3. After integration/tests, Kimi mints exactly one static card: `research/urdu-pro-evidence-and-sources/print-diagnostic-capture-card-2026-12-08-r1.json`, with a sidecar SHA256. The card is immutable once preflight starts.
4. New output directory: `research/urdu-pro-evidence-and-sources/print-diagnostic-capture-2026-12-08-r1/`. It contains only `preflight.json`, the two prediction journals or `.partial` journals, and `result.json`. No output may overwrite an existing file.
5. Update `.ai/CEO_STATE.md`, `.ai/ROADMAP.md`, and ai-control with exact card/preflight/run hashes and verdicts. No extra summary/report implementation.

Rollback removes only CAP-004's new runner/tests/card/output and its own documentation edits. Never delete or rewrite `data/`, `logs/`, EV-002, owner-decision evidence, or unrelated work.

## 2. Source cohort and explicit fresh-image map

### Manifests

Under the retained Print Pro directory `data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/`:

- `val.jsonl`, SHA256 `53246446642f789e7b4e356903bfacf3b337291c9bb28d803151d58a53027d2f`;
- `val-eval.jsonl`, SHA256 `48e01551ea99611b9c0a0d66b4d582ece04fefe47c015664f57a9eb161955867`.

Require exactly 3,709 rows, UIDs `r00000` through `r03708` in order, unique UID and image paths, raw `val[i].image == val_eval[i].image`, raw `val[i].text == val_eval[i].reference`, zero empty/whitespace-only references, and exact book counts `mha_aab_e_hyaat_1913:3234`, `vqait_e_hind_1864:475`. Parse UTF-8 JSONL without normalization; no historical journals are opened.

### Kimi's scoped source-map gate

The manifests' `/tmp/qalam-alto/<book>/<filename>` root is absent. Owner decision B approved this diagnostic, non-reproduction cohort, not historical pixel reproduction. The card may therefore use the following **explicit fresh-source map**, not a silent replacement cohort:

- from exact root `/tmp/qalam-alto`;
- to exact root `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr/logs/z0z5-2026-12-07/alto-regenerated`;
- conversion summary `logs/z0z5-2026-12-07/conversion-summary.json`, SHA256 `30aaa906a64b611b8be861beb1b14a91952f32bbdafb90c297e41df117ede258`;
- each manifest absolute path must have exactly `<book>/<filename>` below the old root; the new path is exactly that pair below the new root. No glob, recursive search, basename matching, fallback root, or subset;
- all 3,709 mapped files must exist, be regular non-symlink files with no symlinked path component below the approved root, decode fully as PNG/JPEG, and have fresh raw-byte SHA256/dimensions recorded. Any missing, ambiguous, outside-root, locked-collection, or mismatched path is NO-GO;
- the map is fresh EV-002 regenerated source, not original historical pixels. Every result repeats `non_reproduction:true`, `interpretation_allowed:false`, and the conversion-summary hash. Do not restore `/tmp/qalam-alto`, create a symlink, or claim historical reproduction.

If this exact 1:1 map cannot cover 3,709/3,709 rows, stop `BLOCKED_NO_INFERENCE`. The owner must then decide whether to approve another source map; never run a partial cohort.

## 3. Arms and frozen serving configuration

One card, one runner invocation, two sequential arms in this order:

1. `base_print_v5_22000`: `BASE-PRINT-V5-22000`, `data/models/qalam-1-print-v5-replay-70m.pt`, SHA256 `13db19181fd779bb2ac016336d675faeeb9af3b48abb5c38d8e4d9d3376e95c7`, step 22000, role `restricted_baseline_comparator`.
2. `print_pro`: `PRINT-PRO-QUARANTINED`, `data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/print_pro.pt`, SHA256 `680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a`, step 16500, role `quarantined_diagnostic_arm`.

Use `load_owned_checkpoint`, `preprocess_line`, and `decode_greedy` from the owned line path. Do not use the truncating `predict.py --out` CLI, UTRNet backend, page layout, or historical evaluator.

Freeze in the card and verify before inference:

- device `cpu`, batch 1, torch threads 1 and interop threads 1, deterministic algorithms enabled, seed 0;
- image height 32, width 800, width multiple 32, grayscale conversion, horizontal flip, BICUBIC, white 255 canvas with content at x=0 after flip, float32 `/255`; no layout/crop/deskew;
- decoder `greedy`, blank 0, no beam, no LM, no output strip/NFC/EVAL normalization;
- `charset == build_charset()`, exactly 260 classes and model head output 260; strict state-dict load and `pretrained=False` (no network);
- exact Python/torch/numpy/Pillow/timm versions and exact hashes for the runner, `engine/owned_recogniser.py`, and `engine/hrnet_ctc.py`; pin the final integrated hashes in the card. No git-clean or commit requirement;
- checkpoint file SHA256 before every arm load. Record backbone and charset SHA256 from the actual loaded objects. No real-checkpoint zero-tensor or synthetic forward in preflight: only approved cohort rows receive forward passes during `run`.

Do not change batch, device, geometry, decoder, or models for speed. CPU-only execution may be long; no Kaggle/remote fallback is authorized.

## 4. Card and CLI contract

Runner CLI has exactly two subcommands and no force/skip/resume/environment bypass:

```bash
PYTHONPATH=src ../.venv/bin/python scripts/qalam_print_diagnostic_capture.py preflight --card <card>
PYTHONPATH=src ../.venv/bin/python scripts/qalam_print_diagnostic_capture.py run --card <card>
```

The card uses `schema_version:qalam-print-diagnostic-capture/1`, run ID `cap004-print-val-select-3709-2026-12-08-r1`, exact owner-decision/policy paths+hashes, cohort/manifests/source map, arms, serving config, environment/source hashes, and output paths. Strict nested schemas reject unknown/missing keys and all placeholder hashes. Boolean prohibitions must be literal and complete. Output root must be the pinned research path, never a clean-room root, `data/`, `logs/`, locked-test path, or symlink.

`preflight`:

1. Reject a malformed or delegation-contract-mismatched card, sidecar mismatch, unapproved path, or existing preflight before reading cohort/model/image content. Card acceptance comes from the owner-delegated path/scope contract, never card self-attestation.
2. Verify owner-decision and policy bytes/hashes and exact approval scopes/IDs. A baseline approval is not certification or training approval.
3. Verify both manifests, every row/UID/book/reference, conversion summary, all mapped images, both checkpoint hashes, strict checkpoint load/charset/head shape, source hashes, and environment. No model forward.
4. Write `preflight.json` non-overwriting with `status:GO` only if every guard passes. Include all 3,709 UID/source-path/image-SHA/dimension records, arm metadata, config digest, and `inference_executed:false`. On a valid card with failed evidence, write `status:BLOCKED_NO_INFERENCE`, structured reasons, and no GO. Never print a traceback or secret.

`run`:

1. Require an existing GO preflight matching the card and current input bytes; no preexisting journal/result or unexpected output files. Revalidate the complete card, manifests, all images, checkpoints, config, and source/environment before the first forward.
2. Execute arms sequentially, loading one model at a time. Stop on first failure; no resume or retry in the same run.
3. On success emit `result.json` with `status:CAPTURED_NON_CERTIFYING`, never `PASS` or `VALID`. On any runtime drift/failure emit `status:INVALID`; retain partials, do not start the next arm, and never score a partial run.

Exit codes: 2 card/approval/config error; 3 preflight evidence NO-GO; 4 output conflict; 5 runtime INVALID; 0 only for preflight GO or completed non-certifying capture. Empty prediction text is valid evidence, not a runtime error.

## 5. Prediction persistence and integrity

For each arm, create `<arm>.jsonl.partial` with exclusive create. Write and `fsync` each record immediately. Only after all rows and the trailer succeed, atomically promote to `<arm>.jsonl`; a partial is never promoted after failure.

Records:

- `header`: schema/run/card SHA, arm/checkpoint ID+SHA, cohort+manifest SHAs, conversion-summary SHA, charset SHA/backbone/class count, source/environment/config digests, and all prohibition flags;
- one `row` per UID: index, UID, book, mapped source path, raw-image SHA, original dimensions/mode/format, input-tensor SHA256+shape+dtype, logits shape/dtype and `finite:true`, exact raw `prediction`, prediction SHA256/codepoint length, elapsed milliseconds. **Never persist logits, tensors, references, CER, or aggregate scores.** Tensor hashes are allowed; tensor values are not;
- `trailer`: exact row count, empty-prediction count, deterministic row-hash chain, and completion timestamp.

Before each row's forward, rehash its image and compare with preflight; after preprocessing compare its tensor hash with the other arm at final cross-arm validation. This is only a capture-integrity check within the single diagnostic card, never comparator scoring or a metric delta. Check logits are finite, batch=1, classes=260, frames>0. Exact `decode_greedy` output is written without stripping or normalization.

`result.json` links card/preflight/journal hashes and checks row-for-row UID order, image SHA, input-tensor SHA, and config digest across arms. Any mismatch, duplicate/missing row, write/fsync error, source drift, decode exception, non-finite output, or shape violation makes the entire run INVALID. No policy-gate scoring or historical comparison is part of this runner.

## 6. Required synthetic tests

All fixtures use temporary directories and tiny seeded `hrnet_w32` 260-class checkpoints with `pretrained=False`; no real checkpoint, cohort, image, `data/`, or `logs/` access. Explicit test cards may use three rows/custom books, never an environment override.

Cover at minimum:

1. Strict card/schema/prohibition/sidecar/output-root/approval/hash tests; no bypass options.
2. Manifest count/order/duplicate/misalignment/empty-reference/book-count failures before any forward.
3. Exact source map: missing file, symlink, outside root, corrupt/truncated image, forbidden collection, ambiguity, and any incomplete coverage; no fallback search.
4. Preflight GO has full per-UID image bindings and `inference_executed:false`; spy proves no model forward.
5. Checkpoint SHA/charset/backbone/head/strict-load failures; no network/pretrained download.
6. Wide-line retention, exact tensor geometry/dtype/hash, raw greedy text including empty strings, no normalization/strip.
7. Successful two-arm synthetic capture with row-for-row UID/image/tensor/config equality, non-overwrite, no `.npy/.npz/logit` files, and `CAPTURED_NON_CERTIFYING`.
8. Non-finite logits, decode exception, mid-run image mutation, journal write failure, and second-arm failure produce INVALID, retain partials, and prevent scoring/next arm.
9. Cross-arm UID/image/tensor/config drift and row-count mismatch are INVALID.
10. Existing preflight/journal/result paths preserve original bytes; card bytes remain unchanged; malformed inputs return structured errors without traceback leakage.

Run worker ruff/focused tests, then parent ruff, both CAP-004 and POL-003 focused suites, and full `./scripts/verify.sh`. Independent DeepSeek reviews the integrated runner before any real preflight or inference.

## 7. Execution gates and rollback

Real preflight is allowed only after owner decision/policy persistence, Kimi integration, synthetic tests/full verify, and independent DeepSeek CLEAN. Real inference additionally requires a real preflight `GO` with 3,709/3,709 source coverage and every checkpoint/config/source guard green. The reserved Neon post-test review, if available, receives only the scoped inline runner diff/test evidence and at most three execution-gate questions under the no-search rule. A 403 is logged with no substitute or Neon claim; it does not permit weakening any gate.

After capture, persist hashes and stop. Do not automatically score, interpret, compare with historical journals, select a model, train, publish, or launch another arm. Any later diagnostic scoring requires its own scoped specification and uses only these fresh aligned diagnostic predictions, never certification evidence.

## 8. Review round 1 — controlling corrections and owner gates

Independent review `qalam-cap004-spec-review-20261208-r1` returned ISSUES FOUND. The following corrections supersede conflicting earlier text.

### 8.1 Owner approval is a prerequisite, not a fallback

The `/tmp/qalam-alto` → `logs/z0z5-2026-12-07/alto-regenerated` map is **proposed and NOT YET OWNER-APPROVED**. Owner decision B alone does not authorize that pixel source. No capture preflight may read those images until an explicit owner map approval names the old root, new root, conversion-summary path+SHA, exact 3,709-file source-proposal/tree digest, and `diagnostic_capture_only/non_reproduction` scope. Before that record exists, the production preflight must return `BLOCKED_NO_INFERENCE` before image reads.

`PRINT-PRO-QUARANTINED` / `print_pro.pt`, SHA256 `680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a`, is a fourth artifact not covered by the three comparator approvals. It requires explicit owner approval for `diagnostic_capture_only`, with no scoring/training/selection/logit capture, or the second arm must be dropped. No Print Pro model read or forward is authorized by this spec alone.

### 8.1a Owner delegation resolves the two approval gates

At 2026-12-08T10:12:50Z the owner said not to require hash-file inspection and to choose the best-results option. `owner-delegation-2026-12-08-r1.json`, SHA256 `85fd9be7e6d11931acffdc1afe29e8a0cd9e409fb9fe0c03e36dbc2ccc94ab0c`, records that explicit delegation and Kimi's choices: approve the complete 3,709-file source map/tree for diagnostic non-reproduction capture and approve `PRINT-PRO-QUARANTINED` for diagnostic capture only. Both arms are fixed before capture; no model is selected by results. This grants no scoring/training/selection/certification/logit-capture right. Policy revision 3 carries the same record. The earlier blocked language is historical; implementation may proceed under the fixed capture contract.

### 8.2 Proposal-only source inventory

To give the owner exact evidence for the map decision, DeepSeek may create only `print-diagnostic-source-proposal-2026-12-08-r1.json` in the isolated worktree. This is **not capture preflight and not inference**: do not read checkpoints, execute a model, score, or create a GO artifact. Read only the two approved manifests and their exact 1:1 mapped image paths after verifying both manifest hashes, 3,709-row alignment, UID order, and book counts. Never scan directories or use basename fallback.

The proposal records old/new roots, conversion-summary path+SHA, UIDs, relative image paths, raw-byte SHA256, dimensions/mode/format, book counts, and a `tree_sha256` over canonical JSON rows sorted by UID. It contains no reference/prediction text and is labeled `PROPOSED_NOT_AUTHORIZED`, `inference_allowed:false`. The owner can then approve or reject the exact tree digest. Any missing/ambiguous/outside/symlinked/undecodable path means the proposal is `BLOCKED`, not a source approval.

**Proposal result:** `print-diagnostic-source-proposal-2026-12-08-r1.json`, artifact SHA256 `7ed2fc923b15776cc60bb2ccb3798ab79dd1d3a57e183799e1b697404205ca8e`, tree SHA256 `356312323b3276f99e49320d988ea027e73156d66b8a77955459181fdbabcc41`. All 3,709 exact mapped images passed: `mha=3234`, `vqait=475`, UIDs `r00000..r03708`. Kimi independently recomputed the canonical tree hash and validated schema/UID/hash/dimension/ASCII-only constraints. Its original status remains PROPOSED_NOT_AUTHORIZED and its bytes/hash are unchanged; the separate owner delegation in §8.1a is the approval record for the exact proposal+tree, not an edit to the proposal.

**Generation-to-subset binding:** conversion summary SHA256 `30aaa906a64b611b8be861beb1b14a91952f32bbdafb90c297e41df117ede258` is the record of the complete 3-book/4,146-line regeneration event. The source proposal and tree above are the exact 3,709-image, two-book diagnostic subset selected from that same event by the pinned manifests and UIDs. The card's `source_map` binds the event summary, proposal, tree, manifests, and every image hash as one indivisible provenance chain; it does not claim that all 4,146 regenerated lines belong to this cohort or that this is historical reproduction. No component may be re-minted or substituted independently.

### 8.3 Fixed production trust anchor

A card+sidecar is not itself approval. The runner must hard-pin `owner-delegation-2026-12-08-r1.json` and its externally recorded SHA256 `85fd9be7e6d11931acffdc1afe29e8a0cd9e409fb9fe0c03e36dbc2ccc94ab0c`, recomputed from the actual file bytes (no recursive self-hash field). Every value in its `capture_contract` and source-map/artifact choices is binding: exact card path/run ID, cohort/manifest/checkpoint hashes, source-proposal+tree hashes, source roots, conversion summary, full serving config, and output root. This owner record is the trust anchor and deliberately does not include the runner hash, avoiding a runner↔card hash cycle. Integrated runner/environment/source hashes are pinned in the card after integration; the card sidecar detects later card edits. Reject mismatches before content reads. Production accepts no arbitrary three-row/custom-book card. Synthetic tests use monkeypatched internal pin constants only—never CLI/environment test mode—and include a self-consistent fake card+sidecar rejection test. Card and sidecar use exclusive creation and are never rewritten.

### 8.4 Required technical corrections

- Final journal promotion is no-clobber (`os.link` to a previously absent final, then unlink partial, or `renameat2(RENAME_NOREPLACE)`); `EEXIST` preserves both files and returns INVALID/output conflict. Fsync the containing directory after create/promotion. Never use overwriting `os.replace`/`rename`.
- Read each image's bytes once per observation, hash those exact bytes, and decode/preprocess the same bytes via `BytesIO`. Hash each checkpoint before and after `load_owned_checkpoint`; any change is INVALID.
- `serving_config_digest` covers only shared device/batch/threads/seed/geometry/decoder/charset/normalization fields, never arm/checkpoint IDs or hashes. Different checkpoints with identical serving config pass; any shared-field change fails.
- Error reasons contain fixed codes plus UID/index/path/expected/actual hashes only—never raw reference or prediction text. A sentinel-reference test proves no leakage into artifacts or stderr.
- Reject symlinked source/output/card roots and every symlinked parent component, not only below-root links. Add root- and parent-symlink tests.
- Running without a matching GO preflight exits 3 before model/image reads; malformed or unreadable preflight JSON is also a missing/unusable GO (exit 3) before inference. Logit/tensor shape/dtype/finiteness are metadata, not logit capture; values remain prohibited. The row-hash chain uses canonical JSON and excludes elapsed time/timestamps. Use cached session fixtures for the full `hrnet_w32` synthetic checkpoints; do not alter the architecture or strict loader.
- `inference_executed` is truthful on every INVALID path: it becomes true as soon as `model(batch)` is invoked, and remains true after nonfinite/decode/image/journal/promotion failures. It stays false when revalidation or checkpoint loading fails before any forward. A failed first arm must not be reported as no-inference merely because no journal was promoted.

The owner source-map/tree and Print-Pro artifact choices are now persisted in the delegation record. Runner implementation may proceed under that anchor; real preflight/inference still requires integrated reviewed code, the immutable card, and all evidence guards.

## 9. R2 operational retry after r1 interface abort (controlling addendum)

R1 was not a model or guard failure. The interactive tool returned `Command aborted` and the capture process disappeared. Read-only validation proved the baseline journal complete for 3,709 rows, SHA256 `9c329d57f4e19079276c34f4bd85568038bc1da5647e143a7bd646d8bc5079cb`, and the Print-Pro partial valid through 160 rows `r00000..r00159`, SHA256 `73d38249b51618283966c3afb16b80b491443e5c0fd904487725d669183c58a0`, with no trailer or `result.json`. R1 preflight remains SHA256 `2fd6427a3143fddc88b7073c0d0a894f4a0fee519153040270e614ef91b6fe31`. Every r1 byte is immutable evidence: never resume, move aside for a same-ID retry, synthesize a trailer/result, or overwrite any journal/card/preflight.

The owner repeatedly said `continue` after this interruption and the fresh-r2 preservation plan were reported. Neon pre-change plan review returned HEALTHY with no blockers: this is operational retry confirmation only, under unchanged owner decision SHA256 `1b0acf898dc239d2fb4f091ad09acc7580357237d5b3c8c9bd9e906d203e31aa` and original source/model delegation SHA256 `85fd9be7e6d11931acffdc1afe29e8a0cd9e409fb9fe0c03e36dbc2ccc94ab0c`. It grants no new model/source/performance/training/locked-test/Kaggle/publication/schedule right.

R2 delegation `owner-delegation-2026-12-08-r2.json`, SHA256 `6b969f3c91adba82579471e4d2b836651c990784ad316b05dcb1a4da8d3220e5`, is the new production trust anchor. It changes only run ID `cap004-print-val-select-3709-2026-12-08-r2`, card path `print-diagnostic-capture-card-2026-12-08-r2.json`, and output root `print-diagnostic-capture-2026-12-08-r2`; source/tree/manifests/checkpoints/serving/prohibitions remain identical. Policy revision 4 changes only its top-level delegation reference/status/execution wording; original source-map and Print-Pro registry approvals continue to reference r1.

Strict hash order: finalize r2 delegation and policy bytes first; worker updates only the runner anchor path/hash and corresponding production-pin tests; Kimi reviews/integrates those two files and runs 148 CAP +419 POL tests, Ruff, py_compile, full verify, and independent review; only then mint the r2 card+sidecar with final source/environment hashes and run one real preflight. Reserved post-test Neon review receives exact r2 hashes/GO before capture. Correct total forwards remain `2 × 3,709 = 7,418`; no count is hardcoded.

Immediately before launch, verify the r2 root contains only `preflight.json`. Launch only on full GO and review clearance, exactly once, using detached local `setsid`/`nohup` with stdin `/dev/null`, all output redirected to a named `/tmp` log, and PID recorded outside the output root. Return the launcher immediately, then verify PID survival and that no stray entries exist beyond preflight and the expected `.partial` journals. Monitor process and journal metadata read-only; chat status requests must not interrupt the process. No schedule/remote/Kaggle fallback. After CAPTURED_NON_CERTIFYING or INVALID, hash and audit outputs and stop: no scoring, interpretation, selection, training, certification, or publication. Any r2 interruption is preserved and requires a new explicit decision; no automatic r3.
