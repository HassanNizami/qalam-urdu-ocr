# EV-002 implementation and execution specification — Z0–Z5 diagnostics

**Owner:** Kimi lead/spec/integration. **Implementer:** DeepSeek V4.1 Flash, `reasoning_effort:"max"`, full-access, isolated no-commit worktree. **Review:** Kimi reviews every line before integration; reserved Neon post-test review follows the full suite.

**Authorization boundary:** zero-training diagnostics only. No training, locked-test inference, Kaggle operation, commit, push, upload, publication, or external transmission of `data/`/`logs/`. Never use UNB, ref400, ref345, NUST, or PUCIT to tune or certify. Print Pro remains quarantined/uncertified and UTRSet/UTRNet remains CC BY-NC-SA 4.0.

**Neon plan gate:** guard allowed one 12-Theo plan call, but the provider rejected it before any review (`9cac10815c3442bc9d7dab9e5297dc63`). No charge was recorded locally. This local spec is the documented fallback; the second/final Neon slot remains reserved for post-test review.

## 1. Verified inputs and frozen facts

Repository root: `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr`.

Primary retained directory:

```text
data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a
```

Kimi directly verified these files and hashes; no retained input may be edited:

| File | Rows | SHA256 |
| --- | ---: | --- |
| `val.jsonl` | 3,709 `{image,text}` | `53246446642f789e7b4e356903bfacf3b337291c9bb28d803151d58a53027d2f` |
| `val-eval.jsonl` | 3,709 `{uid,image,reference}`, `r00000`…`r03708` | `48e01551ea99611b9c0a0d66b4d582ece04fefe47c015664f57a9eb161955867` |
| `journal-base.jsonl` | 3,709 | `eb794d482fe7980364e89b2ef5c197904610c971c4e19131c7dacc731f124eba` |
| `journal-pro.jsonl` | 3,709 | `f3c3c00cb986623d6bbae038261290dcfed905d153e0c14de96bdb1702c72d84` |
| `retained.json` | — | `b19aef062571e86181f48a570efad854abaea1b3e4c89672ec35fc15b43a35c6` |

Frozen checkpoints:

- v5 baseline `data/models/qalam-1-print-v5-replay-70m.pt`, step 22,000, SHA256 `13db19181fd779bb2ac016336d675faeeb9af3b48abb5c38d8e4d9d3376e95c7`.
- Print Pro `data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/print_pro.pt`, step 16,500, SHA256 `680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a`.

Historical commands establish `--max-books 9 --max-pages-per-book 120`, greedy decoding, `--no-segment`, and CUDA in the original Print Pro evaluation. The driver omitted `--batch`; the current parser default is 16, but that value is **not cryptographically frozen to the executed run**. `/tmp/qalam-alto` is gone. The retained ALTO source has only `fasana_ajaib_1864` (22 pages), `mha_aab_e_hyaat_1913` (123), and `vqait_e_hind_1864` (28). Consequently full historical pixel/config reproduction is not presumed possible.

Traceable direct-train text currently available:

- `data/kaggle-push/jugaad-lines/amrul_lughat_1891`: 263 TXT+PNG pairs.
- `data/kaggle-push/jugaad-lines/azad_naseehat_1917`: 229 pairs.
- `data/kaggle-push/jugaad-lines/darbar_e_akbari_1922`: 135 pairs.
- `data/alto-ref/fasana_ajaib_1864`: 437 pairs.

This is 1,064 rows across four of six direct-train books. `hikayat_i_hind_1875` and `khatun_1906_3_4` are not locally available as raw train rows. Mixed/repaired Pro pools are not substitutes for their original raw targets. Z4 train coverage must therefore be labelled partial.

## 2. Files and ownership

New files:

1. `scripts/pro_zero_training_diagnostics.py` — single diagnostic runner, no production behavior changes.
2. `tests/test_pro_zero_training_diagnostics.py` — synthetic/unit tests only; no retained `data/` access.
3. `research/urdu-pro-evidence-and-sources/z0-z5-preregistration-2026-12-07.json` — Kimi-generated machine run card after code review and before any comparison.
4. `research/urdu-pro-evidence-and-sources/z0-z5-results-2026-12-07/z1.json`
5. `…/z4.json`
6. `…/z0.json`
7. `…/z2.json`
8. `…/z3.json`
9. `…/z5.json`

Edited documentation: `.ai/ROADMAP.md` (already active), the recon command correction (already reviewed), and `.ai/CEO_STATE.md` at completion. No other file is in scope.

Local disposable/evidence-working paths, never staged/diffed/deleted:

```text
logs/z0z5-2026-12-07/alto-regenerated/
logs/z0z5-2026-12-07/conversion-summary.json
logs/z0z5-2026-12-07/val-regenerated.jsonl       # only if full reproduction unlocks
logs/z0z5-2026-12-07/z0/                         # only if full reproduction unlocks
```

The implementation worktree is outside the repository and no commit is created. Kimi integrates only the two reviewed source files.

## 3. Runner contract

### 3.1 CLI

```text
../.venv/bin/python scripts/pro_zero_training_diagnostics.py z1 --run-card <run-card.json> --output <z1.json>
../.venv/bin/python scripts/pro_zero_training_diagnostics.py z4 --run-card <run-card.json> --output <z4.json>
../.venv/bin/python scripts/pro_zero_training_diagnostics.py z0 --run-card <run-card.json> --output <z0.json> --regenerated-root <crop-root> --conversion-summary <conversion.json> --z4-result <z4.json>
../.venv/bin/python scripts/pro_zero_training_diagnostics.py z2 --run-card <run-card.json> --output <z2.json> --z0-result <z0.json>
../.venv/bin/python scripts/pro_zero_training_diagnostics.py z3 --run-card <run-card.json> --output <z3.json> --z0-result <z0.json>
../.venv/bin/python scripts/pro_zero_training_diagnostics.py z5 --run-card <run-card.json> --output <z5.json> --z0-result <z0.json> --z4-result <z4.json>
```

`PYTHONPATH=src` is set for every invocation. The run card contains a top-level `schema_version`, `run_id`, `created_utc`, `global_invariants`, `source_files` (runner/tests and every reused implementation with SHA256), and `tests`. Each test entry contains:

```json
{
  "test_id": "z1",
  "preregistered": true,
  "comparison": "exact comparison performed before any result is observed",
  "kill_rules": ["explicit rule"],
  "inputs": [{"path": "relative/path", "sha256": "64 lowercase hex", "role": "..."}],
  "output": "research/.../z1.json",
  "command": "exact shell command",
  "fresh_inference": false
}
```

The runner must locate its matching test entry, require `preregistered:true`, require the output to equal the CLI output, verify every declared input SHA256 before comparison, and include the full run-card SHA256 plus actual prior-result hashes in its result. It must reject missing/mismatched inputs without writing a success result. The exact `command` recorded in the run card must match the invocation used by Kimi and is allowlisted to this runner's `../.venv/bin/python scripts/pro_zero_training_diagnostics.py <test-id> ...` form.

There is exactly one canonical run card for all six tests. Prior-result **paths are fixed now** (`…/z1.json`, `…/z4.json`, `…/z0.json`), so commands need no placeholders and a second card is neither required nor allowed. Prior results are deliberately not listed as hashed inputs at card-mint time because they do not exist yet. At each later test, the runner reads the required prior path, computes its current SHA256, requires its embedded `run_card_sha256` to equal the current canonical card hash, and records `{test_id,path,sha256,run_card_sha256}` under `prior_results`. Z1 has no prior; Z4 requires Z1; Z0 requires Z4; Z2 and Z3 require Z0; Z5 requires Z0 and Z4. This provides a verifiable chain without a self-referential card hash.

### 3.2 Common helpers

- `read_jsonl(path) -> list[dict]`: UTF-8, skip only blank lines, retain input order, fail on malformed rows.
- `sha256_file(path) -> str`: streamed bytes; named files only.
- `atomic_write_json_new(path, payload) -> None`: create parent, write/fsync a temporary file in the same directory, hard-link it to a previously nonexistent output (fail if output exists), then unlink only the temporary file. Never overwrite a result.
- `result_envelope(...)`: `schema_version`, `test_id`, `status` (`pass`, `kill`, `blocked`, or `partial`), `comparison_executed`, `kill_rules_fired`, `blockers`, `interpretation_allowed`, `run_card_sha256`, verified `inputs`, `prior_results`, `command`, `created_utc`, environment versions, and test-specific `data`.
- `normalize_identity(text)`, `normalize_nfc(text)`, and unchanged `normalize(text, EVAL)` are separate transforms. Do not call identity “RAW”; the repository's `RAW` preset still normalizes.
- `score_with_transform(refs, hyps, transform)`: use unchanged `metrics.edit_distance` and report the same estimands as `kaggle.protocol.score`: corpus-micro CER/WER percentages, mean/median per-line CER and share over 50. Empty-reference behavior must match `protocol.score`.
- `historical_block_scores(refs, hyps)`: use unchanged `bench.stitch.block_cer` (JIWER_COMPAT) and `metrics.word_error_rate(..., JIWER_COMPAT)` to reproduce `owned_eval.score_block` macro CER/WER/length ratio without importing or changing the model runner.

All JSON must be `ensure_ascii:false`, sorted keys, indented, finite-number-safe. No raw text corpus is copied into a research result; store UIDs, codepoints, counts, hashes, and at most short synthetic test strings. Per-UID pixel/status lists are allowed because they contain no transcript bodies.

## 4. Z1 — Unicode normalization audit

Inputs: `val.jsonl`, `val-eval.jsonl`, both journals, and hashes of `normalization.py`, `metrics.py`, `protocol.py`, and the runner.

Before comparing, assert:

1. `val.jsonl` and `val-eval.jsonl` each contain 3,709 rows; every raw `image` is identical and raw `text == reference` at the same index.
2. Val UIDs are unique and ordered `r00000`…`r03708`.
3. Each journal has exactly the same UID sequence, no duplicates, one record per input.

For every arm (`base`, `pro`) and side (`reference`, `prediction`), compare original text to EVAL and diagnostic NFC:

- Count changed lines and exact changed UID lists.
- Attribute EVAL changes by **replaying named normalization stages**: BOM/format removal, NFKC, NFC, documented Arabic-variant folds, tatweel removal, whitespace repair, and final NFC. The stage function is the classification oracle, not an ad-hoc linguistic judgement. Use deterministic `difflib.SequenceMatcher(autojunk=False)` opcodes only to inventory replacements/insertions/deletions by Unicode codepoint within each stage. Include `U+XXXX`, Unicode name where available, before/after codepoint, count, stage, and sorted affected UIDs. Do not treat SequenceMatcher's alignment as linguistic proof. NFC changes are canonically explained by the pinned standard-library transform; documented folds must match the exact normalization map.
- Separately inventory raw and transformed occurrences of Arabic/Persian yeh and keheh, Urdu/Arabic/ASCII digits, ZWJ/ZWNJ/tatweel, all whitespace and diacritics, heh `U+0647/U+06C1/U+06BE/U+06C2/U+06C3`, alef/hamza forms, `U+0629/U+06C3`, RLM/LRM/ALM and other bidi controls, and `۔،؟`.
- Report NFC-canonically equivalent changes separately from EVAL policy folds/removals. Zero coverage is a limitation, never a pass claim.

For each arm, score identical reference/prediction pairs under identity, NFC-only, and EVAL transforms using `score_with_transform`. Also compare the Pro-minus-base corpus-micro delta sign across transforms. This is reconciliation only, not a normalizer selection experiment.

**Kill rules:**

- raw `val.jsonl`/`val-eval.jsonl` target or image mismatch, journal UID/denominator mismatch;
- deletion of a letter, digit, or Urdu punctuation by a transform, or any removed bidi control/ZWJ/ZWNJ whose semantic neutrality cannot be established mechanically (conservative fail-closed);
- a change in non-control character order not explained by canonical composition;
- EVAL showing Pro improvement while identity and NFC do not agree in sign, or another irreconcilable raw/normalized contradiction;
- a result that diverges from the named-stage replay, or a meaningful deletion outside the pinned format/tatweel/whitespace stages. Identity means the untouched input string, not `normalize(..., RAW)`; ALM and other controls that remain present are coverage observations, not removals.

A kill sets `interpretation_allowed:false`; do not change normalization or scoring. If no kill fires, Z1 passes only as an audit of this val-select text, not as evidence that untested character classes are safe.

## 5. Z4 — charset/OOV and target integrity

Inputs: full val artifacts, all four traceable train text roots, `hrnet_ctc.py`, `owned_pretrain.py`, `owned_finetune.py`, `normalization.py`, and the Z1 result.

The actual preserved Kaggle mapping is:

```python
ref = str(text).strip()
target = [index[ch] for ch in ref if ch in index]
```

Do not substitute `src/qalam_ocr/train/data.py` or EVAL normalization for this path. EVAL lengths are a secondary diagnostic only.

For val and each train book independently:

1. Read raw targets before vocabulary filtering. Val UIDs come from `val-eval.jsonl`; train IDs are `<book>/<txt-filename>`.
2. Assert `build_charset()` has 260 unique entries, blank sentinel only at index 0, no unknown sentinel, and a one-to-one nonblank character mapping.
3. For each target report raw length, `.strip()` length, EVAL length, model-target length after the exact filter, removed count, per-codepoint OOV counts and sorted affected IDs. Audit both raw-versus-stripped and stripped-versus-model-target differences.
4. Report empty raw/stripped/EVAL/model targets and reasons. A nonempty stripped target becoming empty is a kill, not a silently skipped row.
5. Include train coverage `{books:4, rows:1064, expected_books:6, expected_rows:5196, partial:true}` and name missing books. Never infer their OOV as zero.
6. Propagate Z1 status. Z4 still performs its independent raw-target audit after a Z1 normalization kill, but no recognizer interpretation is allowed.

**Kill rules:** any silent model-target stripping `>0%`, unexpected blank/unknown mapping, nonempty-to-empty target, duplicate/inconsistent charset, or unexplained empty target. Set `recognizer_error_interpretation_allowed:false` on any kill. Do not patch the charset/training contract in this task.

## 6. Z0 — offline reproduction, pixel recovery, and fresh-inference gate

Inputs: all val/journal/historical report files, both checkpoint hashes, `protocol.py`, `metrics.py`, `normalization.py`, `bench/stitch.py`, `owned_eval.py`, `alto_lines.py`, both preserved drivers, and Z4 result.

### 6.1 Offline journal reproduction

- Repeat the UID/image/reference integrity assertions.
- Recompute EVAL `protocol.score` per arm and per book. Use an **exact tier** only for full-precision retained fields: `pro-print.json.base/pro.{micro_cer,micro_wer,median_line_cer,share_over_50}` and the full-precision per-book micro CER values in `per-book-validation.json`, with absolute tolerance `1e-10`. Label the latter `local_regeneration`, not kernel-attested output.
- Use a **rounded tier** for values whose producer rounded them: owned-eval macro CER/WER at 2 decimals and length ratio at 3, plus the retained paired mean-delta at 4 decimals. The tolerance is `0.5 * 10^-decimals + 1e-12`. Reproduce owned-eval exactly as `100*mean(block_cer(ref,[text])["cer"])`, `100*mean(word_error_rate(ref,text,JIWER_COMPAT))`, and `mean(block_cer(...)["len_ratio"])` before rounding. Compare `protocol_mean_line_cer(pro)-protocol_mean_line_cer(base)` to the retained paired mean delta; never equate the EVAL per-line mean with the JIWER block macro. A mismatch in a present exact-tier field or beyond a rounded-tier tolerance is a kill; absent fields are `not_retained`, never fabricated blockers.
- Report corpus-micro CER, equal-book macro of the two book-level micro CERs, legacy per-line diagnostic CER, micro WER, empty-output rate, and normalized length-ratio `<0.5`/`>1.5` counts per arm. No bootstrap interval is computed or borrowed.
- Any UID/denominator/reference mismatch, duplicate/missing output, unexpected score mismatch, or source/hash drift is a Z0 kill and blocks all later journal-based comparisons.

### 6.2 Pixel regeneration and comparison

Kimi runs this exact command only after the run card exists and the output path is new:

```bash
../.venv/bin/python kaggle/alto_lines.py \
  --repo-root data/alto-src \
  --out logs/z0z5-2026-12-07/alto-regenerated \
  --max-books 9 \
  --max-pages-per-book 120 \
  > logs/z0z5-2026-12-07/conversion-summary.json
```

For every val UID, map the original `/tmp/qalam-alto/<book>/<stem>.png` to the regenerated path. Resolve exactly one comparator root by book: `vqait_e_hind_1864` uses `data/alto-ref-vqait/<book>/<stem>.png`; every other val book uses `data/alto-ref/<book>/<stem>.png`. Verify the path book matches the resolved root book; absence in that single root is `missing_comparator`, not ambiguity. Compare retained and regenerated text where available and decoded grayscale pixels using shape plus `numpy.array_equal`; never compare PNG bytes as the reproduction criterion. Persist per-UID `pixel_equal`, `pixel_different`, `missing_regenerated`, `missing_comparator`, `text_mismatch`, or `ambiguous` and aggregate counts.

### 6.3 Fresh-inference gate

Full fresh inference is permitted only if all 3,709 UIDs have exactly one regenerated image and one matching retained comparator with equal pixels/text, offline reproduction passes, and the original geometry/device/batch/code/config can be frozen. Otherwise set fresh reproduction `blocked`, do not create a rewritten reference manifest, and do not run `owned_eval.py`. A partial subset is never promoted to full val-select evidence.

Any fresh inference is outside EV-002 and requires a **separate explicit owner authorization plus a new pre-registered run card**, even if the pixel gate unexpectedly passes. CPU cannot silently replace the documented CUDA config; any device/config drift blocks exact reproduction. The batch default is recorded as unproven, not promoted to a frozen executed flag. No fresh inference is included in the initial six commands.

Z0 can therefore pass offline checks yet remain `blocked` for exact full prediction reproduction. Pixel mismatch is a kill; missing coverage is a blocker.

## 7. Z2 — greedy/beam/LM parity

Inputs: `ctc_beam.py`, `hrnet_ctc.py`, `predict.py`, Z0 result, and the old retained `data/kaggle-push/logit-dump-out/logits.npz` plus `index.json` if their basic schema is valid. These old arrays are **not Print Pro logits and not val-select**; no CER or tuning is allowed.

1. Require Z0 offline journal integrity to be non-killed. A missing fresh Print Pro logit capture is a blocker, not permission to reuse ambiguous outputs.
2. Require index rows with unique integer `i`, string `split`/`text`/`greedy`, and a corresponding `logits_<i>` key. Validate each selected old array is finite, 2-D, with consistent class count and matching index ID. Record dtype/shape and old charset-binding limitation.
3. Compute greedy token IDs with the same repeat/blank collapse as `decode_greedy`. Compute `prefix_beam_search(..., blank=0, beam=1, chars=None)` on the identical array and compare its returned prefix tuple to those IDs exactly. `chars` is used only for LM scoring and is irrelevant with `lm=None`; **do not pass the 260-class `build_charset()` to these 182-class arrays**. The function returns token IDs regardless of `chars`.
4. Pre-registered early stop: halt on the first ID mismatch, persist processed count and mismatch index/ID sequences, fire the implementation-bug kill, and prohibit wider-beam/LM claims. If no mismatch occurs after all old rows, the old mechanism probe is consistent only at ID level; Print Pro Z2 remains `blocked` because the old charset mapping and Print Pro logits are unavailable.
5. Synthetic tests must separately cover exact text parity on one-hot logits and a known non-parity case. No wider-beam or LM execution is in scope. No corpus-micro interval is needed because no eligible wider-beam comparison may occur after a mismatch; if no mismatch, Print Pro is still blocked before one.

**Kill rule:** any beam-1/greedy ID or text mismatch. This stops decoder claims even though the old arrays are mechanism-only; it does not measure Print Pro CER. LM remains blocked independently by untraced rights/corpus/val-select overlap.

## 8. Z3 — geometry and serving parity

Inputs: `owned_pretrain.py`, `owned_finetune.py`, `owned_eval.py`, `owned_recogniser.py`, `predict.py`, `hrnet_ctc.py`, and Z0 result. Use deterministic synthetic PIL fixtures only; no ref345 or quarantined images.

Fixtures must include narrow, wide, under-32-height, and asymmetric corner/edge patterns. Narrow means `round(32*w/h) <= 800`: base preprocessing must return a tensor. Wide means that ratio exceeds 800: base `owned_pretrain.preprocess` returns `None`, while the fit/eval/serving paths must return tensors without silently dropping the line. For each fixture call:

- `owned_pretrain.preprocess(image, 800)` (train narrow contract, including `None` skip);
- `owned_finetune.fit_preprocess(image, 800)` (wide training fit and vertical placement);
- `owned_eval.fit_line(image, 800)` (historical eval);
- `predict.prepare_line(image, 800)` (owned serving).

Record input/output shape, wide/skip disposition, dtype, min/max intensity, tensor SHA256, exact array equality across paths, interpolation/flip/padding metadata, resolved width multiple, and expected owned temporal width `ceil(width/4)` from the pinned implementation. Include a directional fixture proving horizontal flip and trailing pad behavior.

**Kill rules:** narrow train/eval/serving tensor mismatch; horizontal flip/order or trailing-pad inconsistency; wide train-versus-serving vertical-padding inconsistency; non-multiple resolved serving width; temporal-shape mismatch; or silent wide-line exclusion in eval/serving. Distinguish aspect-resize differences from pad/order defects in the data. Kill means no geometry adoption/CER claim, not permission to change production geometry. MCP UTRNet output is not Print Pro serving parity and is excluded from this runner. Full val-select geometry remains blocked wherever Z0 pixels are missing.

## 9. Z5 — deterministic error decomposition and oracle gate

Inputs: val-eval and both journals, unchanged `metrics.py`/`normalization.py`, Z0 result, and Z4 result. Require Z0 offline integrity non-killed.

For each arm on EVAL-normalized text:

- Compute a full Levenshtein DP matrix and deterministic backtrace. At `i==0` the only move is insertion; at `j==0` it is deletion. Otherwise tie-break match/substitution first, deletion second, insertion third. Let matches be `M`; assert `S+D+I == edit_distance`, `M+S+D == len(ref)`, and `M+S+I == len(hyp)` for every row.
- Aggregate substitutions/deletions/insertions, empty-output rate, length ratio `<0.5` and `>1.5`, per-book micro CER/edit counts, and the worst 50 UIDs by per-line CER then UID. Store counts and IDs, not full corpus transcripts.
- Keep segmentation/reading-order attribution separate. Historical journals are single-line outputs and cannot supply a page-vs-oracle control.

Human-oracle status is always `blocked` unless genuine human page-line boxes and gold are explicitly supplied. ALTO/model boxes are not human oracle. If Z4 fired its target-integrity kill, decomposition may be persisted as mechanical counts with `interpretation_allowed:false`; no recognizer-bottleneck or segmentation conclusion may be drawn. If Z0 journal integrity kills, do not decompose the journals.

## 10. Focused tests

DeepSeek must add synthetic tests for at least:

1. run-card required/missing/hash-mismatch rejection and no output overwrite;
2. identity/NFC/EVAL score distinctions and exact changed-UID/codepoint inventories;
3. semantic-deletion/bidi kill behavior and raw val/reference mismatch;
4. exact 260-class mapping, raw `.strip()` filtering, nonempty-to-empty and partial-train coverage;
5. UID order/duplicate detection and historical-score helper consistency on small examples;
6. decoded-pixel equality despite different PNG encoding bytes, plus shape/pixel mismatch/missing cases;
7. beam-1/greedy one-hot text parity and a realistic non-parity kill; early-stop behavior;
8. narrow owned train/eval/predict tensor parity, wide geometry mismatch, flip/pad direction, and width rounding;
9. Levenshtein S/D/I tie-break and equality with unchanged `edit_distance`, empty/length tails, and Z4 interpretation propagation;
10. exact/rounded verification tiers, fixed-path prior-result card-hash chaining, single-book comparator resolution, and a synthetic CLI/run-card smoke chain;
11. no test reads `data/` or `logs/` and no production scorer/normalizer is modified.

Run focused tests, changed-file ruff, then full `./scripts/verify.sh`. Inspect actual outputs and failures; never weaken a failing check.

## 11. Execution and persistence protocol

1. Integrate the reviewed runner/tests; run focused synthetic tests before any retained-data comparison.
2. Generate the run card with full runner/test/source/input hashes and exact fixed-path commands. Its write must precede Z1. Record its SHA256 externally in the final state. Do not include the card's own hash inside itself; every result embeds the computed card hash, and later tests verify prior results against that same hash.
3. Execute strictly Z1, Z4, Z0 (conversion then audit), Z2, Z3, Z5. After each process exits, immediately validate/read its JSON and record the outcome in `.ai/CEO_STATE.md` working notes. Never rerun over an existing result; a corrected run needs a new run ID and new pre-registration.
4. Respect kill scope: Z4 blocks interpretation/adoption but permits mechanical audits; Z0 offline integrity kill blocks Z2 old-logit processing and Z5 journal decomposition; Z2 mismatch blocks only decoder claims; Z3 mismatch blocks geometry claims; human-oracle Z5 remains blocked independently.
5. Run full verification and named-file diff/secret review excluding `data/` and `logs/`; invoke the reserved Neon post-test review with the run card, actual results, tests, diffs, and unresolved findings.
6. Update CEO state and ai-control ledger with exact verified/pending outcomes, budget, and the rebuilt single 80-minute schedule. Stop before training or locked-test reads and request the owner's retention-margin/tail-policy lock plus explicit authorization.

## 12. Independent spec-review adjudication

A second 0-Theo DeepSeek worker reviewed the spec against source while implementation ran. Kimi accepted and incorporated the material corrections: exact-versus-rounded Z0 verification tiers; explicit separation of EVAL per-line means from JIWER block macro; deterministic prior-result card chaining; stage-attributed Z1 transitions; book-deterministic comparator roots; an explicit separate-authorization boundary for every fresh inference; formal old-logit schema; narrow/wide fixture definitions; complete Levenshtein match invariants; unproven historical batch labeling; and synthetic chain/rounding tests.

Kimi rejected suggestions that contradicted the actual code or pre-registered protocol: the old 182-class arrays must not use `build_charset()`'s 260 classes (`chars` is irrelevant with no LM); the exact Kaggle `str.strip()` mapping must not be replaced with EVAL whitespace; a measured wide train-versus-serving padding inconsistency still triggers the protocol's Z3 kill even when the difference is already documented; and Levenshtein length identities must include matches (`M+S+D`, `M+S+I`), not substitutions/deletions alone. No review assertion was treated as a diagnostic result.

### Integration review round 1 — changes required

Kimi read every line of the returned 2,114-line runner and 721-line test file. The worker's 44 synthetic passes and ruff pass do not establish integration readiness. Required corrections before execution: fix the `azad_naseehat_1917` slug and split train-root mapping; kill on every partial silent target removal, not only nonempty-to-empty; require all six card entries and full invariants; verify declared sources and actual invocation; make EVAL stage attribution sequential and allow only the pre-registered tatweel/whitespace removals; decode historical Z0 reports at their actual base/pro/eval/paired nesting; validate converter config from the card and raw summary counts rather than nonexistent raw CLI-flag fields; sort old-logit IDs numerically; permit Z2/Z5 mechanical work when Z0 is blocked only on fresh pixel/config coverage but not after an offline-integrity kill; add Z0 EVAL length tails; move text-mismatch UIDs out of pixel-equal counts; and parameterize only the synthetic row count so end-to-end fixtures exercise real success paths. Production remains exactly 3,709 rows and fresh inference remains prohibited. Each defect needs a regression test. The second DeepSeek health checkpoint independently warned against executing Z1/Z4 under a partial card, so the complete six-entry card contract stays unchanged.

### Final independent review adjudication

The final read-only reviewer returned ISSUES FOUND. Kimi verified its `run_z1` prior-path allegation false: the implementation already calls `prior_records(card,{})`, and the two-row chain reaches Z1 successfully. Its claim that Z2 non-parity is only a policy distinction does not relax the original protocol: raw `decode_greedy` and beam-1 must match exactly, so candidate-pruning/prefix behavior that breaks that identity remains the pre-registered implementation kill. Accepted hardening only: derive the fold map from the live pinned normalization module; record the actual conversion-summary SHA256 and a readable malformed-summary blocker; require the conversion command in the card; and label the Z2 mismatch as the raw-argmax/beam implementation-contract failure without changing the kill. Production paths will be absolute, `kaggle/alto_lines.py` will be a declared Z0 input, and the future conversion summary will be hash-bound at runtime rather than impossibly pre-hashed at card minting.

## 13. Rollback

If implementation or review fails before execution, remove only the new runner/tests/spec/run-card/result files and the EV-002 edits made by this prompt; do not touch any pre-existing dirty file or retained evidence. If a diagnostic produces a kill, do not “fix” it by deleting the result or changing the scorer—retain the kill and stop the affected interpretation axis. Worktree cleanup may remove only the agent-created isolated implementation worktree after integration; no repository history or user file is rewritten.
