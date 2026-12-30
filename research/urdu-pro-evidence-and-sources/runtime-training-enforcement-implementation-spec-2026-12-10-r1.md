# Runtime training enforcement — corrected master and Phase 1 implementation spec

Status: owner-authorized implementation design, revised after Gemini 4 Neon pre-change review. No real training, inference, model/asset approval, locked-test access, certification, commit, upload, Kaggle action, publication, or schedule mutation is authorized by this document.

## 1. Authority and evidence boundary

The owner wrote: “everything approved ask ure neon boss to confirm that its ok to confirm all this aswell”, then explicitly directed use of the Gemini 4 Neon model ID.

Kimi's conservative interpretation, confirmed valid by Neon with a guardrail:

- The owner authorizes refactoring/wiring the standalone binder and delegates selection of the technical authorization profile to Kimi.
- Conversational approval does not create a real public key, signed asset allowlist, signed registry/generation/correction/training cards, approved ancestors, or an exact real base artifact/digest. Neither Kimi nor Neon may invent or confirm those facts.
- Actual training remains denied until genuine trust and signed run artifacts exist and match. No actual training or real base approval follows from this implementation work.
- Numeric policy, locked-test prohibition, external-action prohibitions, EV-002/POL-003/CAP-004 immutability, and restricted-model quarantine remain unchanged.

Neon returned ISSUES FOUND (HIGH) and permitted specification drafting, not implementation before corrections. Every finding is incorporated below. Neon plan review was recorded at 12 Theos. No Neon assertion substitutes for tests or code inspection.

## 2. Frozen pre-Phase-1 baseline

Verified scoped hashes:

- `scripts/qalam_train_input_binding.py`: `fe90bd439da2dc45881047634e46aefc519af1ad609535397e7882b8c43988a5`
- `tests/test_qalam_train_input_binding.py`: `ebdcbde87ac29c46f0f5b5b6bed91881458acb4ce62d89d0863626f3c8bfacb9`
- `src/qalam_ocr/train/__init__.py`: `d57fd7489ae2ff3e9d234105ffa24d8d3222a6856426565069681b2204985df9`
- `src/qalam_ocr/train/cli.py`: `ae7d917e9e3a469839afb011914e53a240f9d909abd3f4a62d904389d46cc031`
- `src/qalam_ocr/train/config.py`: `bbf8e457a18e547b975915b0a7970a4303876e36217693a9f76555c3bf6a0372`
- `src/qalam_ocr/train/data.py`: `fbbdd57619f31c440f75bd0cb445509a45d3c91613208f310ef6a28fd31ddf75`
- `src/qalam_ocr/train/sft.py`: `6aeb1ef1977d58f506111c75e76494448ccad91eebe93641571bf7be349c36de`
- `src/qalam_ocr/train/grpo.py`: `91e3d1762daa6d40b92fab5e097d1267c5c16180a270e49c3a613d5ee6546373`
- `pyproject.toml`: `c1f5fe4d01f220e3506306fb8ff6907910601b8d2c3f9c4d225adcab35a18b9c`

The 24-entry pre-existing tracked dirty-worktree manifest was captured before implementation in `/tmp/qalam-runtime-pre-phase1-dirty-files.txt`, SHA256 `9f5ddbda796ca62beabb8a7db58b02a7a65683c9a164e1f7f21a6e8ebb732f4e`. It is a rollback inventory, not permission to stage, diff, delete, or transmit `data/` or `logs/`. Preserve every unrelated dirty change.

`cryptography` 50.0.2 and its Ed25519 implementation are already present in `../.venv`; no installation is needed. Phase 1 must not import it.

## 3. Corrected authorization profile (implementation in Phase 7 only)

### 3.1 Envelope and exact signing bytes

The envelope has exactly two members, `payload` and `signature`; unknown members deny. `signature` has exactly `alg`, `key_id`, and `value`.

- `alg` is exactly `Ed25519`; no algorithm negotiation.
- `signature.key_id == payload.key_id`.
- `value` is canonical standard Base64 with padding. Decode with strict validation, require exactly 64 signature bytes, and re-encode to require the identical string. Reject whitespace, URL-safe alphabets, trailing data, and non-canonical padding.
- Public keys are exactly 32 bytes and use the same canonical Base64 rule in the trust document.
- Signing input is exactly `b"qalam-training-authorization/v1\x00" + canonical_payload_bytes`, verified with PureEdDSA through `cryptography.hazmat.primitives.asymmetric.ed25519`.
- Canonical payload bytes are `json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")` after strict schema validation.
- Strict JSON parsing rejects duplicate keys at every depth, non-UTF-8 input, lone surrogates, non-finite numbers, and every float anywhere in the payload. Only null, booleans, integers, strings, arrays, and objects are allowed. Envelope input is at most 262,144 bytes; payload depth is at most 32 and total container/scalar nodes at most 16,384. Excess denies before signature verification.

The Phase 1 binder remains standard-library-only. `cryptography` is isolated inside the Phase 7 authorization module and imported lazily; missing/incompatible crypto denies authorization and never falls back to handwritten crypto or an unsigned mode.

### 3.2 Payload binding

The strict payload schema binds exactly:

- `schema_version = qalam-training-authorization/v1`, `key_id`, `run_id`, `nonce`, and one `stage` (`sft` or `grpo`; dry-run is rejected);
- `issued_at`, `not_before`, `expires_at` as RFC 3339 UTC timestamps with `Z`, integer seconds, and no offsets/fractional seconds;
- `integrity_report_schema_version`, `integrity_report_sha256` over the canonical full report, `binding_sha256`, `effective_config_schema_version`, and `effective_config_sha256`;
- exact raw-file SHA256 declarations for the versioned permissive asset allowlist, signed registry, generation/correction cards, and separate pre-registered training card;
- approved asset/ancestor identities and immutable revisions, with strict bounded lists and no unresolved/tainted entries;
- exact local base model ID, immutable 40-hex revision, and exactly one raw `sha256` or domain-separated `tree_sha256` declaration matching the integrity evidence;
- `resume_mode`: `none` or `safe_checkpoint`. `none` requires null resume digest and parent run ID. `safe_checkpoint` requires an exact safetensors/raw-or-tree digest and signed parent `run_id`; a fresh-run token cannot authorize a checkpoint;
- the selected loop/entry-point semantics through the effective config, not a duplicate stage field.

Digest domains must be explicit: raw artifact digests are SHA256 of exact raw bytes; effective config and full integrity report digests use their specified canonical bytes; tree digests use `qalam-local-base-tree/v1`. No cross-domain comparison is allowed.

`run_id` matches `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` and `nonce` is exactly 64 lowercase hex characters (256 bits). The ledger envelope digest is SHA256 of the canonical complete two-part envelope, including its signature.

### 3.3 Owner-pinned trust root and test injection

Production trust is read only from the fixed per-user path `<account-home>/.config/qalam-urdu-ocr/training-authorization-trust.json`, where account home comes from the OS account database (`pwd.getpwuid(os.getuid())`), not `HOME`, CLI, run config, envelope, workspace, or environment.

- No production CLI flag, config key, environment variable, or public library argument may supply/override trust roots, public keys, ledger locations, freshness constants, or replay policy.
- The trust schema is strict and versioned, mapping key IDs to 32-byte public keys with validity windows and a revocation list. Unknown fields, duplicates, empty keys, expired keys, revoked keys, and ambiguity deny.
- The file and every traversed component are opened with descriptor-relative no-follow checks. Existing components must be owned by the current UID and not group/world writable; the trust file is mode 0600 and its containing Qalam directory mode 0700. Absent, empty, malformed, or unreadable trust unconditionally denies.
- There is no built-in/default production public key. Test keys and timestamps may be injected only into underscore-private pure verifier/ledger functions by tests. This dependency-injection surface is unreachable from production CLI/config/environment and is never used by public training entry points.
- No private key is generated, stored, requested, printed, or committed by this work.

### 3.4 Freshness and rollback resistance

Kimi-chosen fail-closed operational constants, surfaced for owner awareness and fixed in code (not runtime-overridable):

- `MAX_TTL_SECONDS = 900` (15 minutes);
- `MAX_SKEW_SECONDS = 60`;
- `MIN_EPOCH_FLOOR = 2026-12-10T00:00:00Z`.

Require `issued_at <= not_before < expires_at`, both `expires_at - issued_at` and `expires_at - not_before` at most 900 seconds, `issued_at <= now + 60 seconds`, `not_before <= now < expires_at`, and `now >= MIN_EPOCH_FLOOR`. Parse with a strict UTC parser; naive/offset/fractional/leap-second forms deny.

The ledger's maximum immutable `consumed_at` is the persisted UTC high-water mark. Under the exclusive final-consumption lock require `now >= ledger_max_utc`; wall-clock rollback therefore cannot revive an expired token. Tests cover rollback, exact boundaries, future issuance, excessive TTL, malformed timestamps, and the epoch floor.

### 3.5 Atomic one-shot ledger and burn-on-launch

Production replay state lives only at `<account-home>/.local/state/qalam-urdu-ocr/training-authorization-ledger`, resolved from the OS account database. It is outside the workspace, `/tmp`, model/data roots, and run output directories. Deleting an output directory never resets replay protection. No CLI/environment/config override exists.

- Existing path components are current-UID-owned and not group/world writable; Qalam-created directories are 0700 and files 0600. Every component and file uses no-follow/descriptor-relative validation. Symlinks, unexpected types, ownership/mode anomalies, and I/O errors deny.
- Acquire an exclusive `fcntl.flock` on a fixed mode-0600 lockfile for the final check-and-consume. Reverify authorization freshness, exact integrity/config/base/resume binding, and ledger state under this lock.
- Enforce uniqueness of `run_id`, `nonce`, and `envelope_digest` independently across all strict immutable claim records, not merely as a composite tuple. Reuse of any one value with different others denies.
- Each claim records schema version, all three uniqueness values, key ID, stage, integrity/config/base/resume bindings, and integer-second UTC `consumed_at`. Its filename is the envelope digest with a strict suffix. Create using `O_CREAT | O_EXCL | O_NOFOLLOW`, write canonical bytes, fsync the file, fsync the parent directory, then release the lock. Corrupt/unknown/duplicate records and partial failures deny.
- The maximum `consumed_at` across valid claims is the high-water mark; no separate mutable high-water file is required. A new claim cannot predate it.
- Burn-on-launch: consume only after all read-only integrity/auth/base/resume checks pass and immediately before the first training/backend/output side effect. Any later crash, OOM, SIGKILL, CUDA error, or loader failure leaves the authorization permanently spent. Retry requires a newly signed authorization with new `run_id` and `nonce`.
- Pre-consume denials perform no ledger writes. Tests cover concurrent consumers, all independent replay keys, corruption, symlink/permission attacks, crash-before/after-claim, clock rollback, and fsync failure.

## 4. Corrected runtime phases and acceptance

Phases 1–7 remain decoupled from live training execution. Phase 8 alone wires one mandatory gate choke point shared by CLI and public library entry points. No half-guarded intermediate path, bypass flag, warning-only mode, or fallback is permitted.

1. **Compatibility core refactor:** pure-stdlib importable core and thin standalone CLI shim; byte-identical reports/exit codes and no training wiring.
2. **Effective-config artifact:** canonical complete post-overlay runtime spec including stage, loop, resume declaration, deterministic path normalization, and every runtime-relevant argument. Unknown config/overlay keys deny; every behavior-changing overlay changes the digest.
3. **Inventory-addressed records:** frozen exact manifest/inventory membership and in-memory verified labels/manifests; add/delete/rename/digest mismatch denies before consumption.
4. **Same-descriptor decode:** anchor a frozen root directory FD and traverse every segment with `openat`/`dir_fd` + `O_NOFOLLOW` (`O_DIRECTORY` for parents), or securely re-anchor in each worker. Verify `(st_dev, st_ino, st_size)` against frozen inventory, read exact bytes once from that FD, hash those bytes, and decode only `io.BytesIO(verified_bytes)`. Never reopen by pathname. Enforce encoded-size, pixel-count, and decompression-bomb caps. Test path replacement, intermediate symlink swaps, in-place mutation, truncated reads, fork/spawn/forkserver workers, and FD-offset independence.
5. **Environment freeze:** bind captured roots/manifests and set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1` before any HF import. Runtime environment mutation cannot change selection.
6. **Safe offline model/resume loading:** hardcode `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`; reject `auto_map`, remote-code references, and `.bin`/`.pt`/`.pth`/`.ckpt` pickle artifacts in gated model/resume trees. Resume uses safetensors plus strict canonical JSON metadata only; zero `torch.load`/pickle on gated paths. Verify exact trees immediately before load without claiming unsupported loader atomicity.
7. **Authorization verifier:** implement section 3 with test-only injected keys/clocks/ledger paths in private functions and fixed production trust/ledger entry points.
8. **Runtime integration:** one shared mandatory gate at CLI and library entry points. All torch/transformers/HF/backend imports remain lazy until after integrity, authorization, and one-shot consume. Fresh-subprocess denial tests prove no heavy modules in `sys.modules`, no output/HOME/HF/TMP/ledger writes, no RNG/model/cache access, no network sockets, and no checkpoint/upload. Denials before consume leave no ledger mutation. Integrity alone, authorization alone, wrong/missing run ID, and direct library calls all deny.
9. **Limitations closure:** document residual filesystem/model-loader atomicity windows accurately. Never label the system atomic unless the actual consumption path proves it.

Dry-run stays QA-only and outside the integrity/authorization claim. It cannot consume a token, write training outputs/checkpoints, import/download models, or claim `training_allowed`; development tests use synthetic data only and real/locked data remains prohibited.

Every phase requires a Kimi spec, isolated DeepSeek implementation with `reasoning_effort=max` and full access, Kimi diff review, focused synthetic tests, Ruff, `py_compile`, and full `./scripts/verify.sh`. No phase launches real training or reads `data/`/`logs/`.

## 5. Phase 1 bounded implementation shard

### Scope and files

Worker owns only:

- new `src/qalam_train_guard/__init__.py` (empty/lazy standard-library package boundary);
- new `src/qalam_train_guard/binding.py`;
- `scripts/qalam_train_input_binding.py`;
- `tests/test_qalam_train_input_binding.py`.

The independent `qalam_train_guard` package is required because normal import of `qalam_ocr.train.binding` executes both existing package initializers and can require PIL/other project dependencies. That would regress the original standalone standard-library CLI. The new package must not import `qalam_ocr`; it gives runtime code a clean, installable, torch-free import boundary without changing existing package initializers.

No existing training CLI/SFT/GRPO/data/config/`__init__`/pyproject edits, no authorization code, no crypto import, no real data/model access, no commits.

### Required implementation

1. Move the complete existing validator and CLI implementation into `qalam_train_guard.binding` without changing validation, report, error, hashing, filesystem, or exit-code behavior. Public imports are `bind_training_inputs` and `main`; existing private names remain available for compatibility tests. `qalam_train_guard/__init__.py` must not eagerly import the validator or any third-party module.
2. Replace the script with a thin source-checkout CLI compatibility shim. It resolves the repository `src` directory for direct script execution, imports `qalam_train_guard.binding` through normal package import machinery (never imports the old script from the library), exports `bind_training_inputs`/`main`, and delegates legacy private-attribute reads to the core for the existing tests. Its `__main__` behavior is unchanged. No `pythonpath` environment dependency and no fragile importlib loading of the script.
3. Preserve the existing 258 tests, targeting the executable core directly where monkeypatching must affect execution. Add focused tests proving the shim and core expose the same callables/behavior, fresh direct core and script imports succeed under Python `-S` without site-packages and import no qalam_ocr/numpy/PIL/torch/transformers/peft/trl/cryptography, and direct script CLI behavior remains intact. Do not weaken existing private-helper, monkeypatch, no-local, local-file/tree, expected-report, or parity assertions.
4. Before moving code, copy the original validator to a worker-local temporary path outside the deliverable and run a synthetic before/after differential corpus covering match, config deny, preflight bound, local raw file, local tree, malformed expected report, and CLI early/late denial. Compare complete report objects and canonical bytes, not only decisions. Record the differential result in the worker response; do not add golden binary/report artifacts to the repo.
5. Run the focused binding tests and training parity tests, Ruff on the three scoped Python files, `py_compile`, and report exact counts/results. Do not run real training.

### Acceptance and rollback

All pre-existing focused tests plus new import-boundary tests pass; no-local and local reports are byte-identical to the original for the differential corpus; core and script are standard-library-only; no production entry point changes; no `training_allowed` appears in binder output.

Rollback is exact: restore the original script and test hashes above, remove only the new `binding.py`, and leave all unrelated dirty files untouched. Corrected specs/review evidence may remain as documentation. No commit or history operation is authorized.
