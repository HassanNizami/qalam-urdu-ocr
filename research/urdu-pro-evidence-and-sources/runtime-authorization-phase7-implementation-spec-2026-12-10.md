# Runtime Phase 7 — signed authorization and one-shot ledger

Status: direct Kimi implementation under owner-approved corrected architecture. Phase 6 integrated with 655 combined tests +8 subtests/full verify. Test-only keys/ledgers only. No production trust root, private key, signed asset/card, live training, or real base approval is created.

## Scope

Add only `src/qalam_train_guard/authorization.py` and `tests/test_qalam_train_guard_authorization.py`. `cryptography` 50.0.2 Ed25519 is already installed; isolate its lazy import here. No other dependencies or prior-file edits.

## Envelope and trust

Two-part strict JSON envelope `{payload, signature}`; signature exactly `{alg:'Ed25519', key_id, value}` with canonical padded standard Base64 64-byte signature. Signing bytes exactly `b'qalam-training-authorization/v1\x00' + canonical_payload`. UTF-8 canonical JSON sorted/no whitespace/no floats/duplicates/surrogates; envelope <=262144 bytes, depth<=32, nodes<=16384. `signature.key_id == payload.key_id`; unknown fields deny.

Trust schema `qalam-training-authorization-trust/v1`: `ledger_id` (64 lowercase hex), `keys` (`key_id`, 32-byte canonical Base64 `public_key`, `not_before`, `expires_at`), and `revoked_key_ids`. Strict sorted unique IDs, validity windows, no empty/default key. Production reads only fixed OS-account-home `<home>/.config/qalam-urdu-ocr/training-authorization-trust.json` with no-follow owner/mode checks (Qalam dir 0700, file 0600, no group/world writable). No CLI/env/config trust override. Private pure test functions may inject trust/clock/path; public production functions may not.

## Payload facts

Payload has exactly:

- `schema_version=qalam-training-authorization/v1`, `guard_schema_version=qalam-train-guard/1`, `key_id`, `ledger_id`, `run_id`, `nonce` (64 hex), `stage` (`sft`|`grpo`), `issued_at`, `not_before`, `expires_at`;
- `integrity_report_schema_version=qalam-train-input-binding/1`, `integrity_report_sha256`, `binding_sha256`;
- `effective_config_schema_version=qalam-effective-train-config/1`, `effective_config_sha256` (full Phase 2 artifact), `runtime_spec_sha256`, `train_config_sha256` (config-only), `inventory_context_sha256`, `environment_sha256`, `model_tree_sha256`;
- `asset_allowlist_sha256`, `registry_sha256`, `generation_card_sha256`, `correction_card_sha256`, `training_card_sha256`;
- `approved_assets` and `approved_ancestors`: sorted unique bounded objects `{asset_id, revision}` plus exactly one `sha256` or `tree_sha256`;
- `local_base`: exactly `model_id`, immutable 40-hex `revision`, `tree_sha256`;
- `resume`: exactly `mode`, `artifact_tree_sha256`, `parent_run_id`; `none` requires both null, `safe_checkpoint` requires a tree digest and signed parent run ID.

All digest fields are 64 lowercase hex; run ID `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`, asset IDs use the binder rule. No `training_allowed`, dry-run, raw local-base model declaration, or ambiguous digest domain.

`AuthorizationExpectation` stores canonical `facts_bytes`: every payload field except `schema_version`, `key_id`, `issued_at`, `not_before`, `expires_at`, and `nonce`. Verification requires canonical facts equality, so the signed run/config/context/environment/model/assets/cards/ancestors/base/resume/stage/ledger/guard identities cannot be substituted. `VerifiedAuthorization` stores immutable envelope/payload/facts bytes and envelope digest/run/nonce/key/stage/ledger IDs only.

## Freshness and production verification

Strict RFC3339 UTC `YYYY-MM-DDTHH:MM:SSZ`, integer seconds. Constants: TTL<=900 seconds across both issued→expiry and not-before→expiry, issued<=not-before<expiry, issued<=now+60s, not-before<=now<expiry, now>=2026-12-10T00:00:00Z. Trust key validity includes now and key not revoked.

Public `verify_authorization(envelope_bytes, expected_facts_bytes)` reads fixed trust and current UTC time, performs no ledger write, and fails closed if trust/crypto is absent. Private `_verify_with_trust(...)` supports injected test trust/time. Pure Ed25519 verification uses `cryptography` lazily; no handwritten crypto or unsigned fallback.

## Initialized ledger and burn-on-launch

Production ledger is fixed at `<home>/.local/state/qalam-urdu-ocr/training-authorization-ledger`. It is never CLI/env/config-overridable. Missing/uninitialized/reset ledger denies; runtime never silently creates a new ledger that would reset replay protection. Test-only `_initialize_ledger(path, ledger_id)` provisions an isolated ledger.

Ledger contains canonical `ledger.json` (`qalam-training-authorization-ledger/1` + matching ledger_id), a mode-0600 `lock`, and 0700 `claims/` with `<envelope_digest>.json` records. Current-UID ownership, no group/world writable, no-follow file opens, exact modes 0700/0600, strict schemas/unknown-entry denial are required.

Private `_consume_authorization(verified, ledger_path, now)` and public fixed-path consume:

1. Require initialized matching ledger; acquire exclusive `fcntl.flock` on `lock`.
2. Re-read all strict claims under lock. Enforce independent uniqueness of `run_id`, `nonce`, and `envelope_digest`; any reuse/corruption/duplicate denies.
3. Revalidate signed-envelope digest and freshness. Require now >= maximum prior `consumed_at` high-water mark and >= epoch floor; clock rollback denies.
4. Immediately before the first backend/output side effect, atomically create the claim with `O_CREAT|O_EXCL|O_NOFOLLOW`, canonical binding fields and current integer-second `consumed_at`; fsync file and claims directory before releasing. Any error denies.
5. Burn-on-launch: any later crash/loader/OOM failure leaves the claim spent; retry needs new run_id and nonce. Pre-consume denial performs no ledger write.

Test concurrent consumers, independent replay keys, same/different envelope, missing/corrupt/reset ledger, symlink/owner/mode anomalies, fsync failures, high-water rollback, exact time boundaries, and crash-after-claim. No production ledger is created by tests.

## Verification

Test valid sign/verify/consume, every payload/signature/trust field, wrong key/signature/signer/revocation/expiry/TTL/skew/run/facts/assets/cards/base/resume/ledger, malformed JSON/Base64/floats/duplicates/depth/nodes, no trust default, zero pre-denial ledger writes, `-S` import before crypto use, and sanitized `AuthorizationError`. Run all prior suites, Ruff, py_compile, full verify. Rollback removes only the two files.
