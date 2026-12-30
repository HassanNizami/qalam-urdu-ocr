# Local initializer byte/tree verification — implementation spec (2026-12-10)

Status: Kimi-owned implementation specification after DeepSeek read-only recon and one Neon pre-change review. Neon returned ISSUES FOUND; the digest-domain, expected-report, traversal, ordering, fan-out, and byte-count findings below are mandatory remediations, not optional suggestions.

## 1. Scope and non-authorization

Change exactly:

- `scripts/qalam_train_input_binding.py`
- `tests/test_qalam_train_input_binding.py`

Add an opt-in `local_base` input that verifies a declared initializer against a synthetic local regular file or regular-file directory tree. Use synthetic fixtures only. Do not inspect real model weights, real corpora, `data/`, `logs/`, locked tests, or network/cache locations.

This remains a standalone integrity/provenance observation. It is not permission to train, a licence/rights decision, proof that bytes are valid tensors, model-safety validation, certification, or a runtime TOCTOU solution. Do not import the module from training, add a training hook, launch training/inference/rendering/scoring, mutate schedules, or add any output key named `training_allowed` at any depth.

The existing preflight input schema is unchanged. Its `training_allowed` input field is validated but never copied to output.

## 2. Compatibility contract

When `local_base` is absent/`None`, all existing behavior is byte-identical:

- schema remains `qalam-train-input-binding/1`;
- report has exactly the existing 20 keys;
- initializer remains exactly `{model_id, revision, sha256}` unless the new optional declaration is explicitly supplied;
- `initializer_verification` remains `declared_only` or `declared_and_preflight_asset_bound`;
- `binding_sha256`, expected-digest behavior, CLI exit codes, output mode 0600, and no-clobber behavior are unchanged.

Retain `_STABLE_REPORT_KEYS` as the exact existing 20-key base set. Add a separate optional-key set containing only `local_base`; expected-report unknown-key rejection uses their union. Do not weaken the base set into a subset check and do not require 21 keys for old reports.

`local_base` is emitted if and only if the caller supplied the option, including every early-error and sanitized-fallback path. A supplied-but-failed local check emits `"local_base": null`. An absent check omits the key. For CLI parsing, detect literal `--local-base` / `--local-base=...` in raw argv so empty-value and other parse failures still emit the null field.

Keeping schema v1 relies on this opt-in emission. External consumers with closed status enums must accept the new statuses before consuming opted-in reports.

## 3. Initializer declaration and domain separation

The required initializer keys remain `model_id`, `revision`, and `sha256`. Add exactly one optional key:

- `tree_sha256`: lowercase 64-hex string, validated with the existing strict hash predicate.

Any other key still denies `initializer_invalid`. Invalid `tree_sha256` denies `initializer_tree_digest_invalid`. The sanitized initializer output includes `tree_sha256` only when supplied and the complete initializer is valid.

`sha256` and `tree_sha256` are distinct declaration domains:

- local regular-file mode compares raw-file SHA256 only to `initializer.sha256`;
- local directory mode compares the canonical tree digest only to `initializer.tree_sha256`;
- directory mode without a valid `tree_sha256` denies `local_base_tree_digest_required` before local filesystem traversal;
- a tree preimage stored as a file is therefore never accepted as a directory declaration or vice versa;
- file mode does not claim to verify `tree_sha256` if that optional declaration is also present.

Existing preflight asset binding continues to compare only `initializer.sha256` to the selected `asset_sha256` entry. It does not bind `tree_sha256`; report semantics must not imply that preflight verified the tree. An opted-in combined status means the respective independent checks matched, not that two digest bases are identical.

`local_base` always requires the already-mandatory valid initializer. Missing/invalid initializer denies through existing initializer reasons before local I/O.

## 4. API, CLI, and successful report

Add keyword-only `local_base: str | Path | None = None` to public and internal binding calls and `--local-base PATH` to the closed CLI option set. Required CLI options are unchanged. Empty values and duplicates use existing CLI reasons. Do not read local_base through the JSON-document reader.

After all existing config/expected/environment/preflight/initializer checks succeed, verify local_base before data-root inventory traversal. Any existing reason prevents local I/O. A local failure prevents subsequent inventory/resume traversal and finalizes a sanitized deny report.

Successful `local_base` object has exactly:

```json
{
  "kind": "file | directory",
  "digest_basis": "raw-file-sha256 | qalam-local-base-tree/v1",
  "sha256": "lowercase 64-hex observed digest",
  "file_count": 1,
  "total_size_bytes": 1,
  "entries": [],
  "verification": "initializer_digest_match"
}
```

For a single file: `file_count=1`, `total_size_bytes` is its nonempty byte length, and `entries=[]`; do not leak its host basename or absolute path.

For a directory: `file_count>=1`, `total_size_bytes` is the sum, and `entries` is the full sorted list of `{path, size, sha256}` records. `path` is the relative POSIX string, never absolute and never the root name. Empty files are allowed inside a directory, including an all-zero-byte tree; this is byte evidence only, not model validity.

Extend successful opted-in statuses exactly as follows:

- file without preflight binding: `declared_and_local_file_verified`;
- file with preflight binding: `declared_and_local_file_verified_and_preflight_asset_bound`;
- directory without preflight binding: `declared_and_local_tree_verified`;
- directory with preflight binding: `declared_and_local_tree_verified_and_preflight_asset_bound`.

Any local verification failure leaves the prior declaration/preflight status and emits null local_base; a local-verified status is forbidden when the local check itself fails. If local verification succeeds but a later independent data/expected check denies, the verified evidence and its status may remain, mirroring the existing preflight-bound status behavior.

## 5. Canonical tree digest

Use domain `b"qalam-local-base-tree/v1\0"` and unsigned 64-bit big-endian integers. Compute:

```text
SHA256(
  domain
  || u64be(file_count)
  || for each entry sorted by full relative path UTF-8 bytes:
       u64be(path_byte_length)
       || path_utf8
       || u64be(file_size)
       || raw_32_byte_file_sha256
)
```

Use raw `hasher.digest()`, not hex, in the preimage. Validate `0 <= size < 2**64` before packing. The output `sha256` is lowercase hex. Independently recompute reference vectors in tests; do not test the implementation only against itself.

Validate each raw entry name before joining. Reject empty, `.`, `..`, slash, backslash, NUL, invalid/surrogate UTF-8, exact locked/deny tokens under existing case-folded rules, and exact path component `test`. Do not reject substrings such as `latest.safetensors`. Do not Unicode-normalize. Join validated components with literal `/` and UTF-8 encode strictly. Cap encoded relative paths at 4096 bytes (`local_base_path_too_long`).

Collect all file records first, then sort by the complete raw relative UTF-8 path, not per-directory DFS order. Include an independent vector containing `a.txt`, `a-b/x`, and `a/b.txt` to distinguish those orders. Duplicate relative paths deny `local_base_duplicate_path`.

Directory root naming and creation order do not affect the digest. Empty subdirectories deny `local_base_empty_directory`, so adding/removing an empty directory cannot silently leave the digest unchanged. A root with no files denies `local_base_empty`.

## 6. Descriptor-relative filesystem traversal

Do not use path-based `os.walk`, recursive path string opens, or `Path.resolve()` after validation.

1. Apply existing lexical locked/outside checks and ancestor symlink checks to the root before opening. Reject every exact case-folded `test` component in both the raw and normalized absolute root path before any `lstat`/open, including a root file itself named `test`. Root symlinks, missing paths, special files, and unreadable paths deny with fixed `local_base_*` reasons.
2. Capture a fresh no-follow pre-open root stat. Open the root with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`; directories also require and use `O_DIRECTORY` (fail closed if unavailable). Verify opened `fstat` type and full identity/metadata against that pre-open root stat, not against the opened stat itself. A single root file must be nonempty.
3. For each directory child, validate the raw name first, then `lstat`/`os.stat(..., follow_symlinks=False, dir_fd=parent_fd)`. Open children relative to the parent descriptor using no-follow flags. Verify opened `fstat` type and full identity/metadata against the pre-open metadata for both files and directories.
4. Iterate directories with `os.scandir(directory_fd)` as a context manager. Never ignore `OSError`. Close every directory/file descriptor in `finally` or a context manager. Recursion depth is at most 64 and open descriptor growth is bounded by depth plus fixed descriptors.
5. Track active ancestor directory `(st_dev, st_ino)` identities and deny cycles (`local_base_cycle`). Hard-linked regular files are allowed as distinct relative paths and hashed separately; duplicate inode alone is not a denial.
6. For regular files, compare pre-open and opened type/size/mtime_ns/ctime_ns/dev/ino before reading; stream SHA256 in chunks; assert streamed byte count equals both before/after `st_size`; compare size, mtime_ns, ctime_ns, dev, and ino before/after; repeat a final name-relative no-follow stat and compare identity/metadata. Any discrepancy denies `local_base_changed` (or the more specific type/symlink reason).
7. Capture each directory's opened metadata before iteration and compare dev/ino/type/size/mtime_ns/ctime_ns after its children are processed. This detects entry mutation during that directory's observation; it does not make the whole tree atomic.
8. Limits: depth 64, 4096 regular files, and 4096 directories including root. Exceeding them denies `local_base_too_deep`, `local_base_too_many_files`, or `local_base_too_many_directories`. All directories, including empty ones, are visited/validated before the empty-directory denial.

Do not deserialize weights or invoke `torch.load`. Do not relax symlink denial for Hugging Face cache layouts; a future approved asset must be materialized into a regular-file/no-symlink tree first.

## 7. Expected reports and failure sanitization

A full prior report without local_base remains valid for an absent-option run. A full opted-in report round-trips only when supplied again with identical verified evidence. Old 20-key and new 21-key binding hashes cannot cross-match because local_base participates whenever present.

For full expected reports containing local_base:

- local_base must be a non-null exact successful object, never null;
- `verification == initializer_digest_match`;
- kind, digest_basis, hashes, counts, sizes, and entries have exact types/shape;
- `initializer_verification` must be the corresponding local file/tree status or that base status plus `_and_preflight_asset_bound`; the suffixed form requires non-null preflight evidence, while the unsuffixed form remains valid when preflight is present but no initializer asset was bound;
- directory expected evidence must agree with `initializer.tree_sha256`; file evidence with `initializer.sha256`; directory entries are capped at the same 4096-file limit as actual verification;
- local_base presence without a local-verified status, or a local-verified status without local_base, is `expected_invalid`.

Digest-only expected behavior is unchanged. Unknown keys remain denied even with `binding_sha256`.

All exceptions produce only fixed reason codes and sanitized structures. Never include exception text, `OSError.filename`, absolute local paths, raw model bytes, or source text in reports/stderr. Preserve raw `config_sha256` on fallback where the existing API does so. Preserve `local_base: null` on every supplied-option fallback, including CLI parse/bypass/read failures. No-clobber output stays exclusive-create mode 0600.

## 8. Required tests

Add focused synthetic tests for:

1. Portable absent-option tests for the exact 20-key/base constant and unchanged statuses/canonical binding hash. Kimi separately runs byte-for-byte differential checks against the preserved pre-change module for match, config-deny, and preflight-bound reports. Permanent tests must not load modules from `/tmp`, environment-controlled paths, or any other external location.
2. Single nonempty file success and independent raw SHA256; host rename/path does not alter output evidence; empty file denies.
3. Nested tree success with an independently constructed binary reference digest, exact entries/count/size, zero-byte member, and all-zero-byte tree behavior.
4. Creation-order independence, staging-root rename independence, full-path byte ordering vector, add/remove/byte-flip digest changes, and digest mismatch denial.
5. File/tree domain separation: a file containing an exact tree preimage cannot satisfy a tree declaration; directory cannot reuse raw `sha256`; missing/invalid tree declaration denies before local I/O.
6. Empty root/subdirectory, symlink root/file/directory (including HF-style snapshot links), FIFO/special file, locked/deny/exact-test components (including root directory, root ancestor, and root file basename), invalid UTF-8/surrogate names where supported, `latest.safetensors` allowed, depth/file/directory/path limits using mocks where necessary, duplicate path/cycle/change checks, and no-stat/no-open/no-block spies for pre-probe denials.
7. Hard-linked files as distinct entries; streamed-count mismatch; targeted root and child-file pre-open/opened metadata mismatch tests where before/after/final otherwise agree; and a directory before/after metadata-mutation test that would fail if the intended check were removed.
8. Preflight combinations and all four new statuses; preflight still binds only `sha256`; no forbidden output key.
9. Old digest-only and full expected reports, new opted-in full round-trip (including preflight present without asset binding), null/mismatched/cross-status expected local evidence denial, over-limit expected entries, and unknown-key denial.
10. CLI valid file/tree runs, parse/duplicate/missing-value handling, early failures emitting local_base null, exit codes, canonical JSON, second-run no-clobber with byte-identical existing output, and mode 0600.
11. Sanitized public/fallback paths, strict source-text/absolute-path/exception leakage checks, recursive forbidden-key checks, and AST-based no-training-import/dynamic-import/deserialization-hook assertions rather than tautological constant checks.

Run focused tests, Ruff on both files, `py_compile`, then `./scripts/verify.sh`. Kimi reviews the complete no-index diff against preserved baseline copies before integration. One remaining Neon request in this prompt is reserved for post-test review.

## 9. Rollback

Remove only the opt-in local_base API/CLI branch, optional `tree_sha256`, local walker/digest/report logic, and new tests. Restore the preserved two baseline files if the shard fails review. Existing no-local behavior must remain identical. Do not roll back or alter the previously verified manifest split isolation, preflight, capture evidence, or unrelated dirty-worktree files.
