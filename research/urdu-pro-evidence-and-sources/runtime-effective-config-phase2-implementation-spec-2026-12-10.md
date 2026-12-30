# Runtime Phase 2 — effective-config artifact implementation spec

Status: owner-authorized standalone implementation under corrected master spec `runtime-training-enforcement-implementation-spec-2026-12-10-r1.md` SHA256 `c56c0b6ad848366cdd1276f3bd09a7876d112538991feb731233f28725ee844f`. Phase 1 is closed with independent DeepSeek CLEAN and Neon HEALTHY. No live training entry point is wired in this phase.

Neon pre-change review for this two-file phase is deferred by the explicit per-prompt cap of two calls already used for the owner/profile plan and Phase 1 post-test closure. Record the guard denial; do not call a fallback paid model. DeepSeek implementation and independent free review remain required.

## 1. Scope

Add only:

- `src/qalam_train_guard/effective_config.py`;
- `tests/test_qalam_train_guard_effective_config.py`.

Do not modify the closed Phase 1 core/shim/tests, the import-free package initializer, TrainConfig, training CLI/data/SFT/GRPO, authorization code, or pyproject. No real data/models/assets, training, inference, network, locked tests, commits, or `data/`/`logs/` access. Tests use synthetic mappings and temporary paths only.

## 2. Artifact contract

Schema: `qalam-effective-train-config/1`.

A valid artifact has exactly these keys:

- `schema_version`;
- `stage`: exactly `sft` or `grpo` (dry-run rejects);
- `data_root`: deterministic normalized absolute path string;
- `synth_roots`: sorted list of unique normalized absolute path strings;
- `config`: the complete normalized post-overlay TrainConfig mapping with exactly the existing `_CONFIG_FIELDS` from `qalam_train_guard.binding`;
- `resume_mode`: `none` when both resume fields are null, otherwise `legacy_unsafe`;
- `effective_config_sha256`: SHA256 of the existing binder canonical bytes of `config` alone;
- `runtime_spec_sha256`: SHA256 of canonical bytes of the exact object containing only `schema_version`, `stage`, `data_root`, `synth_roots`, `config`, and `resume_mode` (neither digest field participates).

The full artifact canonicalization is UTF-8 `json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)`. No `training_allowed`, decision, authorization, signature, or permission field is added. This is a deterministic runtime description, not integrity approval or training permission.

`legacy_unsafe` is descriptive and can never satisfy Phase 7's `safe_checkpoint` authorization. Phase 6 must replace/reject legacy resume consumption; Phase 2 does not make resume safe.

## 3. Public pure-stdlib API

Implement:

- `overlay_train_config(base: dict, overlays: Mapping[str, object] | None) -> dict`: require an exact complete base dictionary, reject every unknown overlay key, treat only `None` as “not supplied,” apply every other value, and return a new dictionary. Never mutate base/overlays. Reject non-dict base and non-Mapping overlays. Reuse the binder's strict config field/type/value validation after the overlay so unknown/malformed values fail closed.
- `build_effective_config(config: dict, *, stage: str, data_root: path-like, synth_roots: sequence[path-like] = (), base_dir: path-like, home_dir: path-like) -> dict`: validate and normalize the exact post-overlay config and return a fully validated artifact.
- `canonical_effective_config_bytes(artifact: Mapping) -> bytes`: validate the complete artifact and return its canonical full bytes.
- `effective_config_sha256(artifact: Mapping) -> str`: validate and return SHA256 of the canonical full artifact (distinct from the embedded config-only and runtime-spec digests).
- `parse_effective_config(payload: bytes) -> dict`: strict UTF-8 JSON parse with duplicate-key/non-finite/non-object rejection, complete artifact validation, and canonical-byte/digest round-trip. No file I/O.

Reuse the existing binder's canonical/hash/strict-JSON/config-validation helpers where practical without editing it or importing `qalam_ocr`. Public exceptions are sanitized `EffectiveConfigError(ValueError)` containing stable reason codes only, never paths, secrets, exception text, or tracebacks embedded in artifact values.

`qalam_train_guard/__init__.py` stays import-free. This module and the package import must work under Python `-S` without site-packages and import no qalam_ocr/numpy/PIL/torch/transformers/peft/trl/cryptography/datasets.

## 4. Deterministic path normalization

Normalization is pure lexical computation; it performs no `stat`, `resolve`, symlink traversal, filesystem read, or environment lookup.

- `base_dir` and `home_dir` are required non-empty absolute paths. Normalize them lexically and reject NUL, lone surrogates, `~user` forms, and non-string/path-like values.
- A path beginning `~` or `~/` expands only against explicit `home_dir`; bare `~user` rejects. Relative paths join explicit `base_dir`. Absolute paths remain absolute. Reject every input beginning with `//` before normalization: POSIX preserves exactly two leading slashes with implementation-defined semantics, and accepting them creates aliases that can bypass duplicate/overlap checks. Three or more leading slashes normalize to one. Apply `os.path.normpath`; do not resolve symlinks.
- Normalize `data_root`, every `synth_roots` entry, and config `output_dir`, `resume_from`, and `resume_state` when non-null. Keep `model_id` unchanged because it can be a Hub identifier.
- Require normalized `data_root` and synthetic roots to be absolute. Reject duplicate synthetic roots, any synthetic root equal to/inside the data root or containing it, and nested/overlapping synthetic roots, matching the binder's isolation policy. Sort roots by their normalized string.
- `synth_roots` must be a non-string sequence; an empty list is valid. Empty segments, strings used as the sequence itself, invalid types, and ambiguous values reject.
- Require `resume_state` to be null when `resume_from` is null; otherwise derive `legacy_unsafe`. Do not probe or approve resume bytes.
- Changing `base_dir` for a relative runtime path must change `runtime_spec_sha256`; changing an unrelated absolute base must not change it. Equivalent lexical forms (`a/./b`, `a/c/../b`) must produce the same artifact.

## 5. Validation and fail-closed behavior

Artifact validation must reject unknown/missing keys, wrong schema/stage/resume mode, incomplete/extra config fields, invalid types/values, non-normalized or relative paths, unsorted/duplicate/overlapping synthetic roots, inconsistent resume declarations, non-UTF-8/surrogate strings, duplicate JSON keys, NaN/Infinity, floats used where integers/booleans are required, incorrect embedded digests, and trailing JSON content.

Parsing and canonicalization round-trip must be deterministic. Every valid mutation of stage, any TrainConfig value, data root, synthetic root order/membership, normalized output/resume path, or resume mode must either reject as invalid or change `runtime_spec_sha256`; no behavior-relevant value may be silently dropped. Full-artifact digest must change for any artifact byte-level semantic change, including digest fields.

The overlay helper must cover every current TrainConfig field and prove parity with `TrainConfig.from_args` for valid known non-None overlays in tests, while deliberately rejecting unknown overlays instead of copying the legacy helper's silent-ignore behavior. Test code may import TrainConfig for parity, but production `effective_config.py` must not.

## 6. Required tests

At minimum:

1. Default SFT and GRPO artifacts, exact key sets/schema/digests, independent recomputation against the existing binder canonical helpers, canonical round-trip, and no `training_allowed` at any depth.
2. Every TrainConfig field overlay one at a time, `None` preservation, base/overlay immutability, unknown base/overlay fields, malformed types/values, and valid parity with TrainConfig.from_args.
3. Parametrized mutation of every runtime-relevant value proving rejection or runtime digest change; raw JSON/config substitution cannot preserve the same runtime digest.
4. Relative/absolute/home paths, lexical dot/dot-dot normalization, base/home changes, surrogate/NUL/empty/`~user`/double-leading-slash rejection, no filesystem/environment calls (monkeypatch probes), and output/resume normalization. Include explicit `/tmp/root` versus `//tmp/root` and `/tmp/root/child` versus `//tmp/root` alias attacks proving no duplicate/data-root/nested-root bypass.
5. Synthetic root sorting, duplicate/empty/string-sequence/type rejection, data-root equality/containment and pairwise overlap, and independent path order producing identical bytes.
6. Resume none/from/state combinations and `legacy_unsafe` semantics; no safe/authorization claim.
7. Strict parse failures: duplicate keys at nested depths, invalid UTF-8, non-finite numbers, trailing data, unknown/missing keys, incorrect config/runtime digests, wrong normalized forms.
8. Fresh `-S` package/module import probes with blocked third-party/training modules and no initializer eager import.
9. Exceptions contain stable reason codes and sanitized messages, not input paths or underlying exception text.

Run the new focused tests, all 267 closed binding tests and 66 training parity tests (+8 subtests), Ruff on both new files, and `py_compile`. Kimi runs full `./scripts/verify.sh` after integration and obtains independent DeepSeek final-byte review. Neon post-test is deferred under the same cap; do not claim it occurred.

## 7. Rollback

Remove only the two new files after preserving their final evidence/hashes. Do not alter Phase 1 artifacts or unrelated dirty-worktree changes. No commit/history operation.
