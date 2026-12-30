# Runtime Phase 3 — inventory-addressed records and frozen context

Status: standalone implementation under corrected runtime architecture. Phases 1–2 are closed; Phase 1 Neon HEALTHY and Phase 2 independent DeepSeek CLEAN. Phase 2 Neon reviews and all further Neon/Fable calls today are deferred/unavailable under owner-stated daily limits. No paid calls are to be made for this phase.

## 1. Scope and boundaries

Add only:

- `src/qalam_train_guard/inventory.py`;
- `tests/test_qalam_train_guard_inventory.py`.

Do not modify closed Phase 1/2 files, package initializer, qalam_ocr/training entry points, specs/state, or pyproject. No live hook, training/inference, real data/models/assets, network, locked tests, commits, or `data/`/`logs/` access. Synthetic temporary files only.

Phase 3 binds exact report membership and verified raw label/manifest text. It does not apply EVAL normalization, collapse/length filtering, `limit`, `real_repeat`, augmentation, or image decoding. Those remain explicit later consumption behavior; never silently duplicate or bypass them. Phase 4 verifies image bytes at decode; Phase 8 wires one authorized gate.

## 2. Frozen by-value data types

Use frozen, slot-based, picklable-by-value dataclasses containing no open FD, lock, module, environment mapping, or mutable mapping/list:

### `BoundFile`

Fields: `path: str`, `size: int`, `sha256: str`, `roles: tuple[str, ...]`.

Paths are absolute, normalized UTF-8 strings. Reject NUL/surrogates, exactly-two-leading-slash forms, non-normalized paths, locked/test lexical paths, invalid sizes/hashes, unknown/unsorted/duplicate roles, and duplicate paths. Roles are sorted unique known inventory roles or `manifest`.

### `InventoryRecord`

Fields:

- `kind`: `direct` or `manifest`;
- `dataset`: direct dataset name or empty string for manifest records;
- `split`: `train` or `val`;
- `image: BoundFile`;
- `text: str` (verified raw decoded label/reference; not EVAL-normalized);
- `text_sha256`: SHA256 of `text.encode('utf-8')`;
- `label: BoundFile | None` for direct labels;
- `manifest: BoundFile | None` for manifest origin;
- `row_index: int | None`, `row_sha256: str | None`, and `reference_sha256: str | None` for manifest rows;
- `record_sha256`: SHA256 of the canonical record object excluding this field.

Direct records have no manifest/row/reference fields; manifest records have no label. Exact optional-field invariants are mandatory. `record_sha256` binds the full raw text and all file/row identities, not just a path.

### `BoundInventory`

Fields:

- `effective_config_bytes: bytes` (canonical Phase 2 full artifact);
- `binding_report_bytes: bytes` (canonical full Phase 1 match report);
- `files: tuple[BoundFile, ...]` sorted by path, including inventory files and manifest files;
- `records: tuple[InventoryRecord, ...]` in deterministic consumption order described below;
- `effective_artifact_sha256`, `binding_report_sha256`, `runtime_spec_sha256`, `inventory_sha256`, `manifest_sha256`, and recomputed `context_sha256`.

`context_sha256` is SHA256 of canonical bytes of the exact context object excluding `context_sha256` (including both complete byte payloads, all file records, and all record content/identities). It changes for any membership/text/config/report change. The canonical wire object embeds each source byte payload as canonical standard Base64 so the context is self-contained; all other values use strict canonical JSON. Provide pure `canonical_context_bytes(context)`, `parse_bound_inventory(payload: bytes)`, and `records_for_split(context, split)` helpers with complete validation. Parsing performs no filesystem/environment access: it decodes both source artifacts, recomputes every source/file/record/context digest and cross-binding, requires exact canonical bytes, and reconstructs frozen by-value objects. No `training_allowed`, authorization decision, or permission field exists.

The context is a snapshot description, not continuous monitoring. Later workers may pickle it by value but must securely reopen/verify roots in Phase 4; raw integer FDs must never be stored.

## 3. Builder API and strict cross-artifact binding

Implement `build_bound_inventory(effective_config_bytes: bytes, binding_report: Mapping) -> BoundInventory`.

- Parse Phase 2 with its existing strict parser. Require canonical Phase 2 bytes.
- Require Phase 1 report exact stable 20-key shape or 20+`local_base`, `decision == match`, empty reasons, matching schema/stage, and strict UTF-8/canonical tree values. Recompute `binding_sha256`, `inventory_sha256`, and `manifest_sha256` using the existing binder helpers.
- Require report `config == effective_artifact['config']`, report `effective_config_sha256 == effective_artifact['effective_config_sha256']`, and report `config_sha256 == that same config-only digest`. Phase 8 must therefore pass canonical normalized config bytes to the binder, preventing raw-file/post-overlay substitution.
- Require exact report data root and sorted synthetic roots equal to the Phase 2 artifact. No environment lookup or independent root discovery.
- Validate every inventory and manifest object with exact key sets, normalized paths, strict sizes/hashes/roles/rows, and sorted deterministic order. Recompute all digests; duplicate/added/deleted/renamed/rebound entries deny. A valid file may carry `manifest_image` plus one same-split direct image role; support that binder-valid overlap without dropping either record. More than one direct split role, or any manifest emission into a split conflicting with the direct role, denies as cross-split reuse.
- Each manifest row binds contiguous index, raw row SHA256, raw reference SHA256, resolved image path/hash, and a corresponding `manifest_image` inventory role. Reject ambiguous train/val roles and split/test ambiguity. A label shared by train and val roles denies.
- A report is still integrity evidence, not authenticated owner authorization. Do not add trust claims.

The synthetic-root declaration is bound as raw evidence but interpreted using binder-equivalent lexical normalization: three or more leading slashes collapse to one, exactly two deny, raw declaration order may differ from canonical sorted roots, and normalized segments must equal the bound root set. `declared == null` requires an empty root list. Accept a valid binder report whose raw declaration uses `///…` while roots are normalized; reject aliases/duplicates/outside forms.

Builder reads only direct label sidecars and manifest files through the existing binder no-follow hashed-read helper with `collect=True`; compare returned size/hash to the bound entry and require exact metadata/read success. Never reread labels/manifests by ordinary path I/O. It does not open images in this phase.

A changed label/manifest byte, size, UTF-8 form, membership entry, or path denies. A changed image is detected by a fresh binder report or Phase 4; Phase 3 alone cannot detect an unobserved post-report filesystem mutation and must document that limitation.

## 4. Verified raw records and deterministic order

### Direct records

Infer the existing binder layout without directory enumeration:

- root-is-dataset: `<root>/<train|val>/<image>` and `<root>/labels/<stem>.txt`;
- container: `<root>/<dataset>/<train|val>/<image>` and `<root>/<dataset>/labels/<stem>.txt`.

Require the exact label path and matching split role in inventory. Decode raw bytes with strict `utf-8-sig`; preserve the resulting raw string without EVAL normalization or filtering. Reject malformed UTF-8. Direct records sort per split by `(dataset, image filename)` matching the current reader's deterministic direct ordering.

### Manifest records

Reread each manifest as exact verified bytes and parse the same nonblank JSONL rows as the binder: strict UTF-8/JSON/no duplicate keys, object with nonempty `reference` and `image` strings. Compare nonblank row count/order and every raw row hash, raw reference hash, resolved image path/hash, and contiguous index against the report. Store the raw reference string; do not strip or normalize it in this phase.

Derive split only from whole path components relative to the bound data/synth roots: no split component means train+val, exactly `{train}` or `{val}` selects that split, and any other combination denies. Manifest records follow direct records for each split and sort by manifest path then row index. This canonical order is the new bound runtime order; do not claim legacy multi-origin declaration-order parity.

`records_for_split` returns that split's deterministic tuple: direct records then manifest records. The combined context stores train records followed by val records. Added/deleted/reordered rows or manifests, swapped labels/references/images, and altered split membership must reject or change `context_sha256` after a fresh valid rebuild.

## 5. Required tests

Use only synthetic fixtures built from existing binder helpers plus direct small fixtures:

1. Valid root-is-dataset/container, direct+manifest, shared unsplit manifest, local-base optional report, canonical context/digest recomputation, split filtering, no permission fields, frozen dataclass/pickle round-trip, and no FD/environment content.
2. Exact cross-artifact mismatches: stage/config/raw-config digest/effective digest/data root/synth roots/report decision/reasons/binding digest/inventory/manifest digest.
3. Added/deleted/renamed/rehashed inventory or manifest entries, duplicate paths/roles/indices, unknown keys/roles, train+val label sharing, locked/test paths, and invalid hashes/sizes.
4. Label and manifest byte/size changes after report creation, malformed UTF-8/JSON/duplicates, BOM handling, raw Urdu text preservation, valid U+FFFD, missing labels/images, row/reference/image swaps, and no ordinary path reopen.
5. Split-path selection and ambiguity, deterministic direct/manifest order, and changed context after fresh valid membership/text/config rebuilds.
6. Mutation tests proving every bound file/record field and both source payloads affect context validation/digest; canonical context parse/validation rejects tampering rather than trusting stored digests.
7. Fresh `-S` import and pickle-by-value/spawn-safe context tests with no qalam_ocr/PIL/numpy/torch/transformers/peft/trl/cryptography/datasets import. No raw-FD members.
8. Same-split direct+manifest image-role overlap with both records preserved, cross-split overlap denial, triple-leading-slash declaration acceptance/normalization, null declaration/root consistency, and cyclic or excessively nested caller mappings failing with `InventoryError`, never leaking `RecursionError`.
9. Sanitized `InventoryError(ValueError)` stable reason codes without input paths, raw text, underlying exception messages, or traceback values.

Run new tests plus Phase 1/2 and training parity suites, Ruff, `py_compile`, and full verify after integration. Independent DeepSeek final-byte review is required. Neon/Fable are unavailable today; record deferral, do not invoke them.

## 6. Rollback

Remove only the two new files. Preserve all closed artifacts and unrelated dirty-worktree changes. No commit/history operation.
