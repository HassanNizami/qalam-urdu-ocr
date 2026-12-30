# Runtime training enforcement — decision and implementation specification (2026-12-10)

Status: Kimi-owned architecture/specification from read-only DeepSeek recon. No runtime hook, training, real asset access, or owner authorization is created by this document. Implementation is on hold at the explicit gates in section 7.

## 1. Verified current control flow

`qalam-train` currently resolves the data root, reads a JSON `TrainConfig`, applies CLI overlays with `TrainConfig.from_args`, calls `validate_data_root`, and then enters dry-run, SFT, or GRPO.

The effective runtime config is therefore the post-overlay object, not the raw JSON file. Any future integrity call must bind the canonical serialization of that exact effective object. A raw-file-only binding can describe a different run.

Important side-effect ordering:

- dry-run reads manifests/labels and opens sample images; it is not an authorization-free preview;
- custom SFT imports torch/transformers, builds records, seeds RNG, calls `from_pretrained`, constructs loaders, optionally loads resume state, then opens `train-log.jsonl` with `w`;
- trainer SFT builds records, loads the model, encodes examples, and delegates checkpoint behavior to `Trainer`;
- GRPO decodes images before model loading and delegates training/checkpoint behavior to `GRPOTrainer`;
- current model loading uses `from_pretrained(model_id)` without an immutable revision or `local_files_only=True`;
- custom resume currently uses `torch.load(..., weights_only=False)`, which is unsafe pickle deserialization even when the file hash matches.

A deny that occurs after model resolution, cache access, RNG mutation, image decode, or output truncation is not a clean pre-launch deny.

## 2. Three decisions must remain mechanically separate

1. **Integrity match:** the standalone binder observes exact effective-config/data/manifest/resume/local-initializer bytes and emits only `match|deny` plus evidence. It never emits `training_allowed` and never grants permission.
2. **Owner authorization:** a separately verified signed pack binds the versioned permissively licensed asset allowlist, signed registry, generation/correction cards, separate pre-registered training card, exact run ID, approved assets/ancestors, and freshness/one-shot policy.
3. **Runtime launch:** an explicit operator action requests that exact run ID after integrity and authorization verification. It is a separate artifact/process decision, never inferred from a binder match or caller-supplied preflight JSON.

The current binder preflight input is shape/digest evidence only. It has no authenticated signer, trust root, signature, run nonce, or freshness proof. Treating its input `training_allowed` field as runtime permission would be a policy bypass.

## 3. Kimi architecture decisions for any future gated implementation

These are fail-closed engineering choices, not owner approvals:

- **Import boundary:** a CLI-only check is insufficient because library callers can invoke SFT/GRPO directly. Before enforcement, move the pure-stdlib binding core into an importable torch-free module with a thin standalone CLI shim and compatibility tests. Do not import the existing script through a fragile path hack. This refactor must be separately specified/reviewed and must preserve all current report bytes and standalone behavior.
- **Base materialization:** every gated run requires an approved locally materialized regular-file/no-symlink base tree, immutable 40-hex revision, matching raw/tree declaration, and `local_files_only=True`. Hub lookup, snapshot symlinks, and mutable cache resolution are not valid enforcement. The standalone tree digest remains an observed-snapshot check unless the loader consumes a verified immutable snapshot.
- **Resume:** unsafe pickle resume is disallowed in any gated path. Require a separately reviewed safe state format/loader; a matching pickle SHA256 is not mitigation.
- **Dry-run:** leave it QA-only and outside any integrity/authorization claim until a distinct dry-run stage and exact dataset semantics are specified. Never reuse an SFT-stage match for dry-run. Dry-run still requires independently authorized data access.
- **No bypass:** no skip flag, environment override, fallback-on-error, or warning-only mode. Denial must precede model/cache/output side effects.

## 4. Required consumption-boundary refactor before enforcement

Path hashing followed by ordinary path reopening does not prove training consumed the same bytes. A future implementation must:

1. Freeze the effective config after CLI overlays and bind that exact canonical object.
2. Capture `QALAM_DATA_ROOT`, `QALAM_SYNTH_ROOT`, and the complete manifest set once. Runtime discovery must not reread a different environment or silently consume a changed manifest set.
3. Pass the bound inventory into record construction. Added, deleted, renamed, or unbound images/labels/manifests deny rather than being consumed or dropped silently.
4. Carry expected size/SHA256 with every image record. At each decode, open one no-follow regular file descriptor, verify identity/metadata and stream digest, rewind, decode from that same descriptor, and recheck metadata. Added coverage must prove a path replacement cannot swap in unbound pixels.
5. Apply equivalent same-byte handling to labels/manifests or consume their verified in-memory representations without reopening paths.
6. Address DataLoader worker semantics explicitly; inherited-FD assumptions are not portable across spawn/forkserver. Per-decode verification must work in workers without retaining corpus-wide descriptors.
7. Treat base/adapter loading as a separate immutable-snapshot problem. Do not claim whole-run atomicity merely because individual images are checked.

Retaining all corpus FDs is not bounded or portable. Hardlinks do not protect against in-place writes. Copying real `data/` is outside scope and unauthorized.

## 5. Bounded implementation sequence after the gates open

Each phase requires its own Kimi spec, DeepSeek isolated implementation, focused synthetic tests, independent diff review, Ruff/`py_compile`, and full `./scripts/verify.sh`. Two or more files/complex phases receive Neon pre-change review; post-test review follows the project cadence.

1. **Compatibility core refactor:** move the binding core without behavior changes; thin CLI shim; all 258 current focused tests plus import-boundary tests pass byte-identically.
2. **Effective-config artifact:** canonical post-overlay serialization; tests prove every CLI overlay changes the bound config and no raw-file substitution is accepted.
3. **Inventory-addressed records:** bind exact manifest/inventory membership; synthetic add/delete/rename/digest-mismatch tests deny before model/cache/output effects.
4. **Same-descriptor decode:** hash and decode one descriptor for synthetic images; path replacement, in-place mutation, symlink, worker, and truncated-read tests fail closed.
5. **Environment freeze:** bind captured roots/environment; mid-run changes cannot alter manifest selection.
6. **Safe model/resume loading:** immutable approved local tree, offline load flags, safe resume format, and synthetic loader tests. No pickle fallback.
7. **Authorization verifier:** validate the owner-selected signed envelope, signer/trust root, exact asset/card/run/digest binding, freshness, and one-shot use with test-only keys. This verifier is separate from the binder.
8. **Runtime integration:** enforce integrity + authorization + explicit run ID at CLI and library entry points before side effects. Dry-run remains explicitly separate. Tests prove denied runs cause zero model imports/cache access/output creation and have no bypass.
9. **Observed limitation closure:** document any remaining loader/filesystem atomicity window honestly. Do not call the system atomic unless the actual consumption mechanism proves it.

No phase launches training. Real models/corpora, locked tests, `data/`, and `logs/` remain excluded from development tests.

## 6. Synthetic acceptance evidence

At minimum:

- every existing no-local/local binder report remains byte-identical during refactoring;
- post-overlay effective config differs whenever any runtime-relevant CLI argument differs;
- added/deleted/rebound dataset entries and manifests deny before pixel/model consumption;
- same-FD decode rejects byte/metadata changes and never falls back to a path reopen;
- environment mutation cannot change roots or manifests;
- missing/invalid/wrong-signer/stale/replayed/wrong-run/wrong-asset/wrong-card authorization denies;
- integrity match without authorization, authorization without integrity match, and either without explicit launch all deny;
- direct library calls cannot bypass enforcement;
- denied runs perform no torch/transformers import, network/cache access, RNG mutation, output mkdir/truncation, checkpoint write, or upload;
- no `training_allowed` key appears in binder output at any depth;
- dry-run is never represented as authorized or integrity-bound unless its own stage contract is later implemented.

## 7. Exact owner decisions blocking implementation

1. **Runtime-integration authority:** confirm whether the currently standalone binder may be refactored and wired into training entry points under this fail-closed sequence. The present instruction is explicitly unhooked; this spec does not override it.
2. **Authorization trust root:** provide/select the signer identity and public-key/trust-root mechanism, canonical signed-envelope profile, run-ID/freshness/one-shot policy, and where the verification key/metadata live. No private key or secret should be placed in the repository/chat.
3. **Training authorization artifacts:** explicitly sign the versioned permissively licensed asset allowlist and approve the signed registry, generation/correction cards, approved assets/ancestors, and separate pre-registered training card. These remain absent.
4. **Approved base materialization:** approve the exact locally materialized base artifact/revision/tree declaration for a future run. No real base artifact has been approved or byte-verified by this work.

Until decisions 1–2 are answered, runtime enforcement implementation stops here. Decisions 3–4 independently block any actual training even if enforcement code is later authorized. The exact owner decision is not a request to weaken numeric policy, permit locked tests, or approve a model launch; those remain unauthorized.
