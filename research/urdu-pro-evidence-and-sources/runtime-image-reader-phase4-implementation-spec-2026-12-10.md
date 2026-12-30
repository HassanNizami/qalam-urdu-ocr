# Runtime Phase 4 — frozen identities and same-descriptor image reads

Status: direct Kimi implementation authorized by owner. Phase 3 is integrated with 598 focused tests + 8 subtests/full verify; its Neon closure failed 429 with no verdict/charge. No further paid call is required before this phase; a substantive post-test review may be attempted once if service recovers.

## 1. Scope

Add only:

- `src/qalam_train_guard/image_reader.py`;
- `tests/test_qalam_train_guard_image_reader.py`.

Do not alter closed Phase 1/2 modules, integrated Phase 3, package initializer, qalam_ocr/training code, specs/state, or pyproject. Synthetic files/images only; no real data/models/assets/training/inference/network/locked tests/commits or `data/`/`logs/` access.

## 2. Frozen identity index

Implement frozen slotted by-value types:

- `RootSpec`: normalized absolute `path`, expected `device`/`inode` for a securely opened root directory.
- `ExpectedFile`: normalized absolute `path`, `root_path`, expected `size`, `sha256`, `device`, `inode`, `mtime_ns`, `ctime_ns`.
- `VerifiedImageIndex`: Phase 3 `context_sha256`, sorted tuple of roots, sorted tuple of image expectations, and `index_sha256` over the canonical complete object excluding that digest.

`capture_image_index(context: BoundInventory) -> VerifiedImageIndex` fully validates Phase 3, extracts data/synth roots from its canonical Phase 2 payload, securely opens every root, captures `(st_dev, st_ino)`, and opens every file having `train_image`, `val_image`, or `manifest_image` role through segment-by-segment no-follow traversal. Capture final regular-file identity/size/timestamps without reading image payload. Require every image path below exactly one bound root and exact Phase 3 size/hash membership. No directory enumeration, environment lookup, or mutable/raw-FD state enters the index. Index validation/recomputation and pickle-by-value must work across spawn.

Roots and expectations are snapshots, not continuous monitoring. Added unbound files require a fresh binder/context; the index never silently adds them to records.

## 3. Secure per-process root sessions and exact reads

Implement a per-process `VerifiedImageReader(index)` with lazy root sessions. It is explicitly non-picklable/non-copyable and owns/closes its FDs. Only the frozen index crosses worker boundaries; each worker independently reopens every needed root from `RootSpec.path` using absolute component traversal with `O_DIRECTORY|O_NOFOLLOW`, verifies final root `(st_dev, st_ino)`, and never inherits an integer FD or assumes fork semantics.

For each `read_verified(bound_file)` / record image:

1. Require exact membership in the frozen index and matching Phase 3 size/hash/roles.
2. Derive a lexical relative path from the bound root; reject absolute, empty, `.`, `..`, backslash, NUL/surrogate, exactly-double-slash, symlink, and non-regular routes.
3. Starting from the verified root FD, open every parent component with `dir_fd`, `O_NOFOLLOW|O_DIRECTORY`, then the final component with `O_NOFOLLOW|O_RDONLY`. Keep the immediate parent FD until final path-identity recheck. Close every FD on all outcomes.
4. Compare final `fstat` device/inode/size/mtime/ctime to `ExpectedFile`. Reject encoded size >16 MiB before reading.
5. Read exactly `size` bytes using `os.pread` at explicit offsets (no shared FD offset), bounded chunks, then require one additional read returns EOF. Empty/short/overlong reads deny. SHA256 the exact immutable bytes and require the expected hash.
6. Repeat `fstat` metadata comparison and `os.stat(final_name, dir_fd=parent_fd, follow_symlinks=False)` identity comparison after reading. Any in-place mutation, replacement, symlink swap, truncation/growth, or metadata change denies even if a race happens to produce matching bytes.
7. Return a frozen `VerifiedPayload` containing the exact bytes and bound identity/hash. No fallback to ordinary path open, mmap, `Path.read_bytes`, `Image.open(path)`, or cached path-keyed pixels.

Use a narrow internal syscall wrapper only where needed for deterministic race tests; production has no bypass flag or environment override. All public failures are sanitized `ImageReadError(ValueError)` reason codes without paths, payload, decoder errors, or chained exceptions.

## 4. BytesIO decoding

`decode_verified(record)` reads exact verified bytes then lazily imports Pillow inside the function. The stdlib index/read path must import under Python `-S` without PIL/qalam_ocr/numpy/torch/transformers/peft/trl/cryptography/datasets.

- Decode only `Image.open(io.BytesIO(payload))`; never pass a path or mmap.
- Require one frame, positive dimensions, pixel count <=512*1024, encoded size <=16 MiB, and actual format consistent with the bound suffix (`.png`, `.jpg`/`.jpeg`, `.webp`, `.bmp`, `.tif`/`.tiff`). Reject animated/multipage images and oversized metadata/decompression behavior with sanitized errors.
- Force pixel materialization with `.load()` and return an RGB image detached from the BytesIO. Do not modify Pillow global settings such as `LOAD_TRUNCATED_IMAGES` or `MAX_IMAGE_PIXELS`.
- Tests spy that the decoder receives only BytesIO and that changing the original path after a successful read cannot alter returned pixels.

## 5. Required tests

Synthetic PNG/JPEG plus arbitrary non-image bytes for read-only cases:

1. Capture/index digest/order/pickle/spawn, root and file identities, no FD in index, no image payload read during capture, and independent root reopen.
2. Exact valid reads for every supported image role/suffix; same bytes from pread; no ordinary open/path decode; short/overlong/zero-byte/oversize/digest/identity/timestamp failures.
3. Intermediate/final symlink, outside-root traversal, root replacement, parent-directory replacement, file replacement, hardlink/inode mismatch, in-place same-size mutation, append/truncate, and changed metadata.
4. Deterministic race seams at parent open, pre-fstat, mid-pread, post-read fstat, and final path stat. Every outcome is either exact bound bytes or sanitized denial; never substituted pixels. Include concurrent replacement/mutation loops and negative controls proving races are exercised.
5. Spawn and, where supported, fork/forkserver worker tests proving independent root reopen and no inherited FD/pickle reader. Reader refuses pickle/copy and closes all descriptors.
6. Valid RGB decode per format, BytesIO-only spy, one-frame/dimension/pixel/encoded caps, malformed/truncated/animated/multipage/oversized images, and suffix/format mismatch without third-party import before decode.
7. Fresh `-S` module import, no filesystem/environment access during index/context validation, sanitized error namespace, and no `training_allowed`/permission fields.

Run new tests plus all Phase 1/2/3/train suites, Ruff, `py_compile`, and full `./scripts/verify.sh`. Review exact final bytes and document residual loader/filesystem limits honestly. No model/base loader or training integration occurs in this phase.

## 6. Rollback

Remove only the two new files; preserve all prior artifacts and unrelated changes. No commit/history operation.
