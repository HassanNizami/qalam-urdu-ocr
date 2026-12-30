# Synthetic generator attempt-exhaustion implementation spec — 2026-12-09

**Scope disclaimer:** this change covers only the silent attempt-exhaustion bug in `generate_synthetic`. It makes no clean-room, provenance, rights, training-gate, model-quality, certification, or training-authorization claim. No real corpus, font, rendering job, training, inference, scoring, publication, or schedule mutation is included.

## Verified current behavior

`src/qalam_ocr/data/generate.py` currently computes:

```python
max_total_attempts = max(plan.count * plan.max_attempts, plan.count + 50)
```

The loop stops when `produced == plan.count` or `attempts == max_total_attempts`. `RenderError`, blocking labels, and blank/degenerate images consume attempts. There is no post-loop guard, so exhaustion silently returns fewer than `plan.count` samples despite the docstring's fail-loud contract.

The existing retry arithmetic is intentional compatibility behavior for this fix. Do not change it, negative-input semantics, public APIs, QA/normalization rules, rendering functions, font loading, or data schemas.

`qa_label("alpha beta")` was checked and blocks with `no_arabic_script`. A single synthetic U+0627 codepoint was checked and passes without any production change. Tests must pass an explicit in-memory pool containing only that synthetic codepoint; they must never use `pool=None`.

## Files and ownership

1. `src/qalam_ocr/data/generate.py` — DeepSeek worker adds only the post-loop guard.
2. `tests/test_generate.py` — the same worker adds a separate non-font test class and its in-memory helpers.
3. This spec — Kimi only.
4. `.ai/CEO_STATE.md` — Kimi final status only after tests/review.

No `.ai/ROADMAP.md` edit is required for this four-file scope. No other file may change. The worker uses an isolated, no-commit worktree; Kimi reviews the exact diff and integrates.

## Required production change

Immediately after the existing generation loop, add:

```python
    if produced < plan.count:
        raise RenderError(
            "synthetic generation exhausted "
            f"requested={plan.count} produced={produced} attempts={attempts}"
        )
```

The message must contain counts only: requested, produced, and attempts. It must not contain pool text, labels, font names, paths, exception chains, or other asset details. `plan.count == 0` remains a successful empty iterator. Any samples already yielded before exhaustion retain normal generator semantics; `list(...)` must raise instead of returning a silent short list. Do not buffer outputs or introduce a partial-success status.

## Required tests

Add a new unittest class in `tests/test_generate.py` that is **not** decorated with `requires_fonts` and performs no font resolution, filesystem/corpus reads, real rendering, or output writes.

Common fixture rules:

- Patch `SyntheticPlan.resolved_fonts` to return a non-empty dummy list such as `["dummy-font"]`.
- Patch module-level `qalam_ocr.data.generate._render_one` with each test's fake.
- Use `SyntheticPlan(count=..., seed=<fixed>, max_attempts=1, degrade_probability=0.0, layouts=[("line", 1.0)])`.
- Always pass `pool=[POOL_TEXT]`, where `POOL_TEXT = "\u0627"` is a synthetic fixture, not loaded content.
- Fake valid images are in-memory RGB images with a dark rectangle drawn by Pillow, not text/font rendering. Fake blank images are uniform white.
- Do not call `render_text`, `render_page`, `render_table`, `render_form`, `load_font`, `available_fonts`, or `iter_texts` without arguments. No temporary or repository output files are needed.

Add these tests:

1. **RenderError exhaustion:** count 1, fake always raises `RenderError`. `list(...)` raises `RenderError` after exactly 51 fake calls under the preserved formula. Assert the message contains `requested=1`, `produced=0`, and `attempts=51`, and does not contain `POOL_TEXT`.
2. **Partial-production exhaustion:** count 2, first fake call returns a valid item and every later call raises `RenderError`. `list(...)` raises after exactly 52 calls. Assert `requested=2`, `produced=1`, and `attempts=52`, and no pool-text leakage.
3. **Non-exception skip exhaustion:** count 1, fake returns a uniform blank image with valid text. The image-QA skip path must also exhaust 51 attempts and raise `RenderError` with `requested=1`, `produced=0`, and `attempts=51`, with no pool-text leakage.
4. **Count zero:** count 0 returns `[]` and the fake renderer is never called.
5. **Deterministic successful fake runs:** two runs with count 3 and the same fixed seed each produce three valid items. Compare count, normalized labels, image dimensions/mode, and `image.tobytes()` exactly. This checks compatibility without real fonts.

If the implementation differs in fake-call counts, error counts, or leakage behavior, stop and review rather than weakening assertions.

## Worker verification boundaries

The worker may run only the new class and explicitly identified no-font tests plus ruff on its two edited files. It must not run the existing real-font `GenerateTests` class, real rendering, corpus ingestion, training, inference, network, `data/`, or `logs/`.

Kimi independently runs the new class, ruff on the two edited files, and the repository-required full `./scripts/verify.sh` after integration. The standard full repository check is separate from the worker's no-font focused checks.

## Rollback and regression rule

Before integration, save baseline SHA256 values for `src/qalam_ocr/data/generate.py` and `tests/test_generate.py`. Roll back only by restoring those two files and `.ai/CEO_STATE.md`, deleting this new spec, and removing the temporary DeepSeek worktree if unintegrated. Do not delete or alter unrelated dirty-worktree changes, real assets, prior proposals, CAP-004 evidence, or schedules. Confirm the intended scoped paths after rollback; do not claim that the whole pre-existing dirty worktree is clean.

If any existing test in full `./scripts/verify.sh` fails because a caller depended on silent short returns, stop and escalate for review. Do not weaken existing tests, remove the post-loop guard, or reintroduce silent truncation.

## Review gate

Neon pre-change review returned ISSUES FOUND; its requirements for explicit pools, a passing synthetic label fixture, non-exception skip coverage, exact count/redaction assertions, date/scope hygiene, and rollback/regression rules are incorporated above. DeepSeek implements only this spec. A reserved Neon post-test review covers the integrated diff and actual test output. No paid call is triggered merely by the scheduler.
