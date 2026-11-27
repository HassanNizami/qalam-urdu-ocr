# guardrails

<!-- HARD CAP: 25 rules. One line each. On rule 26, merge or prune the oldest obsolete rule. Never let this file bloat. -->

1. Always read `REPO_MAP.md` and `guardrails.md` before editing.
2. Keep edits strictly scoped to the task; never refactor unrelated files.
3. Never bypass typecheck/lint with `any`, `@ts-ignore`, or silenced errors.
4. Never stage, diff, or delete `data/` or `logs/`; they are datasets/runtime, not code.
