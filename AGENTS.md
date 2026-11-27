# Qalam Urdu OCR — repo addendum

The role system and loop live in the environment `AGENTS.md`; this file only adds repo facts.

- Python 3.10+, `src/` layout (`src/qalam_ocr`), tests in `tests/`, ~500 tests.
- Check: `./scripts/verify.sh` — ruff on **changed** Python files + pytest via `../.venv`, diff vs `refs/agent-baseline`.
- Never stage, diff, or delete `data/` (7.5G) or `logs/`.
- After the user edits files manually: `./scripts/verify.sh --baseline`.
- Pre-existing ruff debt exists; only changed files are linted.
- `.ESCALATE_LOCK` blocks edits; consult, apply via the coder, then `/unlock`.
- `AGENTS.md` here is additive only; the orchestrator, coder, and consultant prompts are in `~/.agents/prompts/`; the coder agent is `.pi/agents/worker.md`.
