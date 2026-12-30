# Qalam Urdu OCR — project addendum

Global rules: `~/.agents/AGENTS.md`. This file adds project facts only.

## Roles

Global provider/model rules live in `~/.agents/AGENTS.md` and apply identically to every provider and harness.

- **Owner / boss / lead implementer when active:** Kimi K3.1 Pro at max reasoning. Kimi sets direction, priorities, architecture, and acceptance, and writes the code.
- **Worker / bounded subagent:** DeepSeek V4.1 Flash 1214 via the active layered model `deepseek-v4.1-flash` (reasoning `max`; automatic layers DeepAI Code → OpenCode free 1214 → Inferaft free 1214 → DeepAI Code). Scoped chunks only, max 2 concurrent, never design ownership.

## Planning and review

- The active lead plans its own work. Any 3+ file or architectural change gets a short plan in `.ai/ROADMAP.md` before editing.
- Single-file fixes need no plan.
- Run the tests and `./scripts/verify.sh` before calling work done, then record what changed and evidence in `.ai/CEO_STATE.md` (keep it under 100,000 tokens; `~/.agents/bin/ai-state trim .ai/CEO_STATE.md`).
- No other model reviews or approves the lead's work.

## App bridge

Use `subagent` / `subagent_fork` when exposed (current harness), or `delegate_task` if the app exposes it, targeting the active layered model (`deepseek-v4.1-flash`, reasoning `max`; legacy bridge target `{providerInstanceId:"deepai", model:"deepai/deepseek-v4.1-flash", options:{thinking:"max"}}`). Every child uses `runtimeMode:"full-access"` unless restricted. If no delegation tool is exposed, do the work directly.

## Facts

- Python 3.10+, `src/qalam_ocr`, full pytest suite, ruff via `../.venv`.
- Check: `./scripts/verify.sh` (changed-file ruff, full pytest, secret/escape-hatch scan).
- MCP: `qalam-urdu-ocr`; tools `urdu_models`, `urdu_normalize`, `urdu_format_text`, `urdu_score`, `urdu_ocr_image`, `urdu_ocr_pdf`, `urdu_ocr_batch`; models `newsprint`, `docs`, `print`, `handwriting`, `newspaper`, `auto`.
- Pipeline: `preprocess/layout_rtl.py` → `engine/utrnet_backend.py` → `ctc_beam.py` + `lm.py`.
- Never stage, diff, delete, or send `data/` (7.5G) or `logs/`.
- UTRNet/UTRSet are CC BY-NC-SA 4.0; no commercial or SOTA claim.

## State and key

- Project: `.ai/CEO_STATE.md`, `.ai/ROADMAP.md`.
- Global quota/ledger/key: `~/.config/deepai-code/ai/`.
- Key: `~/.config/deepai-code/ai/.env.local` mode 600; never in this repo.

## Rules

- Read global `~/.agents/AGENTS.md`, this file, `.ai/CEO_STATE.md`, and `.ai/ROADMAP.md` before acting; re-read relevant chat/history after a provider/model switch.
- Read before edit; smallest coherent change; preserve conventions.
- DeepSeek V4.1 Flash 1214 subagents only take scoped chunks. At most 2 subagents at once; the lead reviews every diff.
- Run the tests and `./scripts/verify.sh` after edits. Record results in `.ai/CEO_STATE.md` (<=100,000 tokens, trimmed).
- Do not change benchmark scoring, normalization, or CER macro silently.

## Retired

Haiku coder, consultant loop, `.pi` guard, `guardrails.md`, `REPO_MAP.md`, repo-level consult budget, Claude Code, Codex, base Pi, Gemini 4 Neon (control plane), and Claude Fable (architect) are gone. `pi` (omp) and alternate `acpRegistry_dsh` app provider instances were removed 2026-12-29; automatic layered providers are DeepAI Code → OpenCode → Inferaft.
