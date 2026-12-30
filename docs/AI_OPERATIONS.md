# AI operations — Qalam Urdu OCR

Global rules: `~/.agents/AGENTS.md`. This page is project-specific.

## Provider

- Kimi K3.1 Pro (`endpoint/moonshotai/kimi-k3.1-pro`) runs in **oh-my-pi (omp)** as the app Pi provider, full-access/build, through `kimi-proxy` 43117. The proxy keeps `reasoning_effort=max`, owns the 500k context pin (`moonshotai/kimi-k3.1-pro=500000` in the app settings), and rides out NVIDIA `429/503/504` bursts with bounded retries (120s per-attempt upstream timeout, 180s total retry deadline) so a dead/hanging upstream returns an error in ≤3 min instead of keeping a turn "thinking" for ~45 min. Streaming requests get SSE headers plus `: keepalive` comments immediately so omp's 300s header timeout does not fire while the upstream retry loop runs; a client disconnect cancels the pending retry.
- OMP auto-updates weekly on the stable channel; the previous binary is retained for rollback.
- Key: `~/.config/deepai-code/ai/.env.local` (mode 600). OMP is the only Kimi runtime.

## Roles

- **Kimi K3.1 Pro — owner, boss, lead implementer.** Kimi decides direction, priorities, architecture, and acceptance, and writes the code. There is no second reviewer and no approval loop.
- **DeepSeek V4.1 Flash 1017 (`deepai/deepseek-v4.1-flash`, thinking `max`) — subagents.** 0 Theo/request; scoped chunks only, max 2 concurrent, no design ownership; Kimi reviews every diff. Muse Ember and DeepSeek V4.1 Flash 1214 are retired as subagents.
- **No other models.** Gemini 4 Neon (control plane) and Claude Fable (architect) are retired.

## Planning and review

- Any 3+ file or architectural change starts with Kimi's own short plan in `.ai/ROADMAP.md`.
- Single-file fixes need no plan.
- Before calling work done, Kimi runs the tests and `./scripts/verify.sh`, then records what changed in `.ai/CEO_STATE.md`.
- DeepSeek subagent output is reviewed by Kimi before integration.

## Delegation

- The app bridge `delegate_task` target for subagents is `{providerInstanceId:"deepai", model:"deepai/deepseek-v4.1-flash", options:{thinking:"max"}}`.
- If Kimi's thread does not expose `delegate_task`, Kimi does the work itself. Do not block on it and do not fabricate delegation.

## Counters

- `ai-control status` shows the local Theo estimate and the prompt counters.
- `ai-control prompt --files N` counts a file-changing prompt; at 10 a checkpoint is due and `ai-control checkpoint --summary "..."` writes one.
- The local ledger is not the official meter.

## Checks

```bash
../.venv/bin/pytest -q tests/test_ai_control.py tests/test_kimi_proxy.py
./scripts/verify.sh
~/.agents/bin/ai-control status
```

See `docs/DECISIONS.md` for accepted decisions.
