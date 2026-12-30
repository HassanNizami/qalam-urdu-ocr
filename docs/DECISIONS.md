# Architecture decisions

Consequential accepted decisions. Keep this short; do not use it as an activity log.

## 2026-12-18 — AI system (Kimi-led, no Neon)

- **Kimi is the boss.** `moonshotai/kimi-k3.1-pro` via oh-my-pi and the NIM proxy; max reasoning; 500k context. Kimi owns direction, priorities, architecture, acceptance, and implementation. There is no external reviewer and no approval loop; Neon and Fable are retired and no paid models remain.
- **DeepSeek V4.1 Flash 1017 is the only subagent.** `deepai/deepseek-v4.1-flash`, thinking `max`, 0 Theo, max 2 concurrent, scoped chunks only, never owns design. Muse Ember and DeepSeek V4.1 Flash 1214 are retired as subagents.
- **Plan/review cadence is Kimi's own.** Any 3+ file or architectural change gets a short plan in `.ai/ROADMAP.md` first; Kimi runs the tests and `./scripts/verify.sh` and records what changed in `.ai/CEO_STATE.md` before calling work done. `ai-control prompt --files N` counts file-changing prompts; every 10 a free checkpoint is due.
- **No Neon control plane.** `.ai/neon/`, `neon-state`, `scripts/ai/neon_control.py`, and the Neon scheduled runner were removed; the legacy archive lives outside the repo. `ai-control` no longer carries Neon counters, per-prompt caps, or a review clock.
- **Kimi 500k context.** The app rewrites omp `models.json` from `T3_PI_ENDPOINT_MODELS` on discovery; the supported syntax `id=500000` is pinned in `~/.deepai-code/userdata/settings.json` (`moonshotai/kimi-k3.1-pro=500000`), with the `omp-context` timer as residual safety net. `verify.sh` fails if the pin is missing.
- **Delegation is optional.** Use the app bridge `delegate_task` when the thread exposes it (`{providerInstanceId:"deepai", model:"deepai/deepseek-v4.1-flash", options:{thinking:"max"}}`, `runtimeMode:"full-access"`, `options` inside `target`). If it is absent in Kimi's thread, Kimi does the work itself; no blocking and no fabricated delegation.
- **Kimi full access is the default.** Every child uses `runtimeMode:"full-access"`.
- **Kimi RPM smoothing + max reasoning:** `kimi-proxy` is a systemd user service on `127.0.0.1:43117` with `Restart=always`; it enforces a 1.5s minimum gap, injects `reasoning_effort=max`, and retries 429/5xx with bounded backoff. 2026-12-16: NVIDIA `503 upstream_error` arrives in 15-20s clusters, so the proxy retries up to 8 times with full-jitter backoff (4s base, 60s cap, ~4 min total window, ~250s expected).

## 2026-12-02 — Print research

- Print is label-limited: require at least 1,500 reader-agreed lines at inter-reader CER <=10%, >=15 characters.
- Never train on the model's own high-CER labels; use reader-agreed lines only.
- Default hours to newspaper unless the print gate passes.
- Not SOTA; report measured numbers and limitations.

## Invariants

- UTRNet/UTRSet are CC BY-NC-SA 4.0; no commercial or SOTA claim.
- Keep `data/` and `logs/` out of Git and agent diffs.
- Macro CER and normalization presets are frozen unless explicitly approved.
- MCP: `ok` plus data or readable error; no traceback leakage.
