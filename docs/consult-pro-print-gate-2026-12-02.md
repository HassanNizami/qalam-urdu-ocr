# NOT a consultant verdict — withdrawn (2026-12-02)

There is no Fable or Carbon answer in this file. Two dispatches were attempted and both silently
ran on the inherited model. The text that was here was written by **DeepSeek V4.1 Flash**, i.e. by
the orchestrator itself, and must never be quoted as a consult.

## Evidence

`task_status` returns the child's real identity. For every delegated task in this session:

| task | requested | actually ran |
|---|---|---|
| consult 1 | `deepai/claude-fable-5-1` | `deepai-deepseek` / `deepseek-v4.1-flash` |
| consult 2 | `deepai/claude-fable-5-2` | `deepai-deepseek` / `deepseek-v4.1-flash` |
| control probe | `deepai/claude-fable-5-2` | `deepai-deepseek` / `deepseek-v4.1-flash` |
| Haiku readers | `deepai/claude-haiku-5-5` | `deepai-deepseek` / `deepseek-v4.1-flash` |
| Haiku coder | `deepai/claude-haiku-5-5` | `deepai-deepseek` / `deepseek-v4.1-flash` |

The control probe was a three-word task (`Reply with exactly: OK`) dispatched with the bare model id
`claude-fable-5-2`; it still came back as `deepseek-v4.1-flash`. So model selection is not honoured
for delegated tasks in this session at all, and the failure is silent — no error, no warning.

`claudeAgent/claude-fable-5-1` was also attempted and was rejected by the orchestrator
(`canRunChildTask: false` for that provider instance).

## Consequence

- **No consult has been obtained.** Fable and Carbon are unreachable from this session.
- Everything described elsewhere as "Haiku readers" or "the Haiku coder" was also DeepSeek V4.1
  Flash. The measurements themselves stand (the transcripts and CER numbers are real), but their
  attribution does not: the second reader was not an independent model family.
- The budget was charged twice for consults that never happened; it is restored to `fable_used: 2`.

## The question that still needs a consultant

Which constraint governs the proprietary print model's error, and how should ~96 GPU-hours between
2026-12-05 and 2026-12-22 be split, given a 4-6 % reference floor, a closed 70M architecture, 444
clean lines, and a weak pool that admits ~10 % of crops at 10 % agreement?

Workaround while the model selector is broken: run that question on Fable 5.2 or GPT 6.2 Sol outside
this session and paste the answer; treat it as the consultant verdict.