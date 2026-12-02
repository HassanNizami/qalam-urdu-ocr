# Qalam Urdu OCR — current orchestrator prompt (maintained, 2026-12-02)

Repo `/home/hassan/.deepai-code/scratch/qalam-urdu-ocr`; python `../.venv/bin/python`; kaggle `../.venv/bin/kaggle`.
20-day run 2026-12-02 → 2026-12-22. Orchestrator never writes code; one fresh Haiku coder per micro-step.

## Decisions (final)
1. OS tier keeps an honest permissive claim; Pro makes no permissive-provenance claim. Never publish a false claim; silence is fine.
2. No paid GPU credits, no paid labels. Labels only from our own vision subagents, cross-checked.
3. OS must be 'pretty good' but clearly below Pro, achieved by data and recipe, never by degrading shipped weights.

## DISPATCH DISCIPLINE (this was a silent failure twice)
- `delegate_task` takes `target={providerInstanceId:'deepai', model:'deepai/claude-haiku-5-5', options:{thinking:'high'}}`.
  Bare `providerInstanceId`/`model` arguments are IGNORED and the child silently runs on the inherited model.
- Always verify the child with `task_status` → `providerInstanceId` + `model` before trusting its output.
- Cap: 2 subagents at a time; finished-but-unacknowledged tasks still hold a slot. Acknowledge with `task_status`.

## CONSULT POLICY (Theos, not call counts)
- ~235-280 Theos/day; Fable 20 Theos per request, Neon 12. That is ~14 Fable or ~23 Neon requests a day.
- **Batch**: put all open questions for the day into ONE request per consultant. Same topic within the cache window beats separate sends.
- Spend through the day. Unused Theos do not roll over, so hoarding wastes them.
- Track in `.consult_budget.json` (`theos_daily`, `cost_fable` 20, `cost_neon` 12).

## CURRENT NUMBERS (2026-12-02)
- OS NEWSPAPER 20.64 % (400-line two-reader ref, own error ~1 %).
- OS PRINT 37.26 % on held-out `mha_aab_e_hyaat_1913` (345 lines, ref error 4-6 %); 37.49 % on `vqait_e_hind_1864`.
- OS HANDWRITING NUST 40.08 %, PUCIT 46.39 %.
- RETRACTED: '31.30 % on fasana_ajaib_1864' (in-sample) and the '6-point book spread'. Do not restate them.
- Capacity closed: 120M worse than 70M; render pretrain does not transfer. No 500M rung.

## PRINT DATA (the binding constraint)

- **Target ~4,800 admitted lines by 12-22** (Fable 2026-12-02). 5k is reachable on throughput but NOT on pool: 398 banked + ~4,500 remaining = ~4,900 print-only, ~5,340 with the 444 clean lines.
  2,500 stays as the 12-12 CHECKPOINT, not the gate. 4,600 more lines = 75 h at 61/h or 40 h at 115/h.
- Labelling priority follows SHARPNESS: max 7 lines per item, any single book capped at 15 %. Re-measure admission on the first 200 sharp crops; below 38 % the target is unreachable.
- Reader split: **100 % print, 0 % newspaper** - the newspaper gain consumes no reader hours.
- GPU order for 12-05: 26 h newspaper 30k, 2 h print ZERO-SHOT baseline on a frozen held-out set, 2 h reserve. No print fine-tune at 398 lines - without a baseline the 3-point gate is unmeasurable.
- **Keep the two-reader rule.** Median inter-reader CER 9.4 % implies ~5 % per-reader error; A-only admits that as label noise. Recover throughput instead: 5-sheet briefs (readers stall at 3-7 of 10), auto-redispatch, keep both slots busy.
- Labelling gate PASSED: 400 crops stratified over 210 items, 358 pairs scored, 143 admitted (39.9 %), lower 95 % bound 34.9 %.
- First production round: 100 crops -> 45 admitted (45 %). Gate 143 admitted; p2 144 admitted (41.9 % of 344 pairs). data/private-corpus.jsonl holds 288 lines across 154 items, max 5 per item.
- Pool 11,365 crops -> ~5,100 lines.
- THROUGHPUT, measured from the label files: label-gate + label-p2 + label-p3 span 2.97 h and produced 181 admitted lines, about 61 lines/h overall and up to 115 lines/h inside a single batch when both slots run.
  Treat 61/h as the planning number: two readers rarely run concurrently for a full hour.
  An earlier 52 lines/h figure included orchestrator idle time and is WRONG - it drove a re-cut to 2,500 lines that is now under review.
- Slot hygiene: a finished-but-unacknowledged delegated task still holds a slot. Call task_status on every finished task immediately.
- Admission rule: inter-reader CER <=10 %, >=15 characters, one pre-named reader's text, <=40 lines per item.
- Traps: exclude the evaluation books AND other editions of the held-out title; split by ITEM not line; never label 64 px crops; two same-family readers can agree on the same error, so agreement is not correctness.

## HARVEST
- frontier `scrape/urdu-pre1930/items-scrapeapi.jsonl`, 11,888 items; 223 harvested of a 260 target.
- `--djvu-name` is REQUIRED (DjVu files are named after the Urdu title). Arabic-letter ratio >=0.30 or drop the item.
- **A hung `archive_lines` child blocks the whole driver** (subprocess.run). `data/run/harvest_watchdog.sh` kills children older than 25 min.

## GPU
- 30 GPU-h/week, refresh 2026-12-05T00:00Z. A session bills wall clock: 0.25 h install + ~0.28 s/step.
- Armed queue: `pro-news` v6 at 30k steps (`QALAM_STEPS`, save-every 1500, 1,500-step window early stop), then `pro-print` A and `pro-print-corpus` B.
- Pro newspaper evidence: 6k/7.8k −1.71; 6k/9.8k −1.87; 9k/9.8k 15.67 % vs open 20.64 %.

## EVERY RUN
1. kernels list, quota, detached jobs, harvest alive.
2. Record `data/evals/<name>-<date>.json`; append to `.agent_todo.md`.
3. CPU work when no GPU: harvest, label, sheets.
4. Consults: one batched request per consultant per day-cycle; Fable for plan, Neon for a single decision.
5. Update this file when anything material changes.
6. `./scripts/verify.sh` and wait, then commit and push.