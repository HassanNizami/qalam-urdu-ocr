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

- **Target 6,000 admitted lines by 12-22** (Fable 2026-12-02), not 30,000. 30k would need ~170 reader-hours and ~3x the crops.
- Reader split: **100 % print, 0 % newspaper** - the newspaper gain consumes no reader hours.
- GPU order: 12-05 armed 30k newspaper run; 12-12 print pilot on >=5,000 lines; 12-19 scale only if it gains >=2.0 points.
- **Read sequentially**: reader A reads everything; reader B reads ONLY crops whose A transcript is >=15 characters. Pre-drop crops whose geometry predicts <15 characters.
- Labelling gate PASSED: 400 crops stratified over 210 items, 358 pairs scored, 143 admitted (39.9 %), lower 95 % bound 34.9 %.
- First production round: 100 crops → 45 admitted (45 %), median inter-reader CER 6.8 %.
- Pool 11,365 crops → ~5,100 lines. Throughput ~180 lines/h with two readers → ~28 h for 5k.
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