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

- **Corpus: 577 admitted lines across 178 items** (max 9/item), plus the existing 444-line corpus = **1,021 private print lines**.
- **Target ~4,800 total** (Fable 2026-12-02). 2,500 is the 12-12 checkpoint, not the gate.
- Corpus size = items x 6 lines/item x ~42 % admission. 178 items gives 577. Reaching 4,800 needs **~1,650 items**, so harvest is the only lever.
- **Admission is flat at ~42 %** and no cheap signal predicts it: page lap_var quartiles 43/44/44/40 %, DjVu mean_conf AUC 0.537, aspect ratio 0.577, contrast 0.459. Order the queue **round-robin with a 600 px width pre-drop**; do not rank by sharpness or confidence.
- Rule: inter-reader CER <= 10 %, both texts >= 15 chars, one pre-named reader's text, <= 6 lines per item.
- Throughput 61 lines/hour end to end (measured from the label files, not from wall clock); up to 115/hour inside a batch when both slots run.
- Reader split: 100 % print, 0 % newspaper - the newspaper gain consumes no reader hours.
- GPU 12-05: 26 h newspaper 30k, 2 h print zero-shot baseline on a frozen held-out set, 2 h reserve. No print fine-tune until >= 1,000 lines exist.

## HARVEST
- The WSL VM reboots without warning: it kills every detached process and wipes /tmp. Operational scripts live in `data/run/` (score_batch, build_corpus, make_batch, sheet_batch) and `data/run/boot_start.sh` is registered with cron @reboot.
- **The harvest driver also dies mid-run, not only at boot** (three times on 2026-12-02, once with 314 items banked). data/run/boot_start.sh is idempotent and now runs on cron @reboot AND every 5 minutes, so a dead driver is replaced within five.
- frontier `scrape/urdu-pre1930/items-scrapeapi.jsonl`, 11,888 items; **228 harvested, target 460**. Round-robin API order, NOT sharpness-ranked (that collapsed the rate to 1 item in 4 h).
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

## OPERATIONAL RULES LEARNED THE HARD WAY (2026-12-02)
- **`kaggle datasets version` defaults `--dir-mode` to skip**, which silently drops every subdirectory. Any dataset whose payload is in folders must be versioned with `-r zip`. This shipped a 1,190-row corpus with zero images and would have failed the 12-05 corpus arm at merge.
- **`kaggle kernels push` starts a run.** Use `--no-run` to arm a kernel without spending quota. I burned the last 0.10 h ignoring that.
- **Reader briefs: 5 sheets, not 10.** 10-sheet briefs increasingly report running and never write; 5-sheet briefs complete. Re-dispatch is cheaper than a stalled 10.
- **One malformed JSON line from a reader kills both score_batch and build_corpus.** The scorer exits with no output and the builder aborts mid-rebuild, so a batch silently contributes zero lines. Both now skip bad lines and the scorer prints WARN with the count. Reader briefs also say: escape quotes and backslashes.
- **Never score a batch while a reader is still writing it.** A partial B file misaligns the sheet join and produced a false 58.7 % median CER on label-p8 that settled to 12.5 %.
- **A delegated task can report `running` while `list_agents` shows zero working.** Those are zombies: cancel and re-dispatch with a shorter brief.
- **The WSL VM reboots** and kills detached jobs; `/tmp` is wiped. Scripts live in `data/run/`, and `data/run/boot_start.sh` is on cron `@reboot`.
