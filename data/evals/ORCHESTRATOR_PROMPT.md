# Qalam Urdu OCR — current orchestrator prompt (maintained, 2026-12-03 23:05 UTC)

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
- **The Carbon consult skill file is MISSING** at `~/.agents/skills/consult-carbon/SKILL.md` (ENOENT, found 2026-12-03 23:00 UTC). Neon is unaffected and remains the cheap default. Do not claim a Carbon consult can be dispatched until that file exists; use Neon or work alone.

## CURRENT NUMBERS (2026-12-03)
- PRO PRINT CORPUS IS FINAL AT 13,188 lines and the dataset is versioned: 3,809 private reader-labelled + 444 old corpus + 8,935 UTRSet-Real (ICDAR 2023 real annotated Urdu print lines, train only). Build counts: 3,842 private corpus rows minus 32 duplicate images minus 1 missing image = 3,809; 64 UTRSet train rows whose text matched a test text dropped; 4 text dups and 2,006 test texts on file. UTRSet states NO dataset licence, so it is Pro-only and must never be described as permissive. Never train on its test split (2,092 lines).
- PRO print corpus: **2,495 admitted lines across ~360 items**, top item 1.00 % of lines; Kaggle dataset `qalam-print-corpus` payload is built by `data/run/build_dataset.py` (re-run before every version, version with `-r zip`; last upload 2,848 rows / 218 MB, needs one more version before 12-05).
- OS NEWSPAPER 20.64 % (400-line two-reader ref, own error ~1 %).
- OS PRINT 37.26 % on held-out `mha_aab_e_hyaat_1913` (345 lines, ref error 4-6 %); 37.49 % on `vqait_e_hind_1864`.
- **PRINT 37.26 % / 37.49 % PROVENANCE UNKNOWN (2026-12-03 22:55 UTC).** Four attempts to reproduce them under one evaluator failed on three different schema errors (missing `uid`, wrong image root, ground truth under `text` instead of `reference`). The claim that UTRSet-Real reads '17.9 points worse than mha_aab' is WITHDRAWN and must never be quoted. The 55.11 % on UTRSet's held-out test stands alone as a single-protocol measurement. The density finding (UTRSet p50 5.62 px/char@32 vs mha_aab 4.47) is protocol-free and still stands.
- OS HANDWRITING NUST 40.08 %, PUCIT 46.39 %.
- RETRACTED: '31.30 % on fasana_ajaib_1864' (in-sample) and the '6-point book spread'. Do not restate them.
- Capacity closed: 120M worse than 70M; render pretrain does not transfer. No 500M rung.

## PRINT DATA (the binding constraint)

- **Corpus: 13,188 lines** = 3,809 private + 444 old + 8,935 UTRSet-Real. Line p50: UTRSet 54, private 30, merged 41, ship test mha_aab 68. At the model's 32 px input height all three sources measure the same 2.0 px stroke; the raw-crop 5-vs-12 px reading is WITHDRAWN.
- **Reader labelling is CLOSED** (17 batches, 3,842 private lines, ~11 reader-hours, +1,638 on 2026-12-03). The merged corpus is 2.1x the 6,300 stop point. Do not open new batches; if more data is needed, check public datasets first.
- **Target ~4,800 total** (Fable 2026-12-02). 2,500 is the 12-12 checkpoint, not the gate.
- **Admission is 33.7-44.3 % across the last seven batches** and the low/high split is NOT proven to be two modes (Neon, 2026-12-03): at n=210-371 the binomial SE is 2.6-3.3 pp against a 3.9 pp gap, and the non-overlapping medians show only a ~1.5-2 pp CER shift across the 10 % gate. Reader/prompt drift is an untested alternative cause; join batch order to reader ID before believing any mode.
- **Retraction chain, do not re-derive it**: 'admission is rising' -> 'admission is dipping' -> 'partial sample' -> 'two modes' -> 'drift, unproven'. Five wrong readings in one evening came from reading noise as signal. Only a measured, replicated effect counts.
- **Any sheet-count or cheap-signal predictor of admission must pass leave-one-out AUC >= 0.85 AND beat the raw 5-sheet admission baseline.** The 5-sheet median CER alone fails on three counts: crops/sheet is unknown, its SE rivals the 1.5 pp gap, and it misses sub-15-character attrition. Do not build one until that test is run.
- Rule: inter-reader CER <= 10 %, both texts >= 15 chars, one pre-named reader's text.
- **THE CROP RULE IS MANDATORY IN EVERY READER BRIEF and is worth ~20 points of admission, measured.** Controlled test 2026-12-03: the same 5 label-p19 sheets (al-faqeeh issue 1, multi-line and one two-column crop), same reader model, only the rule added -> admission 6.1 % -> 26.5 % (3 -> 13 of 49 pairs) and median inter-reader CER 36.6 % -> 15.4 %. Rule: transcribe ONLY the fully visible dominant line; ignore half-cut neighbours and the other column. n=49 pairs, one item, so the point estimate is large enough to act on but is not a general effect size.
- **Do not trim yield by early-stopping on noisy medians.** The lower-admission batches still pass the same 10 % gate, and their lines are the harder scans the corpus needs.
- Reader split: 100 % print, 0 % newspaper - the newspaper gain consumes no reader hours.
- GPU 12-05 order: newspaper 30k steps, then print arm A (repair-only ALTO labels), then arm B (repair + corpus). ~1.5 h each.

## HARVEST
- The WSL VM reboots without warning: it kills every detached process and wipes /tmp. Operational scripts live in `data/run/` (score_batch, build_corpus, make_batch, sheet_batch) and `data/run/boot_start.sh` is registered with cron @reboot.
- **The harvest driver also dies mid-run, not only at boot** (three times on 2026-12-02, once with 314 items banked). data/run/boot_start.sh is idempotent and now runs on cron @reboot AND every 5 minutes, so a dead driver is replaced within five.
- frontier `scrape/urdu-pre1930/items-scrapeapi.jsonl`, 11,888 items; **423 harvested / 63 rejected, target ~460**. Round-robin API order, NOT sharpness-ranked (that collapsed the rate to 1 item in 4 h). New harvest items are UNREAD books: spend 18 reader-reads on a 10-line legibility probe before committing 180 to a batch.
- `--djvu-name` is REQUIRED (DjVu files are named after the Urdu title). Arabic-letter ratio >=0.30 or drop the item.
- **A hung `archive_lines` child blocks the whole driver** (`subprocess.run`). `data/run/harvest_watchdog.sh` kills only a STALLED child (age > 600 s AND no CPU across a 10 s sample AND no file under data/harvest changed in 25 min) or a child past MAXS=7200 with no files. It logged `watchdog: child=<pid> age=<s> cpu=<> files=<> action=<> reason=<>` at 2026-12-03T15:56Z and correctly kept a live child at age 3229 cpu=no files=no only because MAXS had not elapsed - which was ~1.3 h wasted; the stall gate now covers that case.

## GPU
- 30 GPU-h/week, refresh 2026-12-05T00:00Z. A session bills WALL CLOCK.
- **Timing measured, not estimated: 0.29 s/step.** pro-news v5 ran 9,000 steps and finished in 2,660 s (45.6 min) including install and eval. 30 k steps is **~2.4 h**, not 26 h. The 30 h week is not the constraint; the 12 h session cap is, and nothing queued comes near it.
- **Print-arm invocation verified on CPU 2026-12-03 (1 optimizer step, exit 0, checkpoint written, 40 rows, 0 missing images).** Invocable form: `../.venv/bin/python kaggle/owned_finetune.py --init data/kaggle-print-v5/qalam-1-print-v5-replay-70m.pt --pool-jsonl <labels> --pool-any-split --val-lines N --steps S --batch B --imgW 800 --device cuda --seed K --out <ckpt>`. Three traps this settled: (a) the print-v5 checkpoint is at `data/kaggle-print-v5/qalam-1-print-v5-replay-70m.pt` (280,595,453 bytes, hrnet_w48), NOT under a `qalam-print-v5-ckpt/` dir; (b) there is NO `--accum` flag; (c) `--val-lines` defaults to 200, so on a short label list it takes every row for validation and leaves no training lines - always pass an explicit `--val-lines`.
- **Kernel audit 2026-12-03 22:00 UTC: NOT READY, two blockers.** (i) `pro-news` has no `--preflight` flag - only `--selftest` - so its input gate cannot run before a session; `--selftest` passes (`ok true`). It also does not forward `--seed`, so owned_finetune falls back to SEED=0 and the second-seed rerun needs a kernel edit. (ii) The pro-print-corpus row expectation is unsettled: it attaches 13,188 corpus rows. The '~1,900' figure I carried was the REPAIRED ALTO POOL, not the corpus - merged = repaired (~1,900) + corpus (13,188), so 13,188 attached is correct and the '~1,900 expected' reading was my error. Every preflight FAIL seen locally is `/kaggle/input MISSING` and must be re-run on Kaggle with inputs mounted before the window.
- **Dev split is now a first-class dataset (2026-12-03 23:00 UTC).** `hassannizami2012/qalam-print-dev` is created, ready, and attached to BOTH print kernels (pro-print and pro-print-corpus are at kernel version 2, pushed with `--no-run`). Contents: labels.jsonl 386 admitted pairs from 6 books x 100 crops, crops/ 386 PNGs in 6 book dirs, uid = `<book>/<file-stem>`, text is the reader-A transcript. Before this fix NO kernel had a dev source, so the dev-selected-checkpoint protocol could not have run at 12-05 - the arms would have selected on the kernel val split, whose repaired-ALTO labels favour arm A. That hole is closed.
- **Admission rule as implemented is symmetric:** both >=15 chars, inter-reader CER <=0.15, and `min(lenA,lenB)/max(...) >= 0.90` (a one-sided 1.10 cap rejects two rows that the symmetric rule keeps; symmetric reproduces the 386 exactly).
- Armed queue: `pro-news` v6 at 30k steps (`QALAM_STEPS=30000`, save-every 1500, 1,500-step window early stop), then `pro-print` A and `pro-print-corpus` B (~45 min each at the hardcoded 9,000 steps).
- **Micro vs macro correction (2026-12-03):** pro-news v5 is **17.44 % micro CER** on the same 400-line reference the OS 20.64 % is measured on -> **-3.19 points**, not the -2.65 that the macro-over-blocks number gave. The macro deltas (v3 -1.71, v4 -1.87, v5 -2.65) stand as macro; never compare them to the OS micro headline.
- v5's paired bootstrap did not print, so the 95 % lower bound is still unknown. v6 MUST print it before any tier claim.

## EVERY RUN
1. kernels list, quota, detached jobs, harvest alive; acknowledge every delegated task - including ones whose summary arrived by notification.
2. Record `data/evals/<name>-<date>.json`; append to `.agent_todo.md`.
3. CPU work when no GPU: harvest, label, sheets; and check whether a public dataset already covers the gap before scheduling more reader hours.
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
- **A re-run of `build_corpus.py` duplicated rows.** It appended unconditionally; p17 re-scored 86 admitted against 70 already in the corpus. It now skips (batch, sheet, index) keys already present and prints `skipped-existing N`. Any append-only corpus builder must be idempotent.
- **`delegate_task` with `mode:'wait'` can fail at the MCP layer with REQUEST_TIMEOUT while the child still runs.** Retry with the SAME `clientRequestId` in `mode:'async'`: the duplicate request returns the original task and its result instead of starting a second child.
- **Never write a corpus line from a batch that was only partly scored.** Score only after both readers have stopped writing (see the 58.7 % false median).
- **Build the contact sheets BEFORE dispatching readers.** A p18 dispatch went out against a batch that only had `pool.jsonl`; both readers searched, found no sheets and correctly refused to invent text. That is the right failure, but it cost a dispatch cycle. `ls data/<batch>/sheets | wc -l` first.
- **A terminal task that has not been acknowledged still holds a slot**, so a batch of finished readers can silently block the next pair. `task_status` every task, including ones whose summary arrived by notification.
- **The watchdog is now per-child:** it kills only when age > MAXS (7200) AND the child used no CPU across a 10 s sample AND no file under data/harvest changed in STALL_MIN (25) minutes. It had been killing live long DjVu conversions at 60 min. Log line: `watchdog: child=<pid> age=<s> progress=<yes|no> action=<kill|keep>`. Never leave a test process behind: a dummy `archive_lines` loop burned a core and looked like a live child.
- **`build_corpus.py` is idempotent** (skips (batch, sheet, index) keys already in the output and prints `skipped-existing N`). Re-running a partly scored batch is now safe; before the fix it duplicated 70 lines.
- **Never compare ink or stroke across crops of different raw height.** The first UTRSet vs mha_aab stroke comparison read 5.0 vs 12.0 px and looked like a thin-vs-bold domain mismatch. Both crops are resampled to 32 px line height by the model, and at that scale both measure 2.0 px. Always normalise to the model's input height before measuring typography.
- **A dataset that arrives without a licence is Pro-only.** UTRSet-Real states no licence in its README (only UrduDoc is explicitly licence-gated). It may train the Pro tier, which makes no permissive claim; it may never be used for the OS tier's permissive claim, and silence is the required behaviour if asked.
- **The largest measured corpus lever was a download, not reader hours.** 8,935 labelled real print lines arrived in one fetch and one merge, 2.4x everything the reader programme produced in five hours today. Check the literature's public datasets before scheduling more labelling.
- **A dataset rebuild dedupes, so its row count is NOT the source file's line count.** build_dataset dropped 32 duplicate images and 1 missing image, giving 3,809 private rows from a 3,842-line corpus. Expect the smaller number, and never stop a publish because the count 'does not match' the brief without doing the subtraction first.
- **Every kernel pushes with stale tests eventually.** The 12-05 step change left assertions on 15000 steps and 1500 save-every; verify.sh refused the commit and the fix belonged in the tests, never in the kernel. Run verify and read WHICH test failed before touching anything.
- **Smoke the trainer on CPU before spending GPU wall clock.** One `--steps 1 --batch 2 --device cpu` run on 40 real rows proved the 13,188-row merged corpus resolves end to end (0 missing images) and caught the wrong checkpoint path, the missing `--accum`, and the 200-row `--val-lines` default - all three would have failed at 12-05 and billed wall clock for nothing.
- **Read a scorer's field schema before dispatching a probe.** `kaggle/owned_eval.py` needs `uid` on reference rows and the ground truth under `reference`, not `text`. Two dispatches died because I sent workers at the evaluator without grepping `row[` first. One grep would have shown both fields.
- **Never let a worker delete its own probe inputs or logs during cleanup.** A protocol can only be matched against artifacts that survived; the first UTRSet probe deleted its file and run log, which made probes 1 and 2 unanswerable and forced two wasted attempts.
