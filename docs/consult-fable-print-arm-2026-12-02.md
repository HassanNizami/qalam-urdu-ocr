# Fable 5.2 — the 24-hour print arm (2026-12-02)

Dispatched to `deepai/claude-fable-5-2` via `target`, child verified. Consult 1 of 5 today.

## Trigger

The 2026-12-05 gate Fable specified is **passing** on the sample it asked for:

| | |
|---|---|
| scored pairs | 74 |
| admitted (inter-reader CER <=10 %, >=15 chars) | 27 = **36.5 %** |
| lower 95 % bound | **25.5 %** |
| projected lines from 8,612 | 3,142 (lower bound **2,198**) |
| threshold | 1,500 → **PASS** |

The earlier 4-of-40 = 10 % figure came from the 8 books with the tallest median line height, not a
stratified sample, and is superseded.

## Recipe

- **Admission:** keep <=10 % CER and >=15 characters. Tightening does not remove shared reader errors,
  and yield at a tighter threshold is unknown.
- **Labels:** always one *pre-named* reader's text, never chosen per line.
- **Caps:** at most **40 weak lines per item**; the dominant clean book at most **25 % of clean draws**.
- **Mix:** every batch **50 % clean, 50 % weak**.
- **Dev:** 44 clean lines from non-dominant books, excluded from training.
- **Seeds:** three, **7 hours each**, identical data, step count fixed before any evaluation.
- **Decode:** one frozen greedy config, each seed decoded separately, no ensembling, neither reader
  involved.

## Stopping test

Fixed budget; checkpoint chosen on the dev set only.

**Win:** three-seed mean on `mha_aab_e_hyaat_1913` <= **36.24 %** (two bands) **and** worst seed
<= **36.75 %**.

**Hand-back number:** seed 1 above **36.75 %** at hour 7 returns the remaining **17 hours** to the
newspaper arm.

## Traps it named

- The gate is interim at 74 of 400 pairs; a final lower bound under 1,500 voids the arm.
- Both held-out books must be deduped from the weak pool first.
- Agreement selects easy lines, so gains may not reach hard ones.
- The 34-line book is a sanity check only.
