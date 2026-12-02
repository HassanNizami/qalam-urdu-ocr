# Fable 5.2 verdict — Pro print gate and the 96-hour split (2026-12-02)

Dispatched to `deepai/claude-fable-5-2` with the model inside `target`; child verified as
`provider=deepai model=deepai/claude-fable-5-2`. Consult 1 of 5 today.

## Recommendation

**Print is label-limited, not compute-limited.** Default every hour to the newspaper arm unless the
2026-12-05 gate passes. Fable expects the gate to fail on current numbers.

## Constraint order

1. **Labelled book diversity** — 8 training books, 37 % CER on unseen books.
2. **Trustworthy label supply** — no humans available; readers agree on 4 of 40.
3. **Reference noise** — 4-6 %.
4. Compute.
5. Capacity — closed.

## 96-hour split

| hours | work |
|---|---|
| **60** | newspaper: the 15,000-step run, then a continuation if still improving |
| **24** | print, conditional on the gate; if the gate fails these hours go to newspaper |
| **12** | evaluation and reserve |

## Self-training rule

**No hours on the model's own labels** (37 % CER). Self-training is justified only on reader-agreed
lines: at least **1,500 lines** at inter-reader CER **<=10 %**, each **>=15 characters**, drawn from
**>=8 new books**, with no single book above **25 %** of the total.

## The 2026-12-05 gate

Run both readers on **400 random crops** of the 8,612, stratified by item and deduplicated against all
ten ALTO books.

Pass if the **lower 95 % bound** of the agreement rate multiplied by 8,612 is **>= 1,500**.
The current 4/40 sample implies about 860 lines, with a 95 % interval of roughly 340-1,990.

## Traps it named

- CER measured on the ALTO corpus measures memorisation.
- Two readers can share errors; agreement is not truth.
- Print gains under **1.0 point** (twice the 0.51-point band) are noise.
- The 34-line held-out book resolves nothing.
- The 86,557-page corpus is unusable without terms.
