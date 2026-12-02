# Consult status and the ALTO confound — 2026-12-02

## 1. The Fable consult did not run

Dispatched correctly this time (`target: {providerInstanceId: "deepai", model: "deepai/claude-fable-5-2"}`,
verified `provider=deepai model=deepai/claude-fable-5-2` on the child). It failed with:

```
403: You've used today's Theos. They refresh at 2026-12-02T12:12:39+00:00.
```

So there is still **no Fable verdict** on the Pro print plan.

## 2. Why every previous consult was DeepSeek

Both `~/.agents/skills/consult-fable/SKILL.md` (line 19) and `~/.agents/skills/consult-neon/SKILL.md`
(line 12) already say the model must be passed **inside `target`**, and that a top-level
`providerInstanceId`/`options` is ignored by the server. I passed them at the top level, so every
child silently inherited `deepseek-v4.1-flash`. The rule was written down and I did not follow it.

Correct form:

```
target: {providerInstanceId: "deepai", model: "deepai/claude-fable-5-2", options: {thinking: "high"}}
```

## 3. Gemini 4 Neon's proposal (supplied by the user, not dispatched)

Neon's 0-GPU gate for 2026-12-05: measure the shipped model's CER on the 24,000 ALTO lines against
their labels. If it lands near the held-out 37.26 %, ALTO is in-domain and unexploited and print
training is justified; if it is much lower, ALTO is already easy and the hours go to the newspaper.

Also from Neon: 4 h of evaluation plus the start of the 15k newspaper run, and the remaining hours
to newspaper if the gate fails.

## 4. The ALTO confound — the gate as stated cannot be run

**The 24,000-line ALTO pool is the corpus the shipped print model was trained on.**
`github.com/jugaadcolab/TrainingData` is the source of both. The training split used 8 books and held
out `mha_aab_e_hyaat_1913` and `vqait_e_hind_1864` for evaluation.

Consequences:

- A low CER on ALTO lines would mean **memorisation**, not domain match, and the decision rule
  "near 37 % means unexploited" inverts.
- The pool is not an external data source for the Pro tier. It is the shipped model's training data.
- Only 346 ALTO lines are actually on disk (3 books: `fasana_ajaib_1864` 44, `mha_aab_e_hyaat_1913`
  246, `vqait_e_hind_1864` 56), and two of those three are the held-out books. The remaining 8
  training books were never fetched into the sparse clone.

## 5. What survives

- The direction is unchanged and agrees with my own reading: the newspaper arm is the only measured
  Pro gain; print has to clear a cheap gate before it gets hours.
- A gate that would work: CER of the shipped model on **held-out books it never saw**, which is what
  the 37.26 % already is — so the open question is not "is ALTO in-domain" but "is there any
  in-domain data the model has not seen at all". Today the answer is: 444 clean lines plus a weak
  pool admitting ~10 % of 8,612 crops.
- Quote Neon's gate only after the ALTO training/eval overlap is handled; as stated it measures
  memorisation.
