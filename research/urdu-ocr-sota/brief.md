# Question

What public data and what training recipe would produce a materially better Urdu Nastaliq OCR
line recogniser than the current 70M CTC model, for three domains (handwriting, lithographed print,
modern newspaper), with no paid labels and no synthetic data - and what does the evidence say about
the achievable CER?

A stranger should be able to judge the answer by checking: (a) which datasets exist, their size,
provenance and licence; (b) what published systems achieve on Urdu line OCR and on which benchmark;
(c) whether any of those datasets can be used for a permissively-licensed free tier and which can
only be used by a tier that makes no permissive claim.

## Corrections to the prompt that frame this research
- The Pro PRINT score is 17.44 % for NEWSPAPER, and both are currently in-sample and unquotable.
  Pro print has never been measured. Print OS is 37.26 % on one held-out book.

## Facets

f1. Public Urdu Nastaliq LINE-level datasets: which exist, how many lines, resolution, licence.
f2. Urdu NEWSPAPER line OCR data specifically - does any public set match a modern newspaper domain?
f3. Published SOTA for Urdu/Arabic-script line recognition in the last three years: architecture,
    training size, and the CER it reports, on which benchmark.
f4. Pretraining strategy that transfers to Nastaliq: from-scratch vs script pretraining vs
    self-supervised (DINO/MAE) vs distillation from a larger recogniser - what does evidence support?
f5. Known failure modes of CTC + BiLSTM line recognisers on Nastaliq (ligature stacking, diacritics,
    resolution, right-to-left segmentation) and published mitigations.
f6. Licence status per candidate dataset, and which are safe for a permissive OS tier.
f7. Page-to-line tooling at scale for Nastaliq (layout analysis, line segmentation, deskew).
f8. Existing Urdu OCR products and their published accuracy, for positioning.

## Falsifiers
- If no public Urdu line dataset exceeds ~20k lines, the 'unlimited data' premise is false and the
  answer must be a recipe/pretraining answer, not a data-volume answer.
- If a published system reports <15 % CER on a modern Urdu newspaper benchmark, then our 20-37 % band
  is a recipe gap, not a data gap.
- If every large Urdu dataset forbids commercial use, the Pro tier cannot use it either without a
  licence, which changes the positioning.

## Out of scope
Paid labelling, synthetic render pipelines, and VLM zero-shot (both already measured and rejected).
