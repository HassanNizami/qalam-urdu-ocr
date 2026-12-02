# Open questions (need the user, only when a consultant says so)

## 2026-12-02 - a human-transcribed gold set for ALTO print

**Question:** do you have (or can you get) a human reader to transcribe 50-100 ALTO lines?

Why it blocks a *publishable* number, not the work: the ALTO labels are OCR-derived and carry word-level errors
(e.g. pixels read 'التفات نفرمائے اور بند نوازش فرمائے' while the stored label says 'اتفات نفرماے اور مددندے معہذا').
So the 37.17 % print CER is an UPPER BOUND on the model's real error, the same way the newspaper 33.5 % fell to 17.1 %
once it was measured against hand transcripts.

Machine readers were tried and rejected as gold: a 6-line attempt on the 1891 lithograph was abandoned because the
reading was not reliable enough, and presenting it as gold would manufacture false evidence. A strong vision model with
two independent readers is being trialled instead, and its inter-reader disagreement will be reported next to the number.

**What I am doing meanwhile:** every published figure is labelled either 'against OCR-derived corpus labels (upper bound)'
or 'against independent transcripts'. The OS tier's marketing line does not change; the Pro tier quotes no provenance.

## Not a question, a standing note

GPU quota is 30 h/week and resets 2026-12-05. Two kernels are queued (zero-shot Qwen3.5-2B, w64-ft2). Nothing is blocked on you.

## 2026-12-03 - written permission to use Rekhta / Panjab Digital Library holdings

**Question:** do you want to send a commercial/derivative-use request to Rekhta and the Panjab Digital Library, in your name?

Both sites' terms invite exactly this: Rekhta forbids commercial use 'unless you obtain Rekhta's prior written approval'; PDL requires
custodian permission for 'Commercial or derivative use' and says it cannot grant it itself. Everything else in the Urdu digital-library
landscape is non-commercial (urdusoftbooks CC BY-NC; the LREC 2026 Diachronic Urdu corpus CC BY-NC-SA; HathiTrust forbids bulk access),
so a written grant is the only route to holdings beyond archive.org.

I cannot send it - it needs your name, a reply address and your signature on the claim. The request is one paragraph: who we are, what we would
use (line-image training data for an Urdu OCR model), that we would not redistribute their scans, and what attribution they want.

**Meanwhile:** nothing is blocked. Harvest at 188 of 260 archive.org PD items; labelling continues with our own readers.
