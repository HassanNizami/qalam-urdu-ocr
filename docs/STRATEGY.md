# Two-track strategy (2026-11-28)

## Track A — the efficient specialist (shipped)
- 47.3M UTRNet fine-tune + segmentation + CTC beam + character LM.
- 6.76 % CER / 23.79 % WER on UNB 829 (with the disclosed 3-variant selector);
  7.24 / 25.57 checkpoint alone. ~1.9 s/paragraph on one T4, CPU fallback.
- Research-only licence (CC BY-NC-SA 4.0, derived from UTRNet).
- This is the cheap, local, best-in-class-small tier. It is done and released.

## Track B — the powerhouse VLM (planned)

### Why not Qwen3-VL as the base
- Measured here on 50 UNB paragraphs zero-shot: Qwen3-VL-2B 48.25 CER / 88.71 WER;
  Qwen3.5-2B 29.36 / 63.06. Both far behind the 47M CTC pipeline.
- The Nastaliq geometry argument (diagonal cascading baseline, interleaved-MRoPE
  mismatch, thin Nastaliq representation in pretraining data) is plausible and consistent
  with those numbers, but it is a blog-level claim, not something we measured. Treat it as
  a hypothesis that explains the gap, not as proof.
- The 2026 VLM benchmark on Urdu handwriting (arXiv 2611.01635) also finds open VLMs
  behind commercial ones zero-shot.

### Candidate bases (ranked)
1. **PaddleOCR-VL 0.9B** (PaddlePaddle, Apache-2.0). Listed as supporting Urdu under its
   Arabic-script group; document-parsing pretraining rather than generic VLM; fine-tuning
   via ERNIEKit; smallest of the credible options, so cheapest to serve and to train.
2. **Qwen3-VL-2B / 4B / 8B**: strong general OCR, weak zero-shot Nastaliq in our tests;
   only worth it after heavy in-domain SFT.
3. **InternVL / GOT-OCR2 / dots.ocr**: unmeasured here; treat as fallbacks.

### Data (free, usable for research)
- **UNB 829** - test only, never train.
- **UNHD** (Kaggle `drsaadbinahmed/unhd-dataset`) - handwritten Nastaliq, 2,465 line images;
  only relevant if the goal includes handwriting.
- **UTRSet-Real / UTRSynth** - CC BY-NC; the clean printed line corpus we already train on.
- **OpenITI Nastaliq** - used by the UNB paper as the second domain; useful for generalisation.
- **Our synthetic renders** (81k lines, Noto/Gulzar/Nafees fonts) - clean labels, no licensing
  risk beyond the fonts, ideal for teacher-free pretraining.
- **Mined newspaper lines** (24,771, ~22 % label noise) - domain match, noisy labels.
- A 2026 large-scale Urdu OCR benchmark (PMC13264114) is worth checking for extra training data.

### Distillation plan (teacher = frontier VLM, offline)
1. Teacher labels 5-10k mined newspaper paragraphs (never the 829). Cost at Gemini-class
   pricing: roughly $30-100 for 10k paragraphs.
2. Student (PaddleOCR-VL 0.9B or Qwen3-VL-2B) LoRA/ERNIEKit SFT on teacher labels +
   UTRSet + synthetic, matched train/serve resolution.
3. Selection on a hand-corrected held-out split of mined pages; the 829 is scored once.
4. Realistic band: 5-8 % CER on UNB (a student cannot beat its teacher; the teacher is at
   3.2 %). Licence: the teacher's terms restrict training competing models - a legal decision
   that belongs to the owner, not the agent.

### What would make Track B worth it
- Beating 6.76 CER / 23.79 WER on UNB with an owned, Apache-2.0-base model.
- Serving cost must stay sane: 0.9B on one T4 is ~3-6 s/paragraph; a 2B is ~2x that.

## Immediate next steps
1. Evaluate the 2,000-step continuation checkpoint (running).
2. Stand up PaddleOCR-VL 0.9B zero-shot on 50 UNB paragraphs (no fine-tuning) to see whether
   its document pretraining beats Qwen's 29-48 %.
3. If it does, fine-tune on UTRSet + synthetic + filtered mined lines (teacher-free) and
   measure. Distillation only after that baseline exists and only with a teacher key.
