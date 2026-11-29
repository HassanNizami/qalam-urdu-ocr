# Credits and licences

This file lists the third-party work this project uses, and the licence that applies to each
artefact. It follows `docs/DATA_LICENCES.md` and `NOTICE`. It is not legal advice.

## Which artefacts are MIT and which are CC BY-NC-SA

- **MIT:** the pipeline code written for this project (`src/`, `tests/`, and the rest of
  `kaggle/` that is not listed below). See [LICENSE](LICENSE).
- **MIT (card-declared only):** the `PuristanLabs1/urdu-ocr-1M` synthetic data, used for pretraining.
  Its dataset card says MIT, but `docs/DATA_LICENCES.md` records the fonts behind the renders and the
  source text as unverified. Treat it as not cleared for commercial use. See the caveat below.
- **CC BY-NC-SA 4.0 (research only, non-commercial, ShareAlike):** the UTRNet code and weights,
  the fine-tuned checkpoint `utrnet-ft-step1000.pt`, `kaggle/utrnet_eval.py`, and
  `kaggle/qalam_utrnet_ft.py`. These are not relicensed here. See [NOTICE](NOTICE).
- **SIL OFL 1.1:** Noto Nastaliq Urdu renders.
- **CC BY 4.0:** NUST-UHWR handwriting data, when used.

## Sources

| Source | Licence | Role in this project |
| --- | --- | --- |
| UTRNet (Rahman, Ghosh, Arora, ICDAR 2023) | CC BY-NC-SA 4.0 | Research recogniser. Code, released weights, and the fine-tuned checkpoint derived from them. |
| Noto Nastaliq Urdu | SIL OFL 1.1 | Licence-clean font for rendered training lines. |
| NUST-UHWR (DOI 10.5281/zenodo.21674269) | CC BY 4.0 | Handwriting line images, when used. |
| PuristanLabs1/urdu-ocr-1M | MIT (dataset card) | Synthetic Nastaliq renders for pretraining. See the caveat below. |
| UTRSet-Real | CC BY-NC (per `docs/DATA_LICENCES.md`); CC BY-NC-SA (per the upstream README and `NOTICE`) | **Evaluation only.** Non-commercial either way. |
| IIIT-Urdu | CC BY 4.0 on the page, testing-only | **Evaluation only**, until the testing-only term is clarified. |
| UNB newspaper benchmark (829 blocks) | No licence declared | **Evaluation only.** Transcripts are not redistributed. |

## Caveats

- **urdu-ocr-1M:** `docs/DATA_LICENCES.md` says the Jameel Noori font and the source text are unverified,
  and the Alvi font is non-commercial. Prefer the Noto renders for anything that might ship commercially.
  The open question is tracked in `docs/RESEARCH_REQUESTS.md` (A2).
- **UTRSet:** the licence string differs between `docs/DATA_LICENCES.md` (CC BY-NC) and `NOTICE`
  (CC BY-NC-SA). Both forbid commercial use.
- **Research checkpoint:** the fine-tuned UTRNet checkpoint is CC BY-NC-SA 4.0 and is not for commercial use.

## Citations

```bibtex
@inproceedings{rahman2023utrnet,
  title     = {UTRNet: High-Resolution Urdu Text Recognition in Printed Documents},
  author    = {Rahman, Abdur and Ghosh, Arjun and Arora, Chetan},
  booktitle = {Document Analysis and Recognition -- ICDAR 2023},
  publisher = {Springer},
  pages     = {305--324},
  year      = {2023},
  doi       = {10.1007/978-3-031-41734-4_19}
}

@misc{arif2026press,
  title        = {From Press to Pixels: Evolving Urdu Text Recognition},
  author       = {Arif, Samee and Farid, Sualeha},
  howpublished = {LREC 2026; arXiv:2505.13943},
  year         = {2026},
  note         = {Benchmark dataset: ULRs/Urdu-Newspaper-Benchmark}
}
```

NUST-UHWR: DOI 10.5281/zenodo.21674269. urdu-ocr-1M: `PuristanLabs1/urdu-ocr-1M` on Hugging Face.
Noto Nastaliq Urdu: SIL Open Font License 1.1.
