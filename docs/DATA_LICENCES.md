# Data and font licences (verified 2026-11-29 by owner research)

## Cleared for commercial training

| source | licence | notes |
|---|---|---|
| **Noto Nastaliq Urdu** (SIL OFL 1.1) | cleared | the only audited font that is safe for commercial rendering; we already hold **27,000 Noto renders** |
| **NUST-UHWR** (Zenodo 10.5281/zenodo.21674269) | **CC BY 4.0** | 10,606 line images, 8,484/1,061/1,061 split (manifests total 10,605) |
| our mined newspaper lines (24,771) | ours | labels repaired for merged words |
| public-domain books (Archive.org `OUT_OF_COPYRIGHT`, e.g. in.ernet.dli.2015.374105) | public domain | scans plus noisy `_djvu.txt`; bootstrap only, needs alignment + QA |

## Evaluation only (not training)

| source | status |
|---|---|
| IIIT-Urdu (1,610 lines) | page says CC BY 4.0 **and** testing-only; treat as eval-only until clarified |
| UTRSet-Real / UTRSynth | CC BY-NC |
| UNB 829 | **no licence declared**; eval only, do not redistribute |

## Not permissive

| source | status |
|---|---|
| urdu-ocr-1M (MIT card) | Jameel Noori font unverified, source text unverified; Alvi is non-commercial. Prefer our Noto renders. |
| Alvi Nastaleeq | non-commercial per embedded notice |
| Jameel Noori Nastaleeq | no verifiable commercial licence |
| ViLanOCR weights | **CC BY-NC-ND 4.0** (code MIT) - not an in-class baseline |
| UTRNet weights/code | CC BY-NC-SA 4.0 |

## Reference numbers to beat (published, converted where noted)

| model | UTRSet-Real | IIIT | UNB (CER/WER) |
|---|---|---|---|
| UTRNet | 7.03 % (implied) | 11.99 % (implied) | 30.6 / 60.2 |
| TrOCR | - | - | **15.9 / 42.2** |
| Kraken | - | - | 22.1 / 55.8 |
| EasyOCR | - | - | 24.6 / 80.2 |
| Tesseract | - | - | 258.0 / 240.1 |
| ViLanOCR (NUST-UHWR) | - | - | 1.10 % (weight licence NC-ND) |

UTRNet's figures are 1 - reported character accuracy, not separately quoted CERs.
