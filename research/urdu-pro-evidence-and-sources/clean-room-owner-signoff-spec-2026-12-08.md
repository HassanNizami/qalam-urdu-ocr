# Clean-room next-phase owner signoff specification — 2026-12-08

**Status:** ANSWERED by explicit owner message on 2026-12-08. Decision record `owner-decision-2026-12-08-r1.json`, SHA256 `1b0acf898dc239d2fb4f091ad09acc7580357237d5b3c8c9bd9e906d203e31aa`. POL-003 local validators are independently CLEAN with 419 focused tests and full verify PASS. No fresh inference/capture, training, locked-test read, real-asset approval, Kaggle action, or model certification has followed.

## Owner decision outcome — controlling addendum

- **A — APPROVE all three comparators for OCR performance comparison only.** `BASE-PRINT-V5-22000`, `BASE-HAND-V2-9600`, and `BASE-NEWS-Q3-6600` may be used only as black-box scoring comparators. This is artifact-scoped, not cohort, serving-configuration, training, initialization, fine-tuning, model-selection, certification, release, or unified-PASS approval. Sources and usage permissions are recorded in revision 2 of `owner-operating-policy-2026-12-07.json`; every gate manifest remains unready until its exact cohort/config is separately frozen.
- **B — APPROVE `print-val-select-3709` for troubleshooting and diagnostic analysis only.** It is not training data, official validation, model-selection evidence, or certification evidence. A new immutable NON-CERTIFYING/NON-REPRODUCTION card and full UID/image/source/config/checkpoint guards remain mandatory.
- **C — Apache-2.0 is selected for Qalam original code only.** Third-party datasets, fonts, and model weights retain their own applicable licences. Restricted Pro/UTRNet descendants are not relicensed, and future clean-room weights remain undecided.
- **D — The request to supply a signed asset-registry digest is REJECTED at this stage because no actual verified signed digest exists.** The six-font registry remains PENDING/UNSIGNED and byte-stable. Its schema-required pending timestamps and package `target_license` field are not font approvals or font relicensing. No font is authorized for training until its individual licence, file hash, and the registry signature are verified. No digest or signature is fabricated.

The sections below are the original pre-decision request retained for audit. Where their pending/proposed language conflicts with this addendum or policy revision 2, the owner decision record and policy revision 2 control. Training remains blocked and locked tests remain NOT AUTHORIZED.

## 1. Required decision A — black-box baseline comparators

The following artifacts are identified but remain `owner_approved:false` in `owner-operating-policy-2026-12-07.json`. Approval means **black-box scoring comparison only**. It prohibits initialization, training, replay, repair, pseudo-labels, distillation, logit capture into clean-room roots, or error-driven harvesting.

| Domain | Proposed comparator ID | Artifact and SHA256 | Remaining limitation |
| --- | --- | --- | --- |
| Print | `BASE-PRINT-V5-22000` | `data/models/qalam-1-print-v5-replay-70m.pt`; `13db19181fd779bb2ac016336d675faeeb9af3b48abb5c38d8e4d9d3376e95c7` | Restricted ancestry and val-select selection coupling; never a clean certification baseline |
| Handwriting | `BASE-HAND-V2-9600` | `data/models/qalam-2-handwriting-v2-70m.pt`; `2a7e39ce60d481c7c7e2984eefdf11c4db65fe2c5be3fddc3de9270207753f0c` | NUST/PUCIT are touched evaluation-only monitors; no training use |
| Newspaper | `BASE-NEWS-Q3-6600` | `data/models/qalam-3-newspaper-70m.pt`; `6ed6f6ea1c7af7cd1ae9173c608a36df67bc1d7c42c27c73bb1cdbe5277edb3b` | No approved clean newspaper cohort or single frozen comparator configuration; unified verdict remains blocked |

Owner may approve each individually. Approval does not assert permissive provenance, commercial rights, certification, or a unified PASS. Each approval record must include `approved_at`, optional `expires_at`, `allowed_use: black_box_scoring_only`, model/config hashes, and owner identity.

## 2. Required decision B — dev/val capture cohort

Only `print-val-select-3709` is proposed for an initial fresh-capture card:

- `val.jsonl` SHA256 `53246446642f789e7b4e356903bfacf3b337291c9bb28d803151d58a53027d2f`;
- `val-eval.jsonl` SHA256 `48e01551ea99611b9c0a0d66b4d582ece04fefe47c015664f57a9eb161955867`;
- exactly 3,709 aligned rows and zero empty references;
- `cohort_role: diagnostic_dev`, K=2, selection-coupled, never certification evidence;
- Z0 historical-reproduction blocker and Z1/Z3/Z4 interpretation kills remain inherited.

The owner must explicitly approve this exact cohort for any fresh inference. UNB, ref400, ref345, NUST, PUCIT, locked tests, and newspaper/handwriting cohorts are not included.

### Capture boundary after approval

1. Kimi writes a separate immutable capture/run-card spec; DeepSeek implements its runner/tests in a disjoint worktree and Kimi reviews the diff.
2. The card is `NON-CERTIFYING`, `NON-REPRODUCTION`, `interpretation_allowed:false`, with 100% UID/image/source/config/checkpoint guards and immutable new outputs.
3. No default restricted-logit capture. Any legacy diagnostic logit capture needs a separate explicit owner approval of the diagnostic need and `legacy_diagnostic_only` quarantine outside clean-room roots.
4. Fresh predictions are diagnostic evidence only, not training/pseudo-label/distillation assets. Historical journals never enter policy-gate comparisons.
5. Any missing/duplicate/misaligned row, decode failure, non-finite output, source drift, or unapproved path makes the run INVALID; no partial PASS.
6. Clean-room templates never hardcode the legacy 260-class charset.

## 3. Required decision C — licence and claim level

Proposed future target for new clean-room code/weights is **Apache-2.0**, subject to owner/legal confirmation. MIT remains an alternative only if explicitly selected by the owner. Until rights clearance:

- use `clean-room-candidate-*`, not OS/open-source/Open Source AI/OSAID or production/SOTA claims;
- do not rename or relicense Pro/UTRNet descendants;
- after clearance, state the exact permissive open-weight licence and attribution/NOTICE obligations; do not imply training-data redistribution rights.

## 4. Required decision D — actual clean-room asset registry

No real training asset is currently approved. A separate versioned registry must enumerate and receive owner signoff for every consumed asset and ancestor:

1. real labeled images/transcripts;
2. synthetic source text and generation chain;
3. exact font files and rendering notices;
4. shaping renderer and tokenizer/charset independent provenance;
5. random initialization or fully audited permissive pretrained ancestry;
6. LM corpora/lexicons;
7. backgrounds/augmentation assets;
8. training/preprocessing code.

Accept only registry-validated `CC0-1.0`, documented `PD-DOCUMENTED`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0` data; `OFL-1.1`/`Apache-2.0` fonts; and `Apache-2.0`/`MIT`/BSD code/artifact licences with all required evidence. NC, ND, ShareAlike, ODbL, unverified scrapes, UTRNet/UTRSet, restricted Pro/w48 ancestry, ALTO-unlicensed, mined-news, and unverified archive-PD are denied/quarantined.

Locked-test exclusion uses source/collection provenance only with zero locked-test reads. Dev/val disjointness uses only approved manifests. Every asset needs current owner approval and mandatory true attestations for no restricted outputs/logits/pseudo-labels/error-driven curation/locked-test reads.

### Concrete font evidence retained; text/data remains unapproved

Six font candidates now have independently verified local SHA256s and retained official OFL/METADATA evidence under `research/urdu-pro-evidence-and-sources/google-fonts-license-evidence-2026-12-08.json` (SHA256 `a130ada671bafb45ea95d48afd25c105e8abd93ac1705d5bf4766f4a4f54cf62`), pinned to `google/fonts` commit `4662aa00aa3cbe69de11428b65ead922c2ab9683`: Noto Nastaliq, Gulzar, Amiri, Scheherazade New, Lateef, and Noto Naskh Arabic. They remain candidates, not owner approvals. Their exact OFL texts, licence hashes, local paths, render-only scope, and notice obligations are retained in that file. `NafeesWeb.ttf` is denied (GPL-2/misidentified Naskh), and no defensible permissive labeled-image training dataset was found. A synthetic-text+font route therefore requires a separately cleared text stratum; fonts alone do not authorize training.

**Training remains blocked even after asset approval until Kimi pre-registers a separate training card** containing registry digest, architecture, initialization, seed, hyperparameters, compute/stop criteria, output paths, and evaluation restrictions.

## 5. Owner response format

```text
A_baselines: approve|reject per BASE-PRINT-V5-22000 / BASE-HAND-V2-9600 / BASE-NEWS-Q3-6600
B_print_val_select_3709_capture: approve|reject
C_target_license: Apache-2.0|MIT|defer
D_asset_registry: no real assets approved yet|attach approved registry digest
Locked tests: remain NOT AUTHORIZED
```

After A/B answers, Kimi may specify the capture card; after D plus a separate training-card signoff, training may be considered. No answer here authorizes locked tests or changes the numeric owner policy.
