# Z0–Z5 executability and decoder/geometry recon — 2026-12-07

**Status:** read-only recon complete; no diagnostic result, model inference, training, conversion, locked-test read, Kaggle mutation, upload, commit, or publication was performed by either shard. This document integrates the two replacement shards requested by the owner. Quantitative claims below are **worker-reported recon observations**, not parent-verified diagnostic results unless explicitly marked otherwise. The ordered diagnostics must recompute every value they use.

**Scope and release truth:** Print Pro remains quarantined/uncertified; there are zero certified Pro candidates in print, handwriting, or newspapers. UTRSet/UTRNet is CC BY-NC-SA 4.0. UNB, ref400, ref345, NUST, and PUCIT must not tune or certify a candidate. No original ALTO book is a sealed certification test.

## Delegation provenance

| Shard | Scope | Provider/model | Runtime | Result |
| --- | --- | --- | --- | --- |
| A | Z0–Z5 retained-artifact executability, commands, blockers | `deepai-deepseek` / `["deepai","deepseek-v4.1-flash"]` | full-access; `reasoning_effort:"max"` supplied in the app target | completed, 0 Theo |
| B | Decoder/geometry call paths, knobs, missing instrumentation | same | same | completed, 0 Theo |

Task IDs are `qalam-z0z5-recon-a-20261207-r1` and `qalam-z0z5-recon-b-20261207-r1`. Both children reported that their session did not expose the applied reasoning value, so max is verified as **requested in the delegation target**, not independently observable inside the child. Neither child edited a file. Kimi is the sole writer of this integrated artifact, avoiding a same-file concurrent write.

## 1. Reconciled executability summary

Execution order required by the owner is **Z1 → Z4 → Z0 → Z2 → Z3 → Z5**, irrespective of the numeric IDs.

| Test | Executability after recon | Required disposition |
| --- | --- | --- |
| **Z1 — Unicode normalization** | **GO, text-only.** The retained full-SHA Print Pro directory contains `val.jsonl`, `val-eval.jsonl`, and both 3,709-row journals according to shard A. No images or inference are needed. | Pre-register exact raw/EVAL/NFC comparisons and changed-UID rules; recompute all counts. Report absent ZWJ/ZWNJ/tatweel/bidi coverage as a limitation, not a pass. Do not change the scorer or adopt a normalizer from CER. |
| **Z4 — charset/OOV** | **GO for val-select; PARTIAL for train.** Only part of the six-book direct-train source is locally retained. Shard A reports actual OOV and silent filtering; this must be independently recomputed before accepting the kill. | Audit raw targets before vocabulary filtering, raw/EVAL/model-target lengths, affected UIDs, empty targets, and the exact charset. Any silent stripping `>0%`, unexpected blank/unknown mapping, or unexplained empty target kills recognizer-error interpretation and later decoder/geometry claims until the contract is resolved. |
| **Z0 — reproduction/denominators** | **Offline denominator/journal audit GO; exact full-set reproduction BLOCKED pending pixel recovery.** `/tmp/qalam-alto` is absent. Regeneration can cover only locally retained sources and must use decoded-pixel equality, never byte equality. | First audit UID/order/reference/denominator integrity and reproduce metrics from frozen journals. Then regenerate available crops into a new non-retained output and compare decoded pixels. Missing or mismatched pixels, unexplained nondeterminism, UID/denominator drift, missing lines, or config/hash drift kill exact reproduction. Do not silently turn a partial subset into the full val-select denominator. |
| **Z2 — greedy/beam/LM parity** | **Mechanics diagnostic available on an old retained logit dump; Print Pro parity BLOCKED without new frozen logits; +LM BLOCKED by provenance.** The old dump is reported as 182-class/dev, not the 260-class Print Pro val-select configuration. | Any beam-1/greedy mismatch is an implementation bug and stops all decoder claims. Do not widen the beam after a failed parity gate. Do not run LM with untraced/unaudited corpus. A mechanics result on old logits is not a Print Pro result. Pre-register a corpus-micro-delta interval before any future wider-beam comparison. |
| **Z3 — geometry/serving parity** | **Static/tensor geometry audit GO; recognizer-level serving comparison conditional and potentially blocked by missing pixels/model-path mismatch.** Owned Print Pro and MCP UTRNet serving are different checkpoint families. | Compare frozen preprocessing/tensors without inference first. Any flip/order/padding inconsistency, silent wide-line exclusion, or temporal-shape mismatch kills the axis. Every input line stays in the denominator. No geometry gain may be claimed without the required val-select comparison and later independent confirmation. |
| **Z5 — decomposition/oracle crops** | **Offline error decomposition GO after Z0 integrity; human-oracle control BLOCKED.** No retained human page-line polygons/boxes were found. ALTO boxes/labels are not established human gold. | Use a deterministic edit decomposition without changing CER. Report empty outputs, length tails, worst books/clusters, and reading-order/segmentation separately. Never substitute model-detected or unverified ALTO boxes for human-oracle crops. |

## 2. Retained-artifact inventory reported by shard A

Primary directory:

```text
data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/
```

| Artifact | Worker-reported observation |
| --- | --- |
| `val.jsonl` | 3,709 rows, fields `{image,text}`; images are absolute `/tmp/qalam-alto/<book>/<page>_L###.png` paths; SHA256 prefix `53246446642f789e`. |
| `val-eval.jsonl` | 3,709 rows, fields `{uid,image,reference}`, UIDs `r00000`…`r03708`; shard A says image/text rows align exactly with `val.jsonl`; SHA256 prefix `48e01551ea99611b`. |
| `journal-base.jsonl` | 3,709 ordered unique UIDs; 21 empty predictions; zero fallback; retained SHA256 starts `eb794d482fe7`. |
| `journal-pro.jsonl` | 3,709 ordered unique UIDs; 29 empty predictions; zero fallback; retained SHA256 starts `f3c3c00cb986`. |
| `base.json`, `pro-print.json`, `per-book-validation.json`, `retained.json` | Historical reports/config/evidence; raw claims remain superseded by the quarantine and must not be rewritten. |
| `data/alto-src/ur/baseline/` | Shard A found `fasana_ajaib_1864` (22 page pairs), `mha_aab_e_hyaat_1913` (123), and `vqait_e_hind_1864` (28). This is incomplete relative to the 3,709-row converted validation artifact. |
| `data/alto-ref/`, `data/alto-ref-vqait/` | Retained line crops/labels provide partial pixel coverage. Shard A estimates 1,925 val-select lines have matching retained crops; this is not yet a parent-verified UID-level mapping. |
| `data/kaggle-push/logit-dump-out/logits.npz` + `index.json` | Shard A reports 2,288 old 182-class dev logit arrays, not Print Pro 260-class val-select logits. Any use is decoder-mechanics-only. |
| `data/external/utrnet/repo/`, `data/external/utrnet/UTRNet-Large.pth` | UTRNet serving assets exist; environment variables were unset during recon. This is a different model family from Print Pro. |
| `/tmp/qalam-alto` | Absent; original absolute image paths in the validation manifests are dangling. |

### Conflict register — do not collapse disagreements

1. **Shard B incorrectly/incompletely reports that no combined val-select reference artifact exists.** Shard A names the retained full-SHA `val.jsonl` and `val-eval.jsonl` above and their 3,709 rows. Kimi directly confirmed both files, their 3,709 rows, and both 3,709-row journals on 2026-12-07; full SHA256 values are pinned in the implementation run card. Shard B's narrower source search is not grounds to ignore retained evidence.
2. **Shard A's Z4 summary is internally inconsistent.** Its bottom line says `val-eval.jsonl` has “zero silent stripping fragment under EVAL,” while its detailed probe reports 279 OOV characters across about 16 lines and the training code filters unknown characters. Treat the detailed value as an unverified worker probe only; Z4 must recompute raw and filtered lengths and apply the pre-registered kill rule without assuming either phrase.
3. **Shard A discusses ref345 subset membership and example crops.** This is lineage/context only. The owner explicitly prohibits ref345 for tuning or certification; no Z-arm comparison will use it. Pixel/tensor probes should use regenerated val-select crops or synthetic fixtures, not ref345 as an evaluation cohort.
4. **Human-oracle availability is unresolved, not fixable by relabeling ALTO.** Both shards agree that retained ALTO boxes/OCR-derived labels do not satisfy the spec's human-gold requirement. Reconstructing deterministic ALTO crop coordinates would be an ALTO-geometry control, not a human-oracle control.
5. **Exact reproduction is not established by matching historical metrics.** The original images are partly missing, journals omit full config/reference bindings, and shard B identifies resume/geometry identity gaps. Z0 must distinguish offline journal consistency, pixel reproduction, and fresh prediction reproduction.

## 3. Exact command candidates from recon

These commands are a **recon command book**, not evidence that the parent has run them. Outputs must be new files and must never overwrite retained evidence. Actual diagnostic run cards will pin the final command, input hashes, output path, and kill rule before execution. All commands start at the repository root and use `../.venv/bin/python`.

### 3.1 Z0 offline UID/denominator audit (no inference)

```bash
../.venv/bin/python - <<'PY'
import json
root = "data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/"
def load(name):
    with open(root + name, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
val = load("val-eval.jsonl")
uids = [row["uid"] for row in val]
assert len(uids) == len(set(uids)), "duplicate validation UID"
for arm in ("base", "pro"):
    rows = load(f"journal-{arm}.jsonl")
    got = [row["uid"] for row in rows]
    assert got == uids, f"{arm}: order/UID/denominator mismatch"
    assert len(got) == len(set(got)), f"{arm}: duplicate UID"
    print(arm, "rows", len(rows), "empty", sum(not row["text"].strip() for row in rows),
          "fallback", sum(bool(row.get("fallback")) for row in rows))
print("validation", len(uids), "unique", len(set(uids)))
PY
```

Kill on any assertion failure or unexplained difference from the frozen 3,709-row denominator. This checks journals only; it does not reproduce model predictions.

### 3.2 Z0 historical-score reproduction (no inference)

```bash
../.venv/bin/python - <<'PY'
import json, sys
sys.path[:0] = ["src", "kaggle"]
import protocol
root = "data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/"
def load(name):
    with open(root + name, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
val = load("val-eval.jsonl")
refs = [row["reference"] for row in val]
for arm in ("base", "pro"):
    journal = load(f"journal-{arm}.jsonl")
    assert [row["uid"] for row in journal] == [row["uid"] for row in val]
    print(arm, json.dumps(protocol.score(refs, [row["text"] for row in journal]), ensure_ascii=False))
PY
```

The final Z0 runner must also pin and report corpus-micro CER, equal-book micro-CER macro, the legacy per-line diagnostic, WER, empty-output rate, and normalized length-ratio tails using the existing scorer primitives. It must not mix the corpus-micro point estimate with a per-line interval.

### 3.3 Z0 crop regeneration and decoded-pixel comparison

Shard A verified that the converter CLI uses flags, not the stale positional form in `docs/ALTO_SPLIT.md`:

```bash
../.venv/bin/python kaggle/alto_lines.py \
  --repo-root data/alto-src \
  --out logs/z0z5-2026-12-07/alto-regenerated \
  --max-books 9 \
  --max-pages-per-book 120
```

This is a **future Z0 command**, not executed during recon. Kimi's parent review corrected the worker-proposed `3/200` limits to the preserved w48-ft and Print Pro drivers' actual `9/120` limits (`data/kaggle-push/w48-ft/run.py:24-25` and `data/kaggle-push/pro-print-corpus-wide-ipynb/run.py:49-50`); only three source books are locally present, so `--max-books 9` still converts all three. The output directory must be absent/new, and the actual run must record the converter/source hashes and exact book/page coverage. It cannot recreate missing source books/pages.

Decoded-pixel comparison candidate:

```bash
../.venv/bin/python - <<'PY'
from pathlib import Path
from PIL import Image
import numpy as np
regenerated = Path("logs/z0z5-2026-12-07/alto-regenerated")
retained = Path("data/alto-ref-vqait")  # run separately for data/alto-ref
same = different = missing = 0
for old_path in sorted(retained.rglob("*.png")):
    matches = list(regenerated.rglob(old_path.name))
    if len(matches) != 1:
        missing += 1
        continue
    with Image.open(old_path) as old_im, Image.open(matches[0]) as new_im:
        old = np.asarray(old_im.convert("L"))
        new = np.asarray(new_im.convert("L"))
    if old.shape == new.shape and np.array_equal(old, new):
        same += 1
    else:
        different += 1
print("pixel-equal", same, "pixel-different", different, "missing-or-ambiguous", missing)
PY
```

The final Z0 implementation should join by book/page/line UID rather than filename alone and persist per-UID shape/equality results. PNG byte hashes are not an acceptable substitute because metadata/compression can differ while decoded pixels are identical.

### 3.4 Z1 text-only audit (no inference)

Recon supplied this minimal starting point, but the production diagnostic must use a real per-codepoint transition/diff inventory rather than the worker's incomplete `raw.count(c) > out.count(c)` approximation:

```bash
../.venv/bin/python - <<'PY'
import json, unicodedata, sys
sys.path.insert(0, "src")
from qalam_ocr.normalization import EVAL, normalize
root = "data/models/pro-print-corpus-wide-680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a/"
def load(name):
    with open(root + name, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
val = load("val-eval.jsonl")
for arm in ("base", "pro"):
    journal = load(f"journal-{arm}.jsonl")
    assert [row["uid"] for row in journal] == [row["uid"] for row in val]
    for val_row, pred_row in zip(val, journal, strict=True):
        for side, raw in (("reference", val_row["reference"]), ("prediction", pred_row["text"])):
            eval_text = normalize(raw, EVAL)
            nfc_text = unicodedata.normalize("NFC", raw)
            if eval_text != raw or nfc_text != raw:
                print(val_row["uid"], arm, side, "eval_changed", eval_text != raw,
                      "nfc_changed", nfc_text != raw)
PY
```

The actual Z1 artifact must include all exact changed UIDs and per-codepoint counts for yeh/keheh, digits, ZWJ/ZWNJ/tatweel/whitespace/diacritics, heh variants, alef/hamza, teh marbuta, bidi controls, and Urdu punctuation; reconcile raw/EVAL/NFC scorer outcomes; and enforce semantic/order/target-integrity kill rules.

### 3.5 Z2 retained-logit mechanics probe (not Print Pro evidence)

```bash
PYTHONHASHSEED=0 ../.venv/bin/python - <<'PY'
import json, sys
import numpy as np
sys.path.insert(0, "src")
from qalam_ocr.ctc_beam import prefix_beam_search
logits = np.load("data/kaggle-push/logit-dump-out/logits.npz")
with open("data/kaggle-push/logit-dump-out/index.json", encoding="utf-8") as handle:
    index = json.load(handle)
mismatches = 0
for row in index:
    array = logits[f"logits_{row['i']}"]
    ids = array.argmax(axis=-1)
    greedy = []
    previous = -1
    for token in ids:
        token = int(token)
        if token != previous and token != 0:
            greedy.append(token)
        previous = token
    beam, _ = prefix_beam_search(array, blank=0, beam=1, chars=None)
    mismatches += list(beam) != greedy
print("rows", len(index), "beam1_greedy_id_mismatches", mismatches)
PY
```

This probe was not run in recon. Before any actual Z2 use, validate the dump shape/dtype/index/charset binding and use **all** rows, not a truncated sample. It tests old-logit ID mechanics only. Print Pro val-select logits are not retained, and no shipped entry point persists them. The +LM arm remains blocked until its corpus, rights, hash, and val-select overlap audit are complete.

### 3.6 Z3 preprocessing/tensor probe (no inference)

Use synthetic images or recovered val-select crops, never a quarantined cohort:

```bash
PYTHONPATH=src ../.venv/bin/python - <<'PY'
from PIL import Image
from qalam_ocr.predict import prepare_line, round_up_width
from qalam_ocr.engine.owned_recogniser import preprocess_line
# Replace with a recovered val-select path only after Z0 pixel validation.
path = "logs/z0z5-2026-12-07/alto-regenerated/<book>/<page>_L###.png"
with Image.open(path) as image:
    owned = preprocess_line(image, 800)
    serving = prepare_line(image, 800)
print("owned", tuple(owned.shape), "predict", tuple(serving.shape),
      "rounded_imgw", round_up_width(800))
PY
```

The actual Z3 audit must record original/resized/padded dimensions, pixel/tensor equality, interpolation, intensity scale, flip/padding side, temporal width, wide-line disposition, and skips for every tested UID. Static code differences are not measured CER effects.

### 3.7 Fresh-inference command boundary

Shard A proposed `kaggle/owned_eval.py` for fresh reproduction after crop recovery. Fresh inference is part of the owner-authorized zero-training diagnostics, but it must not run until Z1 and Z4 pass their gates and Z0 has a frozen run card with recovered pixel coverage, exact references, checkpoint/config/code hashes, CPU/thread settings, new output paths, and a partial-coverage kill disposition. No command is recorded as executed here.

## 4. Decoder and geometry code-path map from shard B

### 4.1 Call flow

```text
OWNED EVAL — kaggle/owned_eval.py
  _load_script :92 -> owned_pretrain / owned_finetune
  load_model :297 -> torch.load(weights_only=True) -> model_from_payload
  resolve_journal :332 -> checkpoint/mode/decoder-digest-bound filename
  load_journal :347 -> UID-keyed resume; references are re-read, not stored per arm
  line_regions :155 -> detect_layout(line_gap=.08, thr=.15) -> _usable aspect filter
  decode_block/decode_pieces :259/:244 -> crop(pad=4) -> block_width(cap 800, multiple 32)
  fit_line :136 -> over-width width-only squeeze -> op.preprocess
  op.preprocess owned_pretrain:116 -> grayscale -> horizontal flip -> BICUBIC height 32
                   -> x=0 white pad -> /255
  model :255 -> [B,T,C] logits -> decode_logits :231 -> greedy or prefix beam
  journal append :406 -> {uid,text,cer,seconds,lines,fallback}; full config/reference absent

OWNED LINE SERVING — src/qalam_ocr/predict.py
  load_owned_checkpoint (engine/owned_recogniser.py:55)
  prepare_line :89 -> preprocess_line (owned_recogniser.py:31)
       [wide line: width-only pre-squeeze] -> grayscale -> flip -> BICUBIC
       -> x=0 white pad -> /255 -> round_up_width(multiple 32)
  model -> decode_one :135 -> decode_greedy or prefix_beam_search; logits discarded

MCP PAGE SERVING — UTRNet, a different checkpoint family
  mcp_server/server.py:74-79 constructs UtrnetBackend without beam -> greedy
  UtrnetBackend._load :156 -> vendor Model + UrduGlyphs + CTCLabelConverter
  _decode_page :210 -> detect_layout(default .15/.25) -> crop(pad=4)
       -> invalid/aspect>150 regions silently `continue` :213-215
       -> one page-wide block_width(cap 800, multiple 8)
  _prepare :202 -> grayscale -> flip -> BICUBIC shrink -> NormalizePAD replicate
       -> x*0.5-1 intensity
  model :226 -> converter.decode greedy OR prefix beam when directly configured
  generate :241 -> empty lines dropped
  PagePipeline._run_columns :261 -> crop(pad=8) -> LANCZOS minimum-height upscale
       -> backend; OcrBlock retains unscaled region bbox; output normalized EVAL
```

### 4.2 Decoder/token/LM map

| Concern | Actual implementation and Z-hook |
| --- | --- |
| Owned checkpoint | `src/qalam_ocr/engine/owned_recogniser.py:55-73`, `kaggle/owned_eval.py:297-301`; `weights_only=True`, charset equality and backbone checks, eval mode. |
| Owned charset/blank | `src/qalam_ocr/engine/hrnet_ctc.py:28-43`; blank sentinel at ID 0, space at 1, 260 classes reported by worker A. UTRNet converter uses its own 182-class character set and blank 0. |
| Silent target filtering | `kaggle/owned_pretrain.py:136` and the corresponding fine-tune path use `[index[ch] for ch in ref if ch in index]`. Z4 must measure the consequences; do not silently patch scoring or labels in this diagnostic task. |
| Greedy CTC | `hrnet_ctc.decode_greedy:76-93`: argmax, collapse repeated IDs, remove blank 0. Vendor `CTCLabelConverter.decode` has equivalent repeat/blank semantics. |
| Prefix beam | `src/qalam_ocr/ctc_beam.py:48-154`; called by owned eval, `predict.py`, UTRNet eval/backend. Beam 1 is accepted but is not guaranteed greedy-equivalent because of candidate pruning and prefix-transition handling. |
| Candidate pruning | `_MAX_CANDIDATES=15`, `_MIN_TOKEN_LP=ln(1e-3)`, frame pruning in `ctc_beam.py`. Static review indicates potential probability-mass loss and non-parity; Z2 must measure the exact mismatch and stop decoder claims on any mismatch. |
| LM | `src/qalam_ocr/lm.py:52-122`; character order-6 stupid-backoff scores. `ctc_beam` combines acoustic log probabilities with `alpha`/`beta`. Owned eval can disable LM; UTRNet backend beam requires it, while MCP constructs greedy only. |
| LM provenance gate | Existing `data/lm/beam_params.json` and `charlm6*.json` do not establish a completely traced, rights-cleared, val-select-audited corpus. `kaggle/lm_build.py` reportedly leak-filters against UNB, which does not clear val-select. Therefore no +LM run. |
| Logit reuse | No shipped eval/predict entry point persists logits or token IDs. `owned_eval.decode_logits` returns text only. In-process capture is possible but requires a reviewed implementation spec and identical frozen tensors for all decoder arms. |
| Float parity | `predict.py:139` casts beam input to float32; greedy uses model output directly. Any future parity runner must use identical arrays and dtypes for both arms. |
| Historical tests | `tests/test_ctc_beam.py` covers one-hot parity, synthetic cases, and at least one known non-brute-force beam case; `tests/test_owned_eval_segment.py` pins decoder API behavior. These tests are not realistic val-select parity evidence. |

### 4.3 Geometry map

| Path | Resize/interpolation | Padding/intensity | Wide lines / skips |
| --- | --- | --- | --- |
| Owned train narrow (`owned_pretrain.py:116-126`) | `ceil(32*w/h) x 32`, BICUBIC, horizontal flip | white 255 at x=0 after flip; `/255` | preprocessing may return None for excessive aspect, dropping a train/val sample |
| Owned train wide (`owned_finetune.py:78-90`) | two-axis fit to cap with reduced height, BICUBIC | white, x=0, vertical center; `/255` | target/image handling needs a separate data-contract audit |
| Owned eval (`owned_eval.py:129-148`) | over-width width-only squeeze, then common height-32 preprocessing; potentially two resizes | white x=0; cap 800/multiple 32 | `_usable` drops page regions with `w/h>150`; no complete skip ledger |
| Owned predict (`owned_recogniser.py:31-52`, `predict.py:84-91`) | wide-line pre-squeeze, grayscale/flip, `round(32*w/h)`, BICUBIC | white x=0; tensor width rounded to multiple 32; `/255` | shrink rather than skip; non-multiple resolved width can cause shape failure |
| UTRNet backend (`utrnet_backend.py:202-224`) | grayscale/flip, `min(width, ceil(32*w/h))`, BICUBIC | replicate right pad, cap 800/multiple 8, one width per page; `x*0.5-1` | aspect>150 silently omitted; over-cap content shrunk |
| PagePipeline (`pipeline.py:261-307`) | optional LANCZOS minimum-height upscale before backend | crop pad 8 versus owned/backend 4 | bbox metadata remains unscaled; EVAL output normalization adds a text-level confound |

All mapped recognizer paths flip horizontally before trailing/right padding; recon found no unflip. This consistency is static only. CTC temporal geometry differs: owned HRNet uses approximately `ceil(W/4)` (`hrnet_ctc.py:64-69`), while the vendored UTRNet wrapper follows its own downsampling path and uses pad multiple 8. `utrnet_eval.py` chooses width per chunk, whereas serving chooses one width per page, so logits from different batching geometries cannot be assumed interchangeable.

### 4.4 Layout, journals, and scorer integrity

- `preprocess/layout_rtl.py:134-231` detects columns/rows and sorts `(-column, y0)`. `max_regions=400` can truncate, and wide-region filters/empty-filter fallback require explicit skip/failure reporting in Z5.
- Owned eval page/segment layout knobs differ from serving defaults; crop pad and upscaling also differ. Z3/Z5 must not call a combined delta a recognizer-only effect.
- Owned journals use UID for resume but do not store complete references/config. Duplicate appended UIDs are last-wins for resume but can be double-counted by a file-level scorer. Z0 must assert uniqueness before scoring.
- `bench/cli.py` accepts `--no-resume` but shard B reports `_cmd_run` does not forward it. Do not rely on that flag for fresh Z0 reproduction without a code fix and test; use new journal paths instead.
- Existing scorers are not interchangeable: `bench/stitch.block_cer` uses JIWER-compatible block macro; `metrics.evaluate` reports per-line EVAL metrics; `bench/gate` uses collapsed page CER; `owned_pretrain.validate` uses raw corpus-micro. Z0/Z2 must explicitly implement the pre-registered estimands from unchanged edit-distance/normalization primitives and retain per-book counts.
- Empty predictions are preserved in owned journals but dropped by several stitching/serving functions. Denominator audits must occur before those drops.
- `PagePipeline` applies EVAL output normalization by default, unlike raw recognizer journal text. Serving parity comparisons must label this confound.

## 5. Cross-cutting blockers and hazards to carry into run cards

| ID | Blocker/hazard | Consequence |
| --- | --- | --- |
| B1 | `/tmp/qalam-alto` absent and local ALTO source/crop coverage incomplete | Full 3,709-line fresh reproduction cannot be claimed from partial recovery; preserve full denominator and mark missing UIDs explicitly. |
| B2 | Train sources incomplete | Z4 train result is partial unless exact retained train manifests are found and bound; never substitute unaudited Pro-pool rows silently. |
| B3 | No Print Pro val-select logits | Z2 Print Pro parity requires a new reviewed capture path after Z0; old 182-class logits cannot certify or tune it. |
| B4 | LM corpus/rights/overlap unresolved | +LM is prohibited by the pre-registered spec. |
| B5 | Static beam transition/pruning hazards | Any measured beam-1/greedy mismatch triggers the Z2 kill and prevents wider-beam claims. |
| B6 | Geometry differs across train/eval/predict/MCP | Tensor-level comparisons must isolate one component; no silent geometry adoption or combined-attribution claim. |
| B7 | Wide-line/region skips are not comprehensively logged | A missing prediction is failure, not exclusion; Z3/Z5 need explicit per-UID disposition. |
| B8 | Journal identity omits geometry and complete config/reference bindings | Use new outputs and a frozen run card; never resume an ambiguous historical journal. |
| B9 | No human page-line boxes | Z5 human-oracle control remains blocked; ALTO/model boxes are not a substitute. |
| B10 | Multiple normalization and CER estimands | Pin normalization/source hashes and each estimand; never borrow a line-macro interval for corpus-micro. |
| B11 | Stale positional ALTO conversion documentation | Use the verified argparse flags above and record actual CLI help/source before Z0. |
| B12 | Worker disagreement over artifact discovery | Parent verification and persisted per-run inputs are mandatory; no model assertion substitutes for checks. |

## 6. Required pre-registration before each comparison

1. **Z1:** freeze val/journal/source hashes; define raw→EVAL and raw→NFC transitions, changed-UID inventory, raw/normalized scorer reconciliation, semantic/order/target-integrity checks. Kill on semantic loss, bidi/order change, target/reference mismatch introduced by normalization, or irreconcilable apparent improvement.
2. **Z4:** freeze the 260-character charset and raw targets; define raw/EVAL/model-target lengths, OOV codepoints/UIDs, blank/unknown mapping and empty-target reasons for val plus every traceable train source. Kill on any silent stripping or unexpected mapping/empty target.
3. **Z0:** freeze checkpoints/config/code/normalization, input UID/reference order, recovered-pixel map, new output paths, CPU/thread/dtype settings and exact fresh-inference command. Kill on nondeterminism, denominator/reference mismatch, missing/duplicate output, pixel mismatch without explanation, or config/hash drift.
4. **Z2:** freeze identical logits and preprocessing hashes; require 100% beam-1/greedy ID/text parity before wider beam. Kill all decoder claims on mismatch. For any future eligible wider-beam arm, pre-register paired corpus-micro delta and its matching interval; kill on regression/inconclusive interval. No untraced LM.
5. **Z3:** freeze input pixels and compare preprocessing tensors/geometry before recognizer comparisons. Kill on flip/order/pad inconsistency, temporal mismatch, or any silent skip. Do not adopt a change without val-select corpus-micro improvement and no new skips/catastrophic tails.
6. **Z5:** freeze deterministic substitution/deletion/insertion decomposition and cluster/book ordering after Z0 integrity passes. Keep page layout and recognizer-only effects separate. The human-oracle arm is blocked unless genuine human boxes and gold are supplied; model/ALTO-derived boxes cannot unlock it.

## 7. Recon completion statement

The requested replacement shards are complete and persisted here. They establish an executable text-only Z1, a val-select Z4 with a likely pre-registered kill to verify, an offline Z0 journal audit plus partial pixel-recovery path, and static Z2/Z3/Z5 instrumentation maps. They do **not** establish exact Print Pro reproduction, decoder improvement, geometry improvement, human-oracle attribution, model certification, or release eligibility. The next action is the Neon pre-change plan and Kimi implementation specification for the ordered diagnostic runners/artifacts; no training or locked-test read is authorized.
