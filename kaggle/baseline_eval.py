"""Permissive OCR baselines (EasyOCR, Tesseract) on UTRSet-Real validation lines, CPU only.

Answers "what does a permissive, off-the-shelf reader score on our own real lines?" so the
documents-SOTA target is measured, not assumed. Each line: read the image, run the engine,
normalise hypothesis and reference with JIWER_COMPAT (the published-number protocol), then
character and word edit distance via qalam_ocr.metrics.edit_distance. Summary = macro
averages over lines (mean of per-line rates), plus seconds/line and the first 3 pairs.

Usage:
  .venv/bin/python kaggle/baseline_eval.py --engine easyocr \
      --limit 200 --jsonl data/train-lines/utrset-dev.jsonl \
      --out data/kaggle-push/baseline_easyocr.json

Tesseract needs the `tesseract` binary plus the `urd` traineddata; if either is missing the
script exits 2 with the reason and writes nothing.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from qalam_ocr.metrics import edit_distance
from qalam_ocr.normalization import JIWER_COMPAT, normalize


def _fail(message: str) -> None:
    print(f"baseline_eval: {message}", file=sys.stderr)
    sys.exit(2)


def _rate(ref: list, hyp: list) -> float:
    """Edit distance over reference length; an empty reference is right only if hyp is empty."""
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def load_rgb_array(path: str | Path):
    """Decode any PIL-readable image (palette, 1-bit, RGBA, ...) to an HxWx3 uint8 array.

    EasyOCR's paragraph grouping crashes OpenCV on some inputs when given a path, so the
    engine always receives a clean RGB array.
    """
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _load_easyocr(threads: int, paragraph: bool = False):
    import easyocr
    import torch

    # Default torch thread count (all cores) thrashed here: ~70 s/line with 167 min of sys
    # time, versus ~8 s/line capped at 4 threads.
    torch.set_num_threads(threads)
    reader = easyocr.Reader(["ur"], gpu=False, verbose=False)

    def run(path: str) -> str:
        return " ".join(reader.readtext(load_rgb_array(path), detail=0, paragraph=paragraph))

    return run


def _load_tesseract():
    if shutil.which("tesseract") is None:
        _fail("tesseract binary not found on PATH; install it plus the urd traineddata")
    import pytesseract
    from PIL import Image

    langs = pytesseract.get_languages(config="")
    if "urd" not in langs:
        _fail(f"tesseract has no 'urd' traineddata (available: {', '.join(langs)})")

    def run(path: str) -> str:
        return pytesseract.image_to_string(Image.open(path), lang="urd", config="--psm 7")

    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--engine", required=True, choices=["easyocr", "tesseract"])
    parser.add_argument("--limit", type=int, default=0, help="first N rows; 0 = all")
    parser.add_argument("--threads", type=int, default=4, help="torch threads (EasyOCR)")
    parser.add_argument("--easyocr-paragraph", action="store_true",
                        help="EasyOCR paragraph grouping (off: it can crash OpenCV)")
    parser.add_argument("--jsonl", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    with args.jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    if not rows:
        _fail(f"no rows in {args.jsonl}")

    load_start = time.perf_counter()
    run = (_load_easyocr(args.threads, args.easyocr_paragraph) if args.engine == "easyocr"
           else _load_tesseract())
    load_seconds = time.perf_counter() - load_start

    cers: list[float] = []
    wers: list[float] = []
    pairs: list[dict] = []
    infer_seconds = 0.0
    for i, row in enumerate(rows, start=1):
        start = time.perf_counter()
        raw_hyp = run(row["image"])
        infer_seconds += time.perf_counter() - start

        ref = normalize(row["text"], JIWER_COMPAT)
        hyp = normalize(raw_hyp, JIWER_COMPAT)
        cers.append(_rate(list(ref), list(hyp)))
        wers.append(_rate(ref.split(), hyp.split()))
        if len(pairs) < 3:
            pairs.append({"hypothesis": hyp, "reference": ref})
        if i % 25 == 0:
            print(f"[{args.engine}] {i}/{len(rows)}", file=sys.stderr, flush=True)

    n = len(rows)
    summary = {
        "engine": args.engine,
        "jsonl": str(args.jsonl),
        "normalisation": JIWER_COMPAT.name,
        "n": n,
        "macro_cer": sum(cers) / n,
        "macro_wer": sum(wers) / n,
        "seconds_per_line": infer_seconds / n,
        "load_seconds": load_seconds,
        "first_pairs": pairs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
