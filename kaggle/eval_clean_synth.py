#!/usr/bin/env python3
"""Evaluate an owned clean-room checkpoint on the clean OFL synthetic line set.

Reads the deterministic parquet produced by kaggle/make_clean_synth.py, uses the
checkpoint's saved img_h/img_w metadata (falling back to 32/160), and reports
corpus CER, exact rows, and per-font CER. Internal synthetic evidence only:
never a locked test or certification score.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image


def _load_pretrain():
    script = Path(__file__).resolve().parents[1] / "kaggle" / "owned_pretrain.py"
    spec = importlib.util.spec_from_file_location("owned_pretrain", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgW", type=int, default=0, help="override checkpoint img_w (0 = metadata)")
    parser.add_argument("--imgH", dest="imgH", type=int, default=0,
                        help="override checkpoint img_h (0 = metadata)")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from qalam_ocr.engine.hrnet_ctc import decode_greedy
    from qalam_ocr.engine.owned_recogniser import (
        line_input_width,
        load_owned_checkpoint,
        preprocess_line,
    )

    module = _load_pretrain()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, charset = load_owned_checkpoint(args.checkpoint, device)
    img_h = args.imgH or int(getattr(model, "img_h", module.IMG_H))
    meta_w = int(getattr(model, "img_w", 0))
    img_w = args.imgW or (meta_w if meta_w > 0 else 160)
    max_w = max(800, img_w)
    if max_w % 32:
        max_w = ((max_w // 32) + 1) * 32

    import pyarrow.parquet as pq

    table = pq.ParquetFile(args.data).read(columns=["image", "text", "FontWebName"])
    images = table.column("image").to_pylist()
    texts = table.column("text").to_pylist()
    fonts = table.column("FontWebName").to_pylist()
    pending: list[tuple[Image.Image, str, str]] = []
    for image, text, font in zip(images, texts, fonts, strict=True):
        with Image.open(io.BytesIO(image["bytes"])) as pil:
            pending.append((pil.convert("L"), str(text).strip(), str(font)))

    rows: list[tuple[torch.Tensor, str, str]] = []
    batch_widths: list[int] = []
    for start in range(0, len(pending), 16):
        chunk = pending[start:start + 16]
        batch_width = max(
            line_input_width(pil, img_h=img_h, min_w=img_w, max_w=max_w)
            for pil, _, _ in chunk
        )
        batch_widths.append(batch_width)
        for pil, text, font in chunk:
            rows.append((preprocess_line(pil, batch_width, img_h=img_h), text, font))
    if not rows:
        raise SystemExit("no usable rows in dataset")

    hyps: list[str] = []
    for start in range(0, len(rows), 16):
        batch = torch.stack([row[0] for row in rows[start:start + 16]]).to(device)
        with torch.inference_mode():
            logits = model(batch).float().cpu()
        hyps.extend(decode_greedy(logits, charset))

    total_edits = 0
    total_chars = 0
    line_cers: list[float] = []
    exact = 0
    per_font_edits: dict[str, int] = defaultdict(int)
    per_font_chars: dict[str, int] = defaultdict(int)
    per_font_exact: dict[str, int] = defaultdict(int)
    per_font_rows: dict[str, int] = defaultdict(int)
    samples: list[dict[str, str]] = []
    for (_, ref, font), hyp in zip(rows, hyps, strict=True):
        distance = levenshtein(ref, hyp)
        total_edits += distance
        total_chars += len(ref)
        line_cers.append(distance / max(1, len(ref)))
        per_font_edits[font] += distance
        per_font_chars[font] += len(ref)
        per_font_rows[font] += 1
        if ref == hyp:
            exact += 1
            per_font_exact[font] += 1
        if len(samples) < args.samples:
            samples.append({"font": font, "reference": ref, "hypothesis": hyp})
    summary = {
        "schema": "qalam.clean-synth-eval/v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256_file(args.checkpoint),
        "data": str(args.data),
        "data_sha256": _sha256_file(args.data),
        "imgW": img_w,
        "imgH": img_h,
        "adaptive_width": True,
        "max_w": max_w,
        "batch_widths": sorted(set(batch_widths)),
        "max_batch_width": max(batch_widths),
        "rows": len(rows),
        "skipped_rows": 0,
        "total_edits": total_edits,
        "total_reference_chars": total_chars,
        "exact_rows": exact,
        "corpus_cer": total_edits / max(1, total_chars),
        "mean_line_cer": sum(line_cers) / max(1, len(line_cers)),
        "per_font": {
            font: {
                "rows": per_font_rows[font],
                "edits": per_font_edits[font],
                "reference_chars": per_font_chars[font],
                "exact_rows": per_font_exact[font],
                "corpus_cer": per_font_edits[font] / max(1, per_font_chars[font]),
            }
            for font in sorted(per_font_rows)
        },
        "samples": samples,
        "device": str(device),
        "eval_seconds": round(time.time() - started, 2),
        "locked_test_access": False,
        "certification_claim": False,
        "note": "clean OFL synthetic lines generated locally; internal evidence only",
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", flush=True)
    print(json.dumps({k: summary[k] for k in (
        "corpus_cer", "mean_line_cer", "exact_rows", "rows", "per_font")},
        ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
