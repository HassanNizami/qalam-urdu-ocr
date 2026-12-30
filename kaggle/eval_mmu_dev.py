"""Evaluate an owned HRNet+BiLSTM+CTC checkpoint on MMU-OCR-21 internal-dev rows.

Selects the same held-out slice as kaggle/owned_pretrain.py: zero-based stream
index % val_stride == 0, then every val_skip-th held-out row, up to val_size
rows. The MMU train parquet has no locked test split read here; this is an
internal-dev measurement only.

Reports corpus CER (sum Levenshtein edits / sum reference characters) overall
and per FontWebName, mean per-line CER, and sample predictions. Uses the same
preprocess and greedy CTC decode as training.

Usage:
  PYTHONPATH=src python kaggle/eval_mmu_dev.py --checkpoint ckpt.pt \
      --data mmu-train-0000.parquet --imgW 160 --out result.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from qalam_ocr.engine.hrnet_ctc import (
    HrnetCtcRecogniser,
    build_charset,
    charset_extras,
    decode_greedy,
)


def _sibling(name: str) -> Any:
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


op = _sibling("owned_pretrain")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None, help="local MMU train parquet")
    parser.add_argument("--imgW", type=int, default=160, help="padded line width used in training")
    parser.add_argument("--imgH", dest="imgH", type=int, default=op.IMG_H,
                        help="line height used in training (default 32)")
    parser.add_argument("--val-stride", dest="val_stride", type=int, default=op.VAL_STRIDE)
    parser.add_argument("--val-skip", dest="val_skip", type=int, default=1)
    parser.add_argument("--val-size", dest="val_size", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="synthetic in-memory check")
    return parser.parse_args(argv)


def load_rows(path: Path, img_w: int, index: dict[str, int], val_stride: int,
              val_skip: int, val_size: int, img_h: int = op.IMG_H
              ) -> list[tuple[Any, str]]:
    import pyarrow.parquet as pq

    rows: list[tuple[Any, str]] = []
    handle = pq.ParquetFile(path)
    stream_idx = 0
    for batch in handle.iter_batches(batch_size=64, columns=["image", "text", "FontWebName"]):
        images = batch.column("image").to_pylist()
        texts = batch.column("text").to_pylist()
        fonts = batch.column("FontWebName").to_pylist()
        for image, text, font in zip(images, texts, fonts, strict=True):
            idx = stream_idx
            stream_idx += 1
            if idx % val_stride:
                continue
            if (idx // val_stride) % val_skip:
                continue
            sample = op.make_sample(image, text, img_w, index, img_h)
            if sample is None:
                continue
            rows.append((sample, font))
            if len(rows) >= val_size:
                return rows
    return rows


def evaluate(model: torch.nn.Module, rows: list[tuple[Any, str]], charset: list[str],
             device: torch.device, batch: int) -> dict[str, Any]:
    model.eval()
    total_edits = 0
    total_chars = 0
    per_line: list[float] = []
    per_font_edits: dict[str, int] = defaultdict(int)
    per_font_chars: dict[str, int] = defaultdict(int)
    per_font_rows: dict[str, int] = defaultdict(int)
    samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            images = torch.stack([sample.image for sample, _ in chunk]).to(device)
            logits = model(images)
            for hyp, (sample, font) in zip(decode_greedy(logits.float(), charset), chunk,
                                           strict=True):
                edits = op.edit_distance(sample.ref, hyp)
                chars = len(sample.ref)
                total_edits += edits
                total_chars += chars
                per_line.append(edits / max(chars, 1))
                per_font_edits[font] += edits
                per_font_chars[font] += chars
                per_font_rows[font] += 1
                samples.append({
                    "font": font,
                    "reference": sample.ref,
                    "hypothesis": hyp,
                    "cer": edits / max(chars, 1),
                })
    return {
        "rows": len(rows),
        "corpus_cer": total_edits / max(total_chars, 1),
        "mean_line_cer": sum(per_line) / max(len(per_line), 1),
        "total_edits": total_edits,
        "total_reference_chars": total_chars,
        "per_font": {
            font: {
                "rows": per_font_rows[font],
                "corpus_cer": per_font_edits[font] / max(per_font_chars[font], 1),
                "edits": per_font_edits[font],
                "reference_chars": per_font_chars[font],
            }
            for font in sorted(per_font_rows)
        },
        "samples": samples,
    }


def run_smoke() -> int:
    charset = build_charset()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    image = Image.new("L", (128, 32), color=255)
    rows = [(op.make_sample(image, "ا ب", 160, index), "SmokeFont") for _ in range(4)]
    model = HrnetCtcRecogniser(len(charset), pretrained=False).eval()
    result = evaluate(model, rows, charset, torch.device("cpu"), 2)
    assert result["rows"] == 4 and result["total_reference_chars"] == 12
    assert "SmokeFont" in result["per_font"]
    print("eval_mmu_dev smoke PASS", result["corpus_cer"])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke()
    if args.checkpoint is None or args.data is None:
        raise SystemExit("--checkpoint and --data are required unless --smoke")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    charset = list(payload["charset"])
    charset_extras(charset)
    model = HrnetCtcRecogniser(len(charset), pretrained=False,
                               backbone=payload.get("backbone", op.DEFAULT_BACKBONE))
    model.load_state_dict(payload["model"], strict=True)
    model = model.to(device).eval()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    started = time.time()
    rows = load_rows(args.data, args.imgW, index, args.val_stride, args.val_skip,
                     args.val_size, args.imgH)
    loaded = time.time()
    result = evaluate(model, rows, charset, device, args.batch)
    summary = {
        "schema": "qalam.mmu-dev-eval/v1",
        "checkpoint": {
            "path": str(args.checkpoint),
            "sha256": sha256(args.checkpoint),
            "step": int(payload.get("step", -1)),
            "logged_val_cer": payload.get("val_cer"),
            "backbone": payload.get("backbone"),
        },
        "data": {"path": str(args.data), "sha256": sha256(args.data)},
        "slice": {
            "val_stride": args.val_stride,
            "val_skip": args.val_skip,
            "val_size": args.val_size,
            "imgW": args.imgW,
            "imgH": args.imgH,
            "rows": result["rows"],
            "fonts": {font: info["rows"] for font, info in result["per_font"].items()},
        },
        "metric": "corpus_cer_on_mmu_internal_dev",
        "corpus_cer": result["corpus_cer"],
        "mean_line_cer": result["mean_line_cer"],
        "total_edits": result["total_edits"],
        "total_reference_chars": result["total_reference_chars"],
        "per_font": result["per_font"],
        "samples": result["samples"][:args.samples],
        "device": str(device),
        "load_seconds": round(loaded - started, 2),
        "eval_seconds": round(time.time() - loaded, 2),
        "locked_test_access": False,
        "certification_claim": False,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", flush=True)
    print(json.dumps({k: summary[k] for k in (
        "corpus_cer", "mean_line_cer", "per_font", "slice")}, ensure_ascii=False, indent=2),
        flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
