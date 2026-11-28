"""Score the owned HRNet+BiLSTM+CTC recogniser on the 829 UNB newspaper blocks.

Protocol follows kaggle/utrnet_eval.py: per block, layout_rtl.detect_layout finds text lines,
each line is cropped, mirrored, converted to L, resized to height 32 keeping its aspect, and
padded to one width per block (the widest line's true aspect, capped at 800, never squeezed
unless a line exceeds the cap). Lines are decoded greedily, joined with newlines, and scored
against the human transcript with block_cer (JIWER_COMPAT, the protocol behind every other
number here) and word_error_rate (JIWER_COMPAT).

Outputs:
  --out                       summary JSON: macro_cer and macro_wer (percent), len_ratio
                              (macro mean of hyp/ref length), blocks, s_per_block.
  journal-829-owned.jsonl     one {"uid", "text", "cer", "seconds"} line per block, written
                              beside --out. Rerunning skips uids already in the journal.

Usage (repo src/ on PYTHONPATH):
  python kaggle/owned_eval.py --checkpoint owned_finetune.pt --out logs/eval/owned-829.json
Smoke test (8 random lines, 3 fake blocks; no data, no files written):
  python kaggle/owned_eval.py --smoke
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from qalam_ocr.bench.stitch import block_cer, stitch_lines
from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset, decode_greedy
from qalam_ocr.metrics import word_error_rate
from qalam_ocr.normalization import JIWER_COMPAT
from qalam_ocr.preprocess.layout_rtl import crop, detect_layout

LINE_GAP_RATIO = 0.08
LINE_THRESHOLD_RATIO = 0.15
MAX_ASPECT = 150          # wider boxes are rule lines, not text
CROP_PAD = 4
BLOCK_CAP = 800           # widest padded line per block, as in utrnet_eval.block_width
PAD_MULTIPLE = 32         # HRNet downsamples by 32; widths must divide evenly
JOURNAL_NAME = "journal-829-owned.jsonl"
DEFAULT_REFERENCES = Path("data/eval/unb-829/references.jsonl")
SMOKE_TEXTS = ("ہمارے دفاتر اور حجرے", "عوام کیلئے ہر وقت کھلے", "پشاور این این آئی")
SMOKE_BLOCK_SIZES = (3, 3, 2)


def _sibling(name: str) -> Any:
    """Load a kaggle/ sibling script by path (kaggle/ is not a package)."""
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look the module up by name
        spec.loader.exec_module(module)
    return module


op = _sibling("owned_pretrain")
ft = _sibling("owned_finetune")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="owned checkpoint: {model, charset, step, val_cer}")
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES,
                        help="UNB references.jsonl with uid, image and reference")
    parser.add_argument("--limit", type=int, default=0, help="first N blocks; 0 = all")
    parser.add_argument("--batch", type=int, default=16, help="lines per forward pass")
    parser.add_argument("--out", type=Path, default=Path("logs/eval/owned-829.json"),
                        help="summary JSON path; the journal is written beside it")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--smoke", action="store_true",
                        help="8 random lines, 3 fake references, one decode and score")
    return parser.parse_args(argv)


def block_width(pieces: Sequence[Image.Image]) -> int:
    """One pad width for the whole block: the widest line's true aspect (copied from utrnet_eval)."""
    widest = max(math.ceil(op.IMG_H * p.width / max(1, p.height)) for p in pieces)
    widest = min(widest, BLOCK_CAP)
    return max(PAD_MULTIPLE, math.ceil(widest / PAD_MULTIPLE) * PAD_MULTIPLE)


def fit_line(piece: Image.Image, width: int) -> torch.Tensor:
    """Mirror, L, height IMG_H keeping aspect, padded to width.

    A line wider than the block width is shrunk to fit first (as utrnet_eval.prepare_at does),
    so the padded tensor is never dropped.
    """
    w, h = piece.size
    if round(op.IMG_H * w / max(1, h)) > width:
        piece = piece.resize((max(1, int(width * h / op.IMG_H)), h), Image.Resampling.BICUBIC)
    tensor = op.preprocess(piece, width)
    if tensor is None:
        raise RuntimeError("line still wider than its block width after fitting")
    return tensor


def decode_block(page: Image.Image, model: torch.nn.Module, charset: list[str],
                 device: torch.device, batch: int) -> list[str]:
    layout = detect_layout(page, line_gap_ratio=LINE_GAP_RATIO,
                           line_threshold_ratio=LINE_THRESHOLD_RATIO)
    pieces = [crop(page, region, pad=CROP_PAD) for region in layout.regions
              if region.height > 0 and region.width / region.height <= MAX_ASPECT]
    if not pieces:
        return []
    width = block_width(pieces)
    lines: list[str] = []
    with torch.no_grad():
        for start in range(0, len(pieces), batch):
            chunk = pieces[start:start + batch]
            images = torch.stack([fit_line(p, width) for p in chunk]).to(device)
            lines.extend(decode_greedy(model(images), charset))
    return lines


def score_block(reference: str, text: str) -> dict[str, float]:
    score = block_cer(reference, [text])
    return {"cer": score["cer"], "wer": word_error_rate(reference, text, config=JIWER_COMPAT),
            "len_ratio": score["len_ratio"]}


def load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model, charset = ft.model_from_payload(payload, device)
    model.eval()
    return model, charset


def load_journal(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["uid"]] = record
    return done


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required (or pass --smoke)")
    device = op.resolve_device(args.device)
    model, charset = load_model(args.checkpoint, device)
    root = args.references.parent
    rows = [json.loads(line) for line in
            args.references.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    journal = args.out.with_name(JOURNAL_NAME)
    done = load_journal(journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    print(f"blocks={len(rows)} resumed={sum(r['uid'] in done for r in rows)} device={device}",
          flush=True)

    scores: list[dict[str, float]] = []
    started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        uid = row["uid"]
        if uid in done:
            text = done[uid]["text"]
            scores.append(score_block(row["reference"], text))
        else:
            with Image.open(root / row["image"]) as handle:
                page = handle.convert("RGB")
            t0 = time.perf_counter()
            text = stitch_lines(decode_block(page, model, charset, device, args.batch))
            seconds = time.perf_counter() - t0
            score = score_block(row["reference"], text)
            scores.append(score)
            record = {"uid": uid, "text": text, "cer": score["cer"], "seconds": round(seconds, 3)}
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if index % 10 == 0:
            print(f"  {index}/{len(rows)} macro CER {100 * _mean(s['cer'] for s in scores):.2f}%",
                  flush=True)

    elapsed = time.perf_counter() - started
    summary = {
        "checkpoint": str(args.checkpoint),
        "blocks": len(scores),
        "macro_cer": round(100 * _mean(s["cer"] for s in scores), 2),
        "macro_wer": round(100 * _mean(s["wer"] for s in scores), 2),
        "len_ratio": round(_mean(s["len_ratio"] for s in scores), 3),
        "s_per_block": round(elapsed / max(1, len(scores)), 2),
        "journal": str(journal),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def _mean(values: Any) -> float:
    items = list(values)
    return sum(items) / max(1, len(items))


def run_smoke() -> None:
    started = time.perf_counter()
    torch.manual_seed(0)
    device = torch.device("cpu")
    charset = build_charset()
    model = HrnetCtcRecogniser(len(charset), pretrained=False).eval()
    rng = np.random.default_rng(0)
    pieces: list[Image.Image] = []
    for _ in range(sum(SMOKE_BLOCK_SIZES)):
        width = int(rng.integers(60, 181))
        pixels = rng.integers(0, 256, size=(40, width), dtype=np.uint8)
        pieces.append(Image.fromarray(pixels))

    blocks: list[list[Image.Image]] = []
    cursor = 0
    for size in SMOKE_BLOCK_SIZES:
        blocks.append(pieces[cursor:cursor + size])
        cursor += size
    scores: list[dict[str, float]] = []
    for block, reference in zip(blocks, SMOKE_TEXTS, strict=True):
        width = block_width(block)
        with torch.no_grad():
            images = torch.stack([fit_line(p, width) for p in block]).to(device)
            text = stitch_lines(decode_greedy(model(images), charset))
        scores.append(score_block(reference, text))

    cers = [s["cer"] for s in scores]
    wers = [s["wer"] for s in scores]
    lens = [s["len_ratio"] for s in scores]
    for value in (*cers, *wers, *lens):
        if not (math.isfinite(value) and value >= 0):
            raise RuntimeError(f"smoke score is not valid: {value}")
    seconds = time.perf_counter() - started
    print(f"smoke blocks={len(blocks)} lines={len(pieces)} macro_cer={_mean(cers):.4f} "
          f"macro_wer={_mean(wers):.4f} len_ratio={_mean(lens):.3f} seconds={seconds:.2f}",
          flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        run_smoke()
        return 0
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
