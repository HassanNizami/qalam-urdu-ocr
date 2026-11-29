"""Benchmark owned checkpoints for the launch post: CER, latency, throughput and cost per 1,000 pages.

Decodes with the same path as kaggle/owned_eval.py (decode_block, stitch_lines, score_block), so
CER here matches owned-829.json. Timing covers image load, layout, line decode and stitching;
scoring is not timed. When there is more than one page, the first page is decoded once untimed
as a warm-up.

Derived numbers (per page, mean over timed pages):
  s/page          mean wall seconds per page
  s/line          total seconds / total lines
  pages/hour      3600 / s/page
  $/1,000 pages   s/page * 1000 / 3600 * --dollars-per-hour

Usage (repo src/ on PYTHONPATH):
  python kaggle/bench.py --checkpoint data/kaggle-push/owned-out2/hrnet_best.pt \
      --images data/eval/unb-829/references.jsonl --limit 5 --out data/kaggle-push/bench-5.json
  python kaggle/bench.py --checkpoint A.pt --compare B.pt --images pages/ --device cuda
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from qalam_ocr.bench.stitch import stitch_lines

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
DEFAULT_DOLLARS_PER_HOUR = 0.35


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


oe = _sibling("owned_eval")


@dataclass(frozen=True)
class Page:
    uid: str
    path: Path
    reference: str | None


# ---- pure arithmetic (no model, no I/O) -------------------------------------

def seconds_per_line(total_seconds: float, total_lines: int) -> float | None:
    return total_seconds / total_lines if total_lines else None


def pages_per_hour(seconds_per_page: float) -> float:
    if seconds_per_page <= 0:
        raise ValueError("seconds_per_page must be positive")
    return 3600.0 / seconds_per_page


def dollars_per_1000_pages(seconds_per_page: float, dollars_per_hour: float) -> float:
    """Cost of 1,000 pages at a flat hourly rate: 1000 * s/page seconds = that many hours."""
    return seconds_per_page * 1000.0 / 3600.0 * dollars_per_hour


def summarise(checkpoint: Path, device: torch.device, dollars_per_hour: float,
              seconds: Sequence[float], lines: Sequence[int],
              scores: Sequence[dict[str, float]]) -> dict[str, Any]:
    """Build the result dict from per-page timings, line counts and optional reference scores."""
    if not seconds:
        raise ValueError("no timed pages")
    total_seconds = sum(seconds)
    total_lines = sum(lines)
    s_page = total_seconds / len(seconds)
    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "pages": len(seconds),
        "lines": total_lines,
        "lines_per_page": total_lines / len(seconds),
        "total_seconds": total_seconds,
        "s_per_page": s_page,
        "s_per_line": seconds_per_line(total_seconds, total_lines),
        "pages_per_hour": pages_per_hour(s_page),
        "dollars_per_hour": dollars_per_hour,
        "dollars_per_1000_pages": dollars_per_1000_pages(s_page, dollars_per_hour),
        "scored_pages": len(scores),
        "macro_cer": None,
        "macro_wer": None,
        "len_ratio": None,
    }
    if scores:
        summary["macro_cer"] = 100 * sum(s["cer"] for s in scores) / len(scores)
        summary["macro_wer"] = 100 * sum(s["wer"] for s in scores) / len(scores)
        summary["len_ratio"] = sum(s["len_ratio"] for s in scores) / len(scores)
    return summary


# ---- I/O ----------------------------------------------------------------------

def load_pages(source: Path, limit: int) -> list[Page]:
    """A directory of images, or a jsonl with {image, reference?, uid?} (image relative to it)."""
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        pages = [Page(p.stem, p, None) for p in paths]
    else:
        pages = []
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row.get("uid") or Path(row["image"]).stem)
            pages.append(Page(uid, source.parent / row["image"], row.get("reference")))
    if limit:
        pages = pages[:limit]
    if not pages:
        raise SystemExit(f"no pages found in {source}")
    return pages


def decode_page(page: Page, model: torch.nn.Module, charset: list[str],
                device: torch.device, batch: int) -> tuple[list[str], str]:
    with Image.open(page.path) as handle:
        image = handle.convert("RGB")
    lines = oe.decode_block(image, model, charset, device, batch)
    return lines, stitch_lines(lines)


def bench_checkpoint(checkpoint: Path, source: Path, pages: list[Page], device: torch.device,
                     batch: int, dollars_per_hour: float) -> dict[str, Any]:
    model, charset = oe.load_model(checkpoint, device)
    if len(pages) > 1:
        decode_page(pages[0], model, charset, device, batch)  # warm-up, untimed

    seconds: list[float] = []
    lines: list[int] = []
    scores: list[dict[str, float]] = []
    for page in pages:
        t0 = time.perf_counter()
        page_lines, text = decode_page(page, model, charset, device, batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - t0)
        lines.append(len(page_lines))
        if page.reference is not None:
            scores.append(oe.score_block(page.reference, text))
    summary = summarise(checkpoint, device, dollars_per_hour, seconds, lines, scores)
    summary["images"] = str(source)
    del model
    return summary


# ---- reporting ----------------------------------------------------------------

def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def format_table(runs: Sequence[dict[str, Any]]) -> str:
    header = (f"{'checkpoint':<28} {'dev':<5} {'pages':>5} {'lines/pg':>8} {'s/line':>7} "
              f"{'s/page':>7} {'pages/h':>8} {'$/1k pg':>8} {'CER%':>7} {'WER%':>7} {'len':>6}")
    rows = [header, "-" * len(header)]
    for run in runs:
        rows.append(
            f"{Path(run['checkpoint']).name[:28]:<28} {run['device'][:5]:<5} {run['pages']:>5} "
            f"{run['lines_per_page']:>8.1f} {_fmt(run['s_per_line'], '.3f'):>7} "
            f"{run['s_per_page']:>7.2f} {run['pages_per_hour']:>8.1f} "
            f"{run['dollars_per_1000_pages']:>8.2f} {_fmt(run['macro_cer'], '.2f'):>7} "
            f"{_fmt(run['macro_wer'], '.2f'):>7} {_fmt(run['len_ratio'], '.3f'):>6}")
    rows.append(f"$/hour = {runs[0]['dollars_per_hour']}; timing = image load + layout + decode "
                "+ stitch (scoring excluded)")
    return "\n".join(rows)


def compare_ratios(base: dict[str, Any], other: dict[str, Any]) -> dict[str, float | None]:
    """Ratios of the second checkpoint to the first (B/A). Speed ratio < 1 means B is faster."""
    cer = None
    if base["macro_cer"] and other["macro_cer"] is not None:
        cer = other["macro_cer"] / base["macro_cer"]
    return {"cer_ratio_B_over_A": cer,
            "s_per_page_ratio_B_over_A": other["s_per_page"] / base["s_per_page"]}


# ---- CLI ----------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="owned checkpoint: {model, charset, step, val_cer}")
    parser.add_argument("--compare", type=Path, default=None,
                        help="second checkpoint, run on the same pages; prints B/A ratios")
    parser.add_argument("--images", type=Path,
                        default=Path("data/eval/unb-829/references.jsonl"),
                        help="directory of images, or a jsonl with image and optional reference")
    parser.add_argument("--limit", type=int, default=0, help="first N pages; 0 = all")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--batch", type=int, default=16, help="lines per forward pass")
    parser.add_argument("--dollars-per-hour", type=float, default=DEFAULT_DOLLARS_PER_HOUR,
                        help="machine rate used for $/1,000 pages")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the result JSON here (summary, or runs+ratios with --compare)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dollars_per_hour <= 0:
        raise SystemExit("--dollars-per-hour must be positive")
    device = oe.op.resolve_device(args.device)
    pages = load_pages(args.images, args.limit)

    runs = [bench_checkpoint(args.checkpoint, args.images, pages, device, args.batch,
                             args.dollars_per_hour)]
    ratios = None
    if args.compare is not None:
        other = bench_checkpoint(args.compare, args.images, pages, device, args.batch,
                                 args.dollars_per_hour)
        runs.append(other)
        ratios = compare_ratios(runs[0], other)

    print(format_table(runs))
    if ratios is not None:
        cer = ratios["cer_ratio_B_over_A"]
        print(f"B/A: CER ratio {_fmt(cer, '.3f')}, s/page ratio "
              f"{ratios['s_per_page_ratio_B_over_A']:.3f} (A=--checkpoint, B=--compare)")

    if args.out is not None:
        payload: dict[str, Any] = runs[0] if ratios is None else {"runs": runs, "ratios": ratios}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
