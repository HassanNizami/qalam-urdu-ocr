#!/usr/bin/env python3
"""Generate a new clean multi-font synthetic line train/eval set.

Uses the six cached OFL fonts and the repo renderer, with fresh deterministic
seeds. Training lines are rendered from MMU train-only texts not present in the
dev600 exclusion list; eval lines render the dev600 reference texts in all six
fonts. No existing synthetic evaluation or locked set is read or modified.

Usage:
  PYTHONPATH=src python kaggle/make_clean_synth.py \
      --data data/mmu-train-0000.parquet \
      --excluded-text-file dev600-excluded-texts.txt \
      --out-train /tmp/clean-synth-train.parquet \
      --out-eval /tmp/clean-synth-eval.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from qalam_ocr.data import fonts as font_mod
from qalam_ocr.data import render as render_mod
from qalam_ocr.data.fonts import available_fonts
from qalam_ocr.data.render import RenderError, RenderStyle, render_text


@contextmanager
def _font_cache() -> Iterator[None]:
    """Cache verified font loads for this generator run only.

    The production fonts module keeps its normal integrity checks; the two
    modules that render calls into are restored on exit even on failure.
    """
    original_font = font_mod.load_font
    original_render = render_mod.load_font
    cache: dict[tuple[str, int], object] = {}

    def cached(key: str, size: int):
        cache_key = (key, size)
        if cache_key not in cache:
            cache[cache_key] = original_font(key, size)
        return cache[cache_key]

    font_mod.load_font = cached
    render_mod.load_font = cached
    try:
        yield
    finally:
        font_mod.load_font = original_font
        render_mod.load_font = original_render

FONT_KEYS = ("amiri", "gulzar", "lateef", "noto_naskh", "noto_nastaliq", "scheherazade")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_excluded(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()}


def load_mmu_texts(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path).read(columns=["text"])
    return [str(t).strip() for t in table.column("text").to_pylist()]


def render_clean_line(text: str, font_key: str, *, img_h: int, ink_h: int,
                      max_width: int) -> Image.Image | None:
    """Render one RTL line, crop to ink, scale to ink_h, center on img_h canvas."""
    try:
        item = render_text(text, RenderStyle(
            font_key=font_key, font_size=32, padding=4, margin=0,
            line_spacing=1.0, paper=(255, 255, 255), ink=(0, 0, 0)))
    except RenderError:
        return None
    gray = item.image.convert("L")
    bbox = gray.point(lambda p: 255 if p < 200 else 0).getbbox()
    if bbox is None:
        return None
    crop = gray.crop(bbox)
    if crop.width < 1 or crop.height < 1:
        return None
    ink_w = max(1, round(crop.width * ink_h / crop.height))
    if ink_w + 4 > max_width:
        return None
    resized = crop.resize((ink_w, ink_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (ink_w + 4, img_h), 255)
    canvas.paste(resized, (2, max(0, (img_h - ink_h) // 2)))
    return canvas


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def build_eval(dev_texts: list[str], fonts: Sequence[str], *, count_per_font: int,
               img_h: int, ink_h: int, max_width: int, seed: int
               ) -> tuple[list[dict[str, object]], Counter[str]]:
    rows: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for index, font_key in enumerate(fonts):
        rng = random.Random(seed + index * 1009)
        candidates = list(dict.fromkeys(dev_texts))
        rng.shuffle(candidates)
        made = 0
        for text in candidates:
            if made >= count_per_font:
                break
            image = render_clean_line(text, font_key, img_h=img_h, ink_h=ink_h,
                                      max_width=max_width)
            if image is None:
                continue
            rows.append({"image": _png_bytes(image), "text": text, "FontWebName": font_key})
            counts[font_key] += 1
            made += 1
    return rows, counts


def build_train(pool: list[str], fonts: Sequence[str], *, count: int, img_h: int,
                ink_h: int, max_width: int, seed: int
                ) -> tuple[list[dict[str, object]], Counter[str]]:
    rng = random.Random(seed)
    shuffled = list(dict.fromkeys(pool))
    rng.shuffle(shuffled)
    rows: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    cursor = 0
    attempts = 0
    max_attempts = max(count * 4, 100)
    while len(rows) < count and cursor < len(shuffled) and attempts < max_attempts:
        text = shuffled[cursor]
        cursor += 1
        if not (3 <= len(text) <= 40):
            continue
        # Keep per-font balance deterministic; a font that cannot render a text
        # is naturally retried on the next line.
        font_key = fonts[len(rows) % len(fonts)]
        image = render_clean_line(text, font_key, img_h=img_h, ink_h=ink_h,
                                  max_width=max_width)
        attempts += 1
        if image is None:
            continue
        rows.append({"image": _png_bytes(image), "text": text, "FontWebName": font_key})
        counts[font_key] += 1
    if len(rows) < count:
        raise RuntimeError(f"only rendered {len(rows)} of {count} requested clean lines")
    return rows, counts


def write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({
        "image": pa.array(
            [{"bytes": row["image"], "path": ""} for row in rows],
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        ),
        "text": pa.array([str(row["text"]) for row in rows], type=pa.string()),
        "FontWebName": pa.array([str(row["FontWebName"]) for row in rows], type=pa.string()),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--excluded-text-file", type=Path, required=True)
    parser.add_argument("--out-train", type=Path, required=True)
    parser.add_argument("--out-eval", type=Path, required=True)
    parser.add_argument("--train-lines", type=int, default=24000)
    parser.add_argument("--eval-per-font", type=int, default=100)
    parser.add_argument("--img-h", type=int, default=64)
    parser.add_argument("--ink-h", type=int, default=34)
    parser.add_argument("--max-width", type=int, default=280)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)
    if args.img_h < 32 or args.ink_h < 8 or args.ink_h > args.img_h - 2:
        raise SystemExit("invalid --img-h/--ink-h")
    if args.max_width < 32:
        raise SystemExit("invalid --max-width")
    if args.train_lines < 1 or args.eval_per_font < 1:
        raise SystemExit("--train-lines and --eval-per-font must be >= 1")

    fonts = tuple(k for k in FONT_KEYS if k in available_fonts())
    if len(fonts) != len(FONT_KEYS):
        raise SystemExit(f"missing cached OFL fonts; have {fonts}")

    started = time.time()
    texts = load_mmu_texts(args.data)
    excluded = load_excluded(args.excluded_text_file)
    dev_texts = sorted(excluded)
    if not dev_texts:
        raise SystemExit("excluded-text-file is empty")
    train_pool = [t for t in texts if t and t not in excluded]

    with _font_cache():
        eval_rows, eval_counts = build_eval(
            dev_texts, fonts, count_per_font=args.eval_per_font, img_h=args.img_h,
            ink_h=args.ink_h, max_width=args.max_width, seed=args.seed + 17)
        train_rows, train_counts = build_train(
            train_pool, fonts, count=args.train_lines, img_h=args.img_h,
            ink_h=args.ink_h, max_width=args.max_width, seed=args.seed)
    write_parquet(args.out_eval, eval_rows)
    write_parquet(args.out_train, train_rows)

    manifest = {
        "schema": "qalam.clean-synth-manifest/v1",
        "seed": args.seed,
        "source": "MMU-OCR-21 texts (CDLA-Permissive-1.0) rendered locally with 6 OFL fonts",
        "data_sha256": sha256_file(args.data),
        "excluded_text_file_sha256": sha256_file(args.excluded_text_file),
        "excluded_texts": len(excluded),
        "train_source_texts": len(train_pool),
        "fonts": list(fonts),
        "img_h": args.img_h,
        "ink_h": args.ink_h,
        "max_width": args.max_width,
        "eval_per_font": args.eval_per_font,
        "eval_rows": len(eval_rows),
        "eval_per_font_counts": dict(eval_counts),
        "train_rows": len(train_rows),
        "train_per_font_counts": dict(train_counts),
        "eval_texts_sha256": hashlib.sha256(
            "\n".join(sorted({str(r["text"]) for r in eval_rows})).encode()).hexdigest(),
        "out_eval_sha256": sha256_file(args.out_eval),
        "out_train_sha256": sha256_file(args.out_train),
        "locked_test_access": False,
        "certification_claim": False,
    }
    manifest_path = args.out_eval.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps({"elapsed_s": round(time.time() - started, 1),
                      "manifest": str(manifest_path), **manifest}, ensure_ascii=False),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
