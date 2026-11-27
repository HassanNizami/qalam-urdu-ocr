#!/usr/bin/env python3
"""Build a deterministic synthetic Urdu (Nastaliq) line-image evaluation set.

Why this exists
---------------
Scan-domain Urdu OCR benchmarks mix two very different difficulties: reading
Nastaliq glyphs at all, and surviving real scan artefacts (noise, skew, blur,
uneven lighting, bleed-through).  This generator produces the *renderer-only*
half: clean, fully synthetic line images at several point sizes, rendered from
human-verified UNB-829 reference transcriptions.  Score any OCR model on this
set to isolate "the model cannot read rendered Nastaliq" from "the model
cannot read a 1990s newspaper scan".  No noise, skew or blur is applied on
purpose.

Pipeline (CPU only, no model weights, no GPU)
---------------------------------------------
1. Locate an Urdu Nastaliq-capable font already installed on the machine
   (searched directories are printed).  Adequate means: the font loads,
   declares the Urdu letter set + Arabic-Indic digits + Urdu punctuation, and
   ships Nastaliq-relevant OpenType shaping features (init/medi/fina/rlig).
   A Naskh font is *not* substituted silently: without an explicit
   ``--allow-non-nastaliq`` the run stops and lists the paths it checked.
2. Read the UNB-829 reference transcriptions, split every reference on
   newlines, keep lines of 20-140 characters, and draw 300 deterministically
   (``random.Random(42)``).
3. Render each selected line at 18, 24 and 32 pt: white background, black
   text, shaped with Raqm/HarfBuzz, laid out right-to-left and right-aligned,
   canvas = ink bbox + a small white margin on every side.
4. Write the manifests and print a summary (font, coverage evidence, per-size
   counts, median width/height).

Outputs (under ``--out-root``, default ``/tmp/qalam-synth-eval``)
-----------------------------------------------------------------
* ``references.jsonl``  ``{"uid", "reference"}``                 (300 rows)
* ``{18,24,32}pt/{uid}.png``                                     (900 images)
* ``images.jsonl``      ``{"uid", "size", "image", "reference"}`` (900 rows,
  ``image`` is an absolute path so consumers need no root knowledge)

Re-runnable: by default existing, valid PNGs are kept and missing work is
added incrementally; ``--force`` re-renders everything from scratch.

Usage
-----
    python make_synth_lines.py                 # incremental, skip existing
    python make_synth_lines.py --force         # regenerate all
    python make_synth_lines.py --out-root /tmp/other
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_CORPUS = Path(
    "/home/hassan/.deepai-code/scratch/qalam-urdu-ocr/data/eval/unb-829/references.jsonl"
)
DEFAULT_OUT_ROOT = Path("/tmp/qalam-synth-eval")

SIZES = (18, 24, 32)
N_LINES = 300
SEED = 42
MIN_CHARS, MAX_CHARS = 20, 140
MARGIN_PX = 10  # white border on each side of the ink bounding box

# Font search order.  Every directory is reported in the summary, whether or
# not it exists, so a failure is diagnosable from the log alone.
FONT_DIRS = (
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".fonts",
    Path.home() / ".local/share/fonts",
    Path.home() / ".cache/qalam/fonts",  # Qalam's own font cache (has Nastaliq)
)

# Name fragments that identify a Nastaliq (not Naskh) design.
NASTALIQ_HINTS = (
    "nastaliq",
    "nastaleeq",
    "jameel",
    "alvi",
    "gulzar",
    "nafees",
    "fajer",
)
# Name fragments of Naskh/Naskh-like designs that must never be substituted
# silently (they shape Urdu legally but look nothing like Nastaliq).
NASKH_HINTS = ("naskh", "amiri", "lateef", "scheherazade", "kitab", "naskh")

# Minimum glyph set an "adequate" Urdu font must cover.
REQUIRED_CHARS = "".join(
    [
        "ء", "آ", "أ", "ؤ", "ئ", "ا", "ب", "پ", "ت", "ٹ", "ث", "ج", "چ", "ح",
        "خ", "د", "ڈ", "ذ", "ر", "ڑ", "ز", "ژ", "س", "ش", "ص", "ض", "ط", "ظ",
        "ع", "غ", "ف", "ق", "ک", "گ", "ل", "م", "ن", "ں", "و", "ہ", "ھ", "ی",
        "ے", "ۓ",
        "۰", "۱", "۲", "۳", "۴", "۵", "۶", "۷", "۸", "۹",
        "،", "؛", "؟", "۔",
    ]
)
# Shaping features a cursive Nastaliq font is expected to declare.
REQUIRED_GSUB = ("init", "medi", "fina", "rlig")

ZERO_INK_OK = set(" \t\u200c\u200d\u200e\u200f\u00a0")  # legitimately blank


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def log(msg: str = "") -> None:
    print(msg, flush=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# --------------------------------------------------------------------------- #
# Step 1 — corpus
# --------------------------------------------------------------------------- #


def build_references(corpus: Path) -> list[dict]:
    """Split reference transcriptions into 20-140 char lines, pick 300 (seed 42)."""
    if not corpus.is_file():
        raise SystemExit(f"corpus not found: {corpus}")

    candidates: list[tuple[str, int, str]] = []  # (ref uid, line index, text)
    for rec in read_jsonl(corpus):
        ref_uid = rec.get("uid") or ""
        text = rec.get("reference") or ""
        for idx, raw in enumerate(text.split("\n")):
            line = raw.strip()
            if MIN_CHARS <= len(line) <= MAX_CHARS:
                candidates.append((ref_uid, idx, line))

    if len(candidates) < N_LINES:
        raise SystemExit(
            f"only {len(candidates)} candidate lines of "
            f"{MIN_CHARS}-{MAX_CHARS} chars in {corpus}; need {N_LINES}"
        )

    chosen = random.Random(SEED).sample(candidates, N_LINES)
    chosen.sort(key=lambda c: (c[0], c[1]))  # stable, human-greppable order
    return [
        {"uid": f"{ref_uid}-L{idx:02d}", "reference": text}
        for ref_uid, idx, text in chosen
    ]


def load_or_build_references(corpus: Path, out_root: Path, force: bool) -> list[dict]:
    path = out_root / "references.jsonl"
    if path.is_file() and not force:
        try:
            rows = read_jsonl(path)
        except json.JSONDecodeError as exc:
            log(f"[refs] existing {path} is not valid JSONL ({exc}); rebuilding")
            rows = []
        if (
            len(rows) == N_LINES
            and all(
                set(r) == {"uid", "reference"}
                and isinstance(r["uid"], str)
                and isinstance(r["reference"], str)
                and r["reference"]
                for r in rows
            )
            and len({r["uid"] for r in rows}) == N_LINES
        ):
            log(f"[refs] reusing {path} ({len(rows)} lines, unchanged)")
            return rows
        log(f"[refs] existing {path} is incomplete/invalid; rebuilding")

    rows = build_references(corpus)
    write_jsonl(path, rows)
    log(f"[refs] wrote {path} ({len(rows)} lines, seed={SEED})")
    return rows


# --------------------------------------------------------------------------- #
# Step 2 — font discovery + coverage evidence
# --------------------------------------------------------------------------- #


def iter_font_files() -> tuple[list[Path], list[str]]:
    """Return (font files, searched directory strings)."""
    files: list[Path] = []
    searched: list[str] = []
    for directory in FONT_DIRS:
        searched.append(f"{directory} [{'dir' if directory.is_dir() else 'MISSING'}]")
        if not directory.is_dir():
            continue
        for suffix in ("*.ttf", "*.otf", "*.ttc", "*.TTF", "*.OTF", "*.TTC"):
            files.extend(sorted(directory.rglob(suffix)))
    # Drop woff/webfont variants and duplicates, keep deterministic order.
    unique = sorted({f.resolve() for f in files if f.suffix.lower() in {".ttf", ".otf", ".ttc"}})
    return unique, searched


def font_metadata(path: Path) -> dict:
    """Dump cmap/name/GSUB evidence for one font (fontTools if importable)."""
    meta: dict = {
        "path": path,
        "cmap": {},           # codepoint -> glyph name
        "arabic_block": 0,
        "missing_required": list(REQUIRED_CHARS),
        "family": path.stem,
        "subfamily": "",
        "full_name": path.stem,
        "gsub_features": [],
        "gpos_features": [],
        "variation_axes": [],
        "units_per_em": 0,
        "num_glyphs": 0,
        "error": None,
    }
    try:
        from fontTools.ttLib import TTFont  # type: ignore
    except Exception:  # pragma: no cover - fontTools is optional by contract
        meta["error"] = "fontTools unavailable; coverage will be probed by rendering"
        return meta

    try:
        font = TTFont(str(path), fontNumber=0, lazy=True)
    except Exception as exc:  # unreadable / not a font
        meta["error"] = f"cannot open: {type(exc).__name__}: {exc}"
        return meta

    try:
        meta["cmap"] = font.getBestCmap() or {}
        name = font["name"]
        meta["family"] = name.getDebugName(1) or path.stem
        meta["subfamily"] = name.getDebugName(2) or ""
        meta["full_name"] = name.getDebugName(4) or path.stem
        meta["units_per_em"] = font["head"].unitsPerEm
        meta["num_glyphs"] = font["maxp"].numGlyphs
        if "fvar" in font:
            meta["variation_axes"] = [
                (a.axisTag, float(a.minValue), float(a.defaultValue), float(a.maxValue))
                for a in font["fvar"].axes
            ]
        for tag in ("GSUB", "GPOS"):
            if tag in font:
                meta[f"{tag.lower()}_features"] = sorted(
                    {fr.FeatureTag for fr in font[tag].table.FeatureList.FeatureRecord}
                )
        cmap = meta["cmap"]
        meta["arabic_block"] = sum(1 for cp in range(0x0600, 0x0700) if cp in cmap)
        meta["missing_required"] = [ch for ch in REQUIRED_CHARS if ord(ch) not in cmap]
    except Exception as exc:
        meta["error"] = f"inspect failed: {type(exc).__name__}: {exc}"
    finally:
        try:
            font.close()
        except Exception:
            pass
    return meta


def name_blob(meta: dict) -> str:
    parts = [
        str(meta["path"].name),
        str(meta["family"]),
        str(meta["full_name"]),
    ]
    return " ".join(parts).lower().replace(" ", "").replace("-", "").replace("_", "")


def nastaliq_rank(meta: dict) -> int:
    blob = name_blob(meta)
    for idx, hint in enumerate(NASTALIQ_HINTS):
        if hint in blob:
            return idx
    return 99


def looks_naskh(meta: dict) -> bool:
    blob = name_blob(meta)
    return any(hint in blob for hint in NASKH_HINTS) and nastaliq_rank(meta) == 99


def choose_font(
    corpus_chars: set[str],
    explicit: Path | None,
    allow_non_nastaliq: bool,
) -> tuple[Path, dict, list[str], list[tuple[Path, str]]]:
    """Pick the best Nastaliq font; return (path, meta, searched, rejections)."""
    files, searched = iter_font_files()

    if explicit is not None:
        if not explicit.is_file():
            raise SystemExit(f"--font path does not exist: {explicit}")
        meta = font_metadata(explicit)
        missing = [ch for ch in corpus_chars if ord(ch) not in meta["cmap"]]
        if meta["error"] and not meta["cmap"]:
            raise SystemExit(f"--font unusable: {meta['error']} ({explicit})")
        if missing:
            raise SystemExit(
                f"--font {explicit} lacks {len(missing)} corpus characters: {missing[:20]}"
            )
        return explicit, meta, searched, []

    eligible: list[tuple[tuple, Path, dict]] = []
    rejected: list[tuple[Path, str]] = []

    for path in files:
        meta = font_metadata(path)
        if meta["error"] and not meta["cmap"]:
            rejected.append((path, meta["error"]))
            continue
        if not meta["cmap"]:
            rejected.append((path, "no supported Unicode cmap"))
            continue
        missing_req = meta["missing_required"]
        missing_corpus = [ch for ch in corpus_chars if ord(ch) not in meta["cmap"]]
        gsub = set(meta["gsub_features"])
        lacking_shaping = [f for f in REQUIRED_GSUB if f not in gsub]
        rank = nastaliq_rank(meta)

        if rank == 99:
            why = "Naskh-style design (no Nastaliq name hint)"
            if looks_naskh(meta):
                why = "Naskh/Naskh-like family, not Nastaliq"
            if not allow_non_nastaliq:
                rejected.append((path, why + "; not substituted (use --allow-non-nastaliq)"))
                continue
        if missing_req:
            rejected.append(
                (path, f"missing {len(missing_req)} required Urdu chars e.g. {missing_req[:8]}")
            )
            continue
        if lacking_shaping:
            rejected.append((path, f"lacks shaping features {lacking_shaping}"))
            continue
        if missing_corpus:
            rejected.append(
                (path, f"missing {len(missing_corpus)} corpus chars e.g. {missing_corpus[:8]}")
            )
            continue
        # Better: complete corpus coverage, more Arabic-block glyphs, Nastaliq hint.
        key = (len(missing_corpus), rank, -meta["arabic_block"], str(path))
        eligible.append((key, path, meta))

    if not eligible:
        log("")
        log("No adequate Urdu Nastaliq font found. Directories searched:")
        for entry in searched:
            log(f"  - {entry}")
        log(f"Font files inspected: {len(files)}")
        for path, why in rejected:
            log(f"  x {path}: {why}")
        log("")
        log("Refusing to substitute a Naskh font. Install e.g. Noto Nastaliq Urdu")
        log("(https://fonts.google.com/noto/specimen/Noto+Nastaliq+Urdu) into")
        log("~/.fonts/ or /usr/share/fonts/, or pass --font /path/to/Nastaliq.ttf.")
        raise SystemExit(3)

    eligible.sort(key=lambda item: item[0])
    _, path, meta = eligible[0]
    return path, meta, searched, rejected


def probe_glyph_coverage(
    font_path: Path, chars: set[str], size: int = 32
) -> tuple[list[str], list[str]]:
    """Render every corpus character alone; report blanks that should have ink."""
    font = load_font(font_path, size)
    inkless: list[str] = []
    blank_ok: list[str] = []
    for ch in sorted(chars):
        img = Image.new("L", (size * 4, size * 4), 0)
        draw = ImageDraw.Draw(img)
        draw.text((size * 2, size * 2), ch, font=font, fill=255, direction="rtl")
        if img.getbbox() is None:  # fully black => no ink
            (blank_ok if ch in ZERO_INK_OK else inkless).append(ch)
    return inkless, blank_ok


def load_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    if not features.check("raqm"):
        raise SystemExit(
            "Pillow was built without Raqm/HarfBuzz: Urdu shaping is unavailable. "
            "Install libraqm and a Pillow built against it."
        )
    font = ImageFont.truetype(
        str(font_path), size=size, layout_engine=ImageFont.Layout.RAQM
    )
    # Pin the variable-font instance so renders do not depend on the default.
    try:
        axes = font.get_variation_axes()
    except Exception:
        axes = []
    if axes:
        values = []
        for axis in axes:
            raw = axis.get("name", "") if isinstance(axis, dict) else getattr(axis, "name", "")
            tag = raw.decode() if isinstance(raw, bytes) else str(raw)
            values.append(400 if tag.lower() in {"weight", "wght"} else axis["default"])
        try:
            font.set_variation_by_axes(values)
        except Exception:
            pass
    return font


# --------------------------------------------------------------------------- #
# Step 3 — rendering
# --------------------------------------------------------------------------- #


def _ink_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    """Pixel bounding box of non-white ink, or None for a blank canvas."""
    return img.convert("L").point(lambda v: 255 if v < 250 else 0).getbbox()


def render_line(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """Render one RTL line right-aligned on white with an exact ``MARGIN_PX`` border.

    The shaper's bounding box is only an estimate (Nastaliq descenders and
    swashes can overshoot it by a few pixels), so the line is first drawn onto a
    deliberately oversized scratch canvas, the *pixel* ink box is measured, and
    that box is pasted into a fresh canvas.  Result: identical, exact margins on
    every side, no clipping, and no dependence on bbox rounding.
    """
    probe = Image.new("L", (8, 8), 255)
    x0, y0, x1, y1 = ImageDraw.Draw(probe).textbbox(
        (0, 0), text, font=font, direction="rtl", language="urd"
    )
    x0, y0 = math.floor(x0), math.floor(y0)
    x1, y1 = math.ceil(x1), math.ceil(y1)
    ink_w, ink_h = x1 - x0, y1 - y0
    if ink_w <= 0 or ink_h <= 0:
        raise RuntimeError(f"shaper reported an empty bounding box for {text!r}")

    slack = MARGIN_PX * 3
    for attempt in range(4):
        pad = slack + attempt * 32
        scratch = Image.new("RGB", (ink_w + 2 * pad, ink_h + 2 * pad), (255, 255, 255))
        ImageDraw.Draw(scratch).text(
            (pad - x0, pad - y0),
            text,
            font=font,
            fill=(0, 0, 0),
            direction="rtl",
            language="urd",
        )
        ink = _ink_bbox(scratch)
        if ink is None:
            raise RuntimeError(f"no ink rendered for {text!r}")
        ix0, iy0, ix1, iy1 = ink
        if ix0 > 0 and iy0 > 0 and ix1 < scratch.width and iy1 < scratch.height:
            crop = scratch.crop(ink)
            out = Image.new(
                "RGB", (crop.width + 2 * MARGIN_PX, crop.height + 2 * MARGIN_PX),
                (255, 255, 255),
            )
            out.paste(crop, (MARGIN_PX, MARGIN_PX))
            return out
        # Ink ran past the scratch canvas (should not happen): retry with more room.
    raise RuntimeError(f"could not render {text!r} without clipping")


def size_dir(out_root: Path, size: int) -> Path:
    return out_root / f"{size}pt"


def image_relpath(size: int, uid: str) -> str:
    return f"{size}pt/{uid}.png"


def png_is_readable(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Step 4 — main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    global N_LINES, SIZES
    ap = argparse.ArgumentParser(
        description="Deterministic synthetic Urdu Nastaliq line-image generator"
    )
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS,
                    help=f"reference JSONL (default: {DEFAULT_CORPUS})")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                    help=f"output root (default: {DEFAULT_OUT_ROOT})")
    ap.add_argument("--font", type=Path, default=None,
                    help="explicit font path (skips discovery)")
    ap.add_argument("--allow-non-nastaliq", action="store_true",
                    help="permit a Naskh-style font if no Nastaliq font is installed")
    ap.add_argument("--force", action="store_true",
                    help="regenerate references and re-render every image")
    ap.add_argument("--lines", type=int, default=None,
                    help=f"how many corpus lines to render (default {N_LINES})")
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES),
                    help="comma-separated point sizes")
    args = ap.parse_args(argv)
    if args.lines:
        N_LINES = int(args.lines)
    SIZES = tuple(int(x) for x in str(args.sizes).split(",") if x.strip())

    out_root: Path = args.out_root.expanduser().resolve()
    corpus: Path = args.corpus.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # -- corpus ------------------------------------------------------------ #
    references = load_or_build_references(corpus, out_root, args.force)
    corpus_chars = {ch for r in references for ch in r["reference"]}

    # -- font -------------------------------------------------------------- #
    font_path, meta, searched, rejected = choose_font(
        corpus_chars, args.font, args.allow_non_nastaliq
    )
    missing_corpus = [ch for ch in corpus_chars if ord(ch) not in meta["cmap"]]
    inkless, blank_ok = probe_glyph_coverage(font_path, corpus_chars)
    if inkless:
        raise SystemExit(
            f"font {font_path} has no ink for corpus characters {inkless[:10]} "
            "(would produce tofu); refusing to render"
        )

    gsub = set(meta["gsub_features"])
    gpos = set(meta["gpos_features"])

    # -- render ------------------------------------------------------------ #
    images_path = out_root / "images.jsonl"
    existing: dict[tuple[int, str], dict] = {}
    if images_path.is_file() and not args.force:
        try:
            for row in read_jsonl(images_path):
                if (
                    set(row) == {"uid", "size", "image", "reference"}
                    and isinstance(row["uid"], str)
                    and row["size"] in SIZES
                ):
                    existing[(int(row["size"]), row["uid"])] = row
        except json.JSONDecodeError as exc:
            log(f"[images] existing {images_path} unreadable ({exc}); rebuilding")

    fonts = {size: load_font(font_path, size) for size in SIZES}
    records: list[dict] = []
    rendered = skipped = regenerated = 0
    adopted = 0

    for size in SIZES:
        target_dir = size_dir(out_root, size)
        target_dir.mkdir(parents=True, exist_ok=True)
        for row in references:
            uid = row["uid"]
            rel = image_relpath(size, uid)
            png_path = out_root / rel
            key = (size, uid)
            if not args.force and key in existing and png_is_readable(png_path):
                skipped += 1
            elif not args.force and png_is_readable(png_path):
                adopted += 1  # valid PNG on disk with no manifest row: adopt it
            else:
                img = render_line(row["reference"], fonts[size])
                img.save(png_path, format="PNG")
                if key in existing:
                    regenerated += 1
                else:
                    rendered += 1
            records.append(
                {
                    "uid": uid,
                    "size": size,
                    "image": str(png_path),
                    "reference": row["reference"],
                }
            )

    records.sort(key=lambda r: (r["size"], r["uid"]))
    write_jsonl(images_path, records)

    # -- summary ----------------------------------------------------------- #
    per_size: dict[int, list[tuple[int, int]]] = {size: [] for size in SIZES}
    for row in records:
        with Image.open(row["image"]) as img:
            per_size[int(row["size"])].append(img.size)

    log("")
    log("=" * 78)
    log("SYNTHETIC URDU LINE SET — SUMMARY")
    log("=" * 78)
    log(f"output root      : {out_root}")
    log(f"corpus           : {corpus}")
    log(f"references       : {out_root / 'references.jsonl'}  ({len(references)} lines)")
    log(f"images manifest  : {images_path}  ({len(records)} rows)")
    log("")
    log("FONT")
    log(f"  path           : {font_path}")
    log(f"  family         : {meta['family']} / {meta['subfamily']}")
    log(f"  full name      : {meta['full_name']}")
    if meta["variation_axes"]:
        log(f"  variation axes : {meta['variation_axes']} (pinned to default 400 wght)")
    log(f"  units/glyphs   : upem={meta['units_per_em']} glyphs={meta['num_glyphs']}")
    log("")
    log("COVERAGE EVIDENCE")
    log(f"  Arabic block U+0600-U+06FF : {meta['arabic_block']}/256 codepoints mapped")
    log(f"  required Urdu set ({len(REQUIRED_CHARS)} chars) : "
        f"{'COMPLETE' if not meta['missing_required'] else 'missing ' + repr(meta['missing_required'])}")
    log(f"  selected corpus            : {len(corpus_chars)} unique chars, "
        f"{len(missing_corpus)} missing from cmap")
    log(f"  shaping (GSUB)             : {', '.join(meta['gsub_features']) or '(none)'}")
    log(f"  required shaping           : "
        f"{'all present' if all(f in gsub for f in REQUIRED_GSUB) else 'MISSING ' + str([f for f in REQUIRED_GSUB if f not in gsub])}"
        f"  {'init/medi/fina/rlig' if all(f in gsub for f in REQUIRED_GSUB) else ''}")
    log(f"  positioning (GPOS)         : {', '.join(meta['gpos_features']) or '(none)'}")
    log(f"  probe-render (size 32)     : {len(corpus_chars)} corpus chars drawn, "
        f"{len(inkless)} without ink, {len(blank_ok)} legitimately blank")
    log(f"  raqm/harfbuzz              : {features.version('raqm')} / {features.version('harfbuzz')}")
    log("")
    log("FONT SEARCH")
    for entry in searched:
        log(f"  searched: {entry}")
    log(f"  {len(rejected)} other font(s) present but not selected")
    for path, why in rejected[:10]:
        log(f"    x {path.name}: {why}")
    log("")
    log("IMAGES")
    for size in SIZES:
        dims = per_size[size] or [(0, 0)]
        widths = [w for w, _ in dims]
        heights = [h for _, h in dims]
        log(
            f"  {size:2d}pt : {len(dims):3d} images | "
            f"median {int(statistics.median(widths))}x{int(statistics.median(heights))} px | "
            f"w {min(widths)}-{max(widths)} | h {min(heights)}-{max(heights)} | "
            f"dir {size_dir(out_root, size)}"
        )
    log(f"  total: {sum(len(v) for v in per_size.values())} images")
    log("")
    log(f"WORK: {rendered} rendered, {skipped} skipped (already present), "
        f"{regenerated} re-rendered over an existing record, {adopted} adopted from disk")
    log(f"  duplicates: {len(references) - len({r['reference'] for r in references})} repeated "
        f"line text(s) among the {len(references)} selected")
    log("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
