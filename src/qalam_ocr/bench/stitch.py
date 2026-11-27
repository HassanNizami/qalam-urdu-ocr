"""Stitch per-line OCR predictions into block transcripts and audit segmentation.

Line-level predictions are only useful if they can be put back together. This
module does the putting together (:func:`stitch_lines`), scores the result as a
block (:func:`block_cer`), and separately reports whether the segmenter itself
lost or merged content (:func:`segmentation_report`).

Keeping recognition quality and segmentation health apart matters: a block can
show high CER because the model misread glyphs, or because an entire line was
never emitted. CER alone cannot tell those apart, so the segmentation report
exposes line counts, per-line lengths and a dropped-content / merged-line flag.

No model, GPU or network is involved; everything here is stdlib plus the local
normalization and edit-distance helpers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..metrics import edit_distance
from ..normalization import EVAL, JIWER_COMPAT, NormalizationConfig, normalize

__all__ = ["stitch_lines", "block_cer", "segmentation_report", "main"]

#: Below this share of the reference's characters, content was probably dropped.
DROPPED_CONTENT_RATIO = 0.8


def stitch_lines(texts: list[str]) -> str:
    """Join non-empty lines with newlines, preserving their order exactly.

    Predictions routinely arrive with stray padding or blank separator lines;
    both are removed so they cannot inflate or deflate the block transcript.
    """
    return "\n".join(stripped for stripped in (text.strip() for text in texts) if stripped)


def _length_ratio(chars_ref: int, chars_hyp: int) -> float:
    """hypothesis/reference length, with an empty-reference rule."""
    if chars_ref:
        return chars_hyp / chars_ref
    return 1.0 if not chars_hyp else float("inf")


def block_cer(
    reference: str,
    lines: list[str],
    preset: NormalizationConfig = JIWER_COMPAT,
) -> dict[str, float | int]:
    """Character error rate of stitched *lines* against *reference*.

    Both sides are normalized with *preset* (jiwer-compatible by default, so the
    number is comparable to published benchmarks). The denominator is floored at
    1, matching the convention that an empty reference with any output is an
    error rather than a division-by-zero.
    """
    ref = normalize(reference, preset)
    hyp = normalize(stitch_lines(lines), preset)
    chars_ref, chars_hyp = len(ref), len(hyp)
    return {
        "cer": edit_distance(ref, hyp) / max(1, chars_ref),
        "len_ratio": _length_ratio(chars_ref, chars_hyp),
        "chars_ref": chars_ref,
        "chars_hyp": chars_hyp,
    }


def _count_ratio(ref_lines: int, hyp_lines: int) -> float:
    """hypothesis/reference line count, treating two empty sides as a match."""
    if ref_lines:
        return hyp_lines / ref_lines
    return 1.0 if not hyp_lines else float("inf")


def segmentation_report(reference: str, lines: list[str]) -> dict[str, object]:
    """Diagnose segmentation independently of recognition quality.

    Lengths are measured on EVAL-normalized text so whitespace and encoding
    artifacts do not masquerade as dropped characters. ``per_line_chars`` is
    measured on stripped lines, the same text :func:`stitch_lines` keeps.
    """
    ref_lines = sum(1 for line in reference.split("\n") if line.strip())
    hyp_lines = sum(1 for line in lines if line.strip())
    chars_ref = len(normalize(reference, EVAL))
    chars_hyp = len(normalize(stitch_lines(lines), EVAL))

    per_line_chars = [len(line.strip()) for line in lines]
    expected = chars_ref / ref_lines if ref_lines else 0.0
    longest = max(per_line_chars, default=0)

    return {
        "ref_lines": ref_lines,
        "hyp_lines": hyp_lines,
        "line_count_ratio": _count_ratio(ref_lines, hyp_lines),
        "expected_chars_per_line": expected,
        "per_line_chars": per_line_chars,
        "suspect_dropped_content": bool(chars_ref) and chars_hyp < DROPPED_CONTENT_RATIO * chars_ref,
        "longest_line_vs_expected": round(longest / expected, 2) if expected else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    """Summarize a JSONL file of ``{"uid", "reference", "lines"}`` records."""
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m qalam_ocr.bench.stitch RECORDS.jsonl", file=sys.stderr)
        return 2
    path = Path(args[0])
    if not path.is_file():
        print(f"stitch: no such file: {path}", file=sys.stderr)
        return 1

    cers: list[float] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"stitch: {path}:{lineno}: invalid JSON ({exc.msg})", file=sys.stderr)
                return 1
            reference = str(record.get("reference", ""))
            lines = [str(line) for line in (record.get("lines") or [])]
            score = block_cer(reference, lines)
            report = segmentation_report(reference, lines)
            cers.append(score["cer"])
            print(
                f"{record.get('uid', lineno)} cer={score['cer']:.4f} "
                f"len_ratio={score['len_ratio']:.3f} "
                f"chars={score['chars_hyp']}/{score['chars_ref']} "
                f"lines={report['hyp_lines']}/{report['ref_lines']} "
                f"dropped={report['suspect_dropped_content']}")

    if not cers:
        print(f"stitch: no records in {path}", file=sys.stderr)
        return 1
    print(f"macro CER={sum(cers) / len(cers):.4f} over {len(cers)} record(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
