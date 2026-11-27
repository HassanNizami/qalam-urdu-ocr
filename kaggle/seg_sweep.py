"""Sweep the line-gap merge threshold against reference line counts.

Line count ratio needs no recogniser, so this isolates segmentation error from
recognition error: if raising `line_gap_ratio` moves the ratio toward 1.0, the
detector was splitting single Nastaliq lines into bands (diacritics, descenders).
Tuning blocks and reporting blocks are disjoint.
"""
import argparse, json, sys
from pathlib import Path

from PIL import Image

from qalam_ocr.preprocess.layout_rtl import detect_layout


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--references", type=Path, default=Path("data/eval/unb-829/references.jsonl"))
    ap.add_argument("--tune", type=int, default=100)
    ap.add_argument("--ratios", default="0.15,0.25,0.35,0.45,0.60")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in args.references.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.tune]
    root = args.references.parent
    ratios = [float(r) for r in args.ratios.split(",")]
    totals = {r: [] for r in ratios}
    for index, row in enumerate(rows, 1):
        with Image.open(root / row["image"]) as handle:
            page = handle.convert("RGB")
        ref_lines = len([l for l in row["reference"].split("\n") if l.strip()])
        if ref_lines == 0:
            continue
        for ratio in ratios:
            regions = detect_layout(page, line_gap_ratio=ratio).regions
            totals[ratio].append(len(regions) / ref_lines)
        if index % 20 == 0:
            print(f"  {index}/{len(rows)}", flush=True)

    print(f"\n{'line_gap_ratio':>14} {'mean ratio':>11} {'median':>8} {'|ratio-1|':>10}")
    best = None
    for ratio in ratios:
        values = totals[ratio]
        mean = sum(values) / len(values)
        ordered = sorted(values)
        median = ordered[len(ordered) // 2]
        deviation = sum(abs(v - 1.0) for v in values) / len(values)
        print(f"{ratio:>14.2f} {mean:>11.3f} {median:>8.3f} {deviation:>10.3f}")
        if best is None or deviation < best[1]:
            best = (ratio, deviation)
    print(f"\nbest line_gap_ratio on {len(rows)} tuning blocks: {best[0]:.2f} "
          f"(mean |ratio-1| = {best[1]:.3f})")


if __name__ == "__main__":
    main()
