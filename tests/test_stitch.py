
"""Tests for block stitching, block CER and segmentation diagnostics."""

from __future__ import annotations

import unittest

import json

from qalam_ocr.bench.stitch import block_cer, main, segmentation_report, stitch_lines

REF = "\n".join([
    "الف ب ج د ہ",
    "ایک دو تین چار",
    "پانچ چھ سات",
    "نو دس گیارہ",
])


def test_identical_lines_score_zero_cer():
    score = block_cer(REF, REF.split("\n"))
    assert score["cer"] == 0.0
    assert score["len_ratio"] == 1.0
    assert score["chars_ref"] == score["chars_hyp"] > 0


def test_dropped_line_raises_cer_and_flags_content_loss():
    lines = REF.split("\n")[:-1]  # removing one of four lines drops >20% of chars
    score = block_cer(REF, lines)
    report = segmentation_report(REF, lines)
    assert score["cer"] > 0.0
    assert score["len_ratio"] < 1.0
    assert report["suspect_dropped_content"] is True
    assert report["hyp_lines"] == report["ref_lines"] - 1


def test_stitch_drops_blank_lines_and_preserves_order():
    assert stitch_lines(["  الف  ", "", "   ", "\t", "ب", "ج  "]) == "الف\nب\nج"
    assert stitch_lines([]) == ""
    assert stitch_lines(["", "  "]) == ""


def test_line_count_ratio_is_one_when_counts_match():
    report = segmentation_report(REF, ["ایک", "دو", "تین", "چار"])
    assert report["ref_lines"] == 4
    assert report["hyp_lines"] == 4
    assert report["line_count_ratio"] == 1.0


def test_merged_line_is_flagged():
    merged = segmentation_report(REF, [" ".join(REF.split("\n"))])
    assert merged["hyp_lines"] == 1
    assert merged["line_count_ratio"] < 1.0
    assert merged["longest_line_vs_expected"] > 1.5


def test_report_exposes_per_line_lengths_and_expected_mean():
    report = segmentation_report("الف\nب", ["الف", "ب"])
    assert report["per_line_chars"] == [3, 1]
    assert report["expected_chars_per_line"] > 0
    assert report["suspect_dropped_content"] is False


def test_main_summarizes_records_and_rejects_missing_or_empty_files(tmp_path):
    assert main([str(tmp_path / "missing.jsonl")]) != 0

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main([str(empty)]) != 0

    records = tmp_path / "records.jsonl"
    record = {"uid": "u1", "reference": REF, "lines": REF.split("\n")}
    records.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    assert main([str(records)]) == 0


class ManifestResolutionTests(unittest.TestCase):
    """Manifests are written on one host and consumed on another."""

    def test_recorded_path_wins_when_it_exists(self):
        import tempfile
        from pathlib import Path as _P

        from qalam_ocr.bench.manifests import resolve_manifest_image

        with tempfile.TemporaryDirectory() as tmp:
            manifest = _P(tmp) / "scale-noto" / "images.jsonl"
            manifest.parent.mkdir(parents=True)
            image = manifest.parent / "18pt" / "a.png"
            image.parent.mkdir()
            image.write_bytes(b"x")
            self.assertEqual(resolve_manifest_image(manifest, str(image)), image)

    def test_foreign_absolute_path_is_rerooted(self):
        import tempfile
        from pathlib import Path as _P

        from qalam_ocr.bench.manifests import resolve_manifest_image

        with tempfile.TemporaryDirectory() as tmp:
            manifest = _P(tmp) / "scale-noto" / "images.jsonl"
            manifest.parent.mkdir(parents=True)
            local = manifest.parent / "32pt" / "b.png"
            local.parent.mkdir()
            local.write_bytes(b"x")
            foreign = "/home/someone/else/synth/scale-noto/32pt/b.png"
            self.assertEqual(resolve_manifest_image(manifest, foreign), local)

    def test_missing_image_returns_none(self):
        import tempfile
        from pathlib import Path as _P

        from qalam_ocr.bench.manifests import resolve_manifest_image

        with tempfile.TemporaryDirectory() as tmp:
            manifest = _P(tmp) / "scale-noto" / "images.jsonl"
            manifest.parent.mkdir(parents=True)
            self.assertIsNone(
                resolve_manifest_image(manifest, "/nowhere/scale-noto/9pt/zzz.png"))
