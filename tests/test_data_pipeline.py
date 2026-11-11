"""Tests for degradation, splits/manifests, ingest and shard writing."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from conftest import requires_parquet
from PIL import Image, ImageDraw

from qalam_ocr.data.augment import DegradeSpec, degrade, random_degrade_spec
from qalam_ocr.data.build_shards import (
    INSTRUCTION,
    ShardWriter,
    to_chat_record,
    validate_record,
    write_dataset,
)
from qalam_ocr.data.ingest import iter_local_pairs
from qalam_ocr.data.splits import (
    Manifest,
    SplitRatios,
    assign_split,
    build_manifest,
)
from qalam_ocr.normalization import normalize

URDU = "پاکستان کی قومی زبان اردو ہے۔"


def text_image(width: int = 240, height: int = 70) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for row in range(3):
        y = 12 + row * 18
        draw.rectangle([12, y, width - 12 - row * 20, y + 9], fill="black")
    return image


def make_sample(source: str = "synthetic", group: str = "g1", text: str = URDU):
    from qalam_ocr.data.schema import Sample
    return Sample(text=text, text_norm=normalize(text), image=text_image(),
                  source=source, split_group=group)


class DegradeTests(unittest.TestCase):
    def test_identity_spec_returns_same_object(self):
        image = text_image()
        self.assertIs(degrade(image, DegradeSpec()), image)

    def test_deterministic_for_seed(self):
        image = text_image()
        spec = DegradeSpec(jpeg_quality=40, noise_sigma=4.0, rotation=1.5, bleed=0.1)
        self.assertEqual(degrade(image, spec, seed=3).tobytes(),
                         degrade(image, spec, seed=3).tobytes())

    def test_different_seeds_differ(self):
        image = text_image()
        spec = DegradeSpec(noise_sigma=6.0)
        self.assertNotEqual(degrade(image, spec, seed=1).tobytes(),
                            degrade(image, spec, seed=2).tobytes())

    def test_jpeg_lowers_quality_but_keeps_size_class(self):
        image = text_image()
        out = degrade(image, DegradeSpec(jpeg_quality=30))
        self.assertEqual(out.size, image.size)
        self.assertEqual(out.mode, "RGB")

    def test_downscale_shrinks(self):
        out = degrade(text_image(), DegradeSpec(downscale=0.5))
        self.assertLess(out.width, 130)

    def test_rotation_expands_canvas(self):
        out = degrade(text_image(), DegradeSpec(rotation=3.0))
        self.assertGreaterEqual(out.width, 240)

    def test_light_gradient_darkens_one_side(self):
        out = degrade(Image.new("RGB", (120, 120), "white"), DegradeSpec(light_gradient=0.4))
        gray = np.asarray(out.convert("L"))
        self.assertGreater(gray[:, :10].mean(), gray[:, -10:].mean())

    def test_random_spec_is_bounded(self):
        rng = random.Random(0)
        for _ in range(50):
            spec = random_degrade_spec(rng, severity=1.0)
            self.assertTrue(0.4 <= spec.downscale <= 1.0)
            self.assertTrue(0 <= spec.bleed <= 0.25)
            self.assertTrue(0 <= spec.light_gradient <= 0.4)
            if spec.jpeg_quality is not None:
                self.assertTrue(28 <= spec.jpeg_quality <= 90)

    def test_severity_zero_is_gentle(self):
        spec = random_degrade_spec(random.Random(5), severity=0.0)
        self.assertEqual(spec.blur_radius, 0.0)
        self.assertEqual(spec.noise_sigma, 0.0)
        self.assertEqual(spec.rotation, 0.0)

    def test_still_has_ink_after_heavy_degradation(self):
        out = degrade(text_image(), DegradeSpec(jpeg_quality=35, noise_sigma=6,
                                                downscale=0.6, blur_radius=0.6), seed=0)
        gray = np.asarray(out.convert("L"))
        self.assertLess(gray.min(), 200)


class SplitTests(unittest.TestCase):
    def test_assignment_is_deterministic(self):
        self.assertEqual(assign_split("doc-1"), assign_split("doc-1"))

    def test_assignment_is_grouped(self):
        groups = [f"doc-{i}" for i in range(500)]
        splits = {group: assign_split(group) for group in groups}
        self.assertEqual(set(splits.values()), {"train", "val", "test"})

    def test_ratios_are_approximately_respected(self):
        splits = [assign_split(f"g{i}") for i in range(4000)]
        train = splits.count("train") / len(splits)
        self.assertAlmostEqual(train, 0.8, delta=0.03)

    def test_salt_changes_assignment(self):
        differences = sum(
            assign_split(f"g{i}", salt="a") != assign_split(f"g{i}", salt="b")
            for i in range(500))
        self.assertGreater(differences, 50)

    def test_ratios_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            SplitRatios(train=0.9, val=0.2, test=0.0)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.samples = [
            make_sample(group=f"doc-{i}", text=f"{URDU} صفحہ {i}")
            for i in range(30)
        ]

    def test_manifest_has_no_leakage(self):
        manifest = Manifest.from_samples(self.samples)
        self.assertEqual(manifest.group_leakage(), [])
        self.assertEqual(len(manifest.entries), 30)

    def test_digest_is_stable_and_reproducible(self):
        a = Manifest.from_samples(self.samples).root_digest
        b = Manifest.from_samples(self.samples).root_digest
        self.assertEqual(a, b)
        self.assertEqual(len(a), 64)

    def test_digest_changes_when_a_label_changes(self):
        base = Manifest.from_samples(self.samples).root_digest
        tampered = list(self.samples)
        tampered[0] = make_sample(group="doc-0", text=f"{URDU} تبدیل شدہ")
        self.assertNotEqual(base, Manifest.from_samples(tampered).root_digest)

    def test_counts_and_by_source(self):
        manifest = Manifest.from_samples(self.samples)
        self.assertEqual(sum(manifest.counts().values()), 30)
        self.assertIn("synthetic", manifest.by_source())

    def test_write_read_roundtrip(self):
        manifest = Manifest.from_samples(self.samples)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            manifest.write(path)
            reloaded = Manifest.read(path)
            self.assertEqual(reloaded.root_digest, manifest.root_digest)
            self.assertTrue(path.with_suffix(".jsonl.sha256").exists())

    def test_verify_detects_tampering(self):
        manifest = Manifest.from_samples(self.samples)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            manifest.write(path)
            lines = path.read_text(encoding="utf-8").splitlines()
            record = json.loads(lines[0])
            record["text_sha256"] = "0" * 64
            lines[0] = json.dumps(record, ensure_ascii=False, sort_keys=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            result = Manifest.read(path).verify(path)
            self.assertFalse(result["digest_matches"])
            self.assertFalse(result["ok"])

    def test_build_manifest_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.jsonl"
            manifest = build_manifest(self.samples, path)
            self.assertTrue(path.exists())
            self.assertEqual(len(manifest.entries), 30)

    def test_manifest_summary_is_readable(self):
        summary = Manifest.from_samples(self.samples).summary()
        self.assertIn("30 samples", summary)
        self.assertIn("root=", summary)


class ShardTests(unittest.TestCase):
    def test_record_shape(self):
        record = to_chat_record(make_sample(), "train", "train/abc.png")
        self.assertEqual(validate_record(record), [])
        self.assertEqual(record["messages"][1]["content"], normalize(URDU))
        self.assertEqual(record["messages"][0]["content"][0]["type"], "image")
        self.assertEqual(record["meta"]["image"], "train/abc.png")

    def test_custom_instruction_is_used(self):
        record = to_chat_record(make_sample(), "train", "a.png", instruction="markdown please")
        self.assertEqual(record["messages"][0]["content"][1]["text"], "markdown please")

    def test_validator_catches_missing_image(self):
        record = to_chat_record(make_sample(), "train", "a.png")
        record["meta"].pop("image")
        self.assertIn("meta.image is required", validate_record(record))

    def test_validator_catches_empty_label(self):
        record = to_chat_record(make_sample(), "train", "a.png")
        record["messages"][1]["content"] = "   "
        self.assertTrue(validate_record(record))

    def test_validator_catches_wrong_roles(self):
        record = to_chat_record(make_sample(), "train", "a.png")
        record["messages"][0]["role"] = "system"
        self.assertTrue(validate_record(record))

    def test_writer_creates_shards_and_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ShardWriter(tmp, "train", shard_size=2) as writer:
                for i in range(5):
                    writer.write(make_sample(group=f"g{i}", text=f"{URDU} {i}"))
            summary = writer.summary
            self.assertEqual(summary.records, 5)
            self.assertEqual(len(summary.shards), 3)  # 2 + 2 + 1
            for shard in summary.shards:
                for line in Path(shard).read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    self.assertTrue((Path(tmp) / record["meta"]["image"]).exists())

    def test_write_dataset_produces_all_splits(self):
        samples = [make_sample(group=f"doc-{i}", text=f"{URDU} {i}") for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest, summaries, skipped = write_dataset(samples, tmp, shard_size=10)
            self.assertEqual(skipped, {})
            self.assertEqual(sum(manifest.counts().values()), 60)
            self.assertEqual(manifest.group_leakage(), [])
            self.assertTrue((Path(tmp) / "manifest.jsonl").exists())
            for split in ("train", "val", "test"):
                self.assertIn(split, summaries)
            self.assertEqual(sum(s.records for s in summaries.values()), 60)

    def test_instruction_is_embedded_in_every_record(self):
        samples = [make_sample(group=f"d{i}", text=f"{URDU} {i}") for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            _, summaries, _skipped = write_dataset(samples, tmp, shard_size=100)
            instructions = set()
            for summary in summaries.values():
                for shard in summary.shards:
                    for line in Path(shard).read_text(encoding="utf-8").splitlines():
                        record = json.loads(line)
                        instructions.add(record["messages"][0]["content"][1]["text"])
            self.assertEqual(instructions, {INSTRUCTION})


class PolicyTests(unittest.TestCase):
    """Benchmarks and non-commercial corpora must not reach training shards."""

    def _sample(self, source: str):
        from qalam_ocr.data.schema import Sample
        return Sample(text=URDU, text_norm=normalize(URDU), image=text_image(),
                      source=source, split_group=f"g-{source}")

    def test_benchmark_source_is_refused(self):
        from qalam_ocr.data.build_shards import training_allowed
        allowed, reason = training_allowed(self._sample("unb"))
        self.assertFalse(allowed)
        self.assertEqual(reason, "role:benchmark")

    def test_noncommercial_license_is_refused(self):
        from qalam_ocr.data.build_shards import training_allowed
        allowed, reason = training_allowed(self._sample("uocr_multi"))
        self.assertFalse(allowed)
        self.assertTrue(reason.startswith("license:") or reason.startswith("role:"))

    def test_train_source_is_allowed(self):
        from qalam_ocr.data.build_shards import training_allowed
        allowed, _ = training_allowed(self._sample("urdu_ocr_1m"))
        self.assertTrue(allowed)

    def test_synthetic_and_local_are_allowed(self):
        from qalam_ocr.data.build_shards import training_allowed
        for source in ("synthetic", "local"):
            self.assertTrue(training_allowed(self._sample(source))[0])

    def test_write_dataset_skips_benchmark_and_reports_it(self):
        samples = [self._sample("unb"), self._sample("urdu_ocr_1m")]
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _summaries, skipped = write_dataset(samples, tmp)
            self.assertEqual(manifest.counts(), {"test": 1})
            self.assertEqual(skipped, {"role:benchmark": 1})

    def test_noncommercial_can_be_opted_in(self):
        # utrset_real is trainable but research-licensed, so opt-in unblocks it...
        samples = [self._sample("utrset_real")]
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _summaries, skipped = write_dataset(
                samples, tmp, allow_noncommercial=True)
            self.assertEqual(sum(manifest.counts().values()), 1)
            self.assertEqual(skipped, {})

    def test_eval_only_role_stays_refused_even_with_opt_in(self):
        # ...while an eval_only source cannot be trained on at all.
        samples = [self._sample("uocr_multi")]
        with tempfile.TemporaryDirectory() as tmp:
            _manifest, _summaries, skipped = write_dataset(
                samples, tmp, allow_noncommercial=True)
            self.assertEqual(skipped, {"role:eval_only": 1})

    def test_eval_set_writes_references_not_chat_records(self):
        from qalam_ocr.data.build_shards import write_eval_set
        samples = [self._sample("unb")]
        with tempfile.TemporaryDirectory() as tmp:
            manifest, references = write_eval_set(samples, tmp)
            self.assertEqual(len(manifest.entries), 1)
            self.assertEqual(manifest.counts(), {"test": 1})
            record = json.loads(references.read_text(encoding="utf-8").strip())
            self.assertEqual(record["reference"], normalize(URDU))
            self.assertNotIn("messages", record)
            self.assertTrue((Path(tmp) / record["image"]).exists())
            self.assertTrue((Path(tmp) / "manifest.jsonl").exists())


@requires_parquet
class IngestTests(unittest.TestCase):
    def _write_parquet(self, directory: Path, rows) -> Path:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({
            "text": [r[0] for r in rows],
            "image": [r[1] for r in rows],
            "filename": [r[2] for r in rows],
        })
        path = directory / "fixture.parquet"
        pq.write_table(table, path, compression="snappy")
        return path

    def _image_bytes(self) -> bytes:
        import io
        buffer = io.BytesIO()
        text_image().save(buffer, format="PNG")
        return buffer.getvalue()

    def test_rows_are_read_from_local_parquet(self):
        from qalam_ocr.data.ingest import iter_parquet_rows
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_parquet(Path(tmp), [("a", 1, "x"), ("b", 2, "y")])
            rows = list(iter_parquet_rows([str(path)], columns=["text"]))
            self.assertEqual([row["text"] for row in rows], ["a", "b"])

    def test_limit_stops_early(self):
        from qalam_ocr.data.ingest import iter_parquet_rows
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_parquet(Path(tmp), [("a", 1, "x")] * 20)
            self.assertEqual(len(list(iter_parquet_rows([str(path)], limit=5))), 5)

    def test_ingest_applies_qa_and_builds_samples(self):
        from qalam_ocr.data.ingest import IngestReport, iter_source
        from qalam_ocr.data.qa import QaStats
        blob = self._image_bytes()
        rows = [
            (URDU, blob, "page-1"),
            ("hello world", blob, "page-1"),      # blocked: no Arabic script
            ("", blob, "page-2"),                  # blocked: empty
            (f"{URDU} دوسرا", blob, "page-2"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_parquet(Path(tmp), rows)
            report = IngestReport(source="urdu_ocr_1m", qa=QaStats())
            samples = list(iter_source(
                "urdu_ocr_1m", files=[str(path)], report=report, dedupe=False))
            self.assertEqual(len(samples), 2)
            self.assertEqual(report.samples, 2)
            self.assertEqual(report.qa.blocked, 2)
            self.assertTrue(all(s.source == "urdu_ocr_1m" for s in samples))

    def test_dedupe_drops_repeated_labels(self):
        from qalam_ocr.data.ingest import iter_source
        blob = self._image_bytes()
        rows = [(URDU, blob, "a"), (URDU, blob, "b")]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_parquet(Path(tmp), rows)
            samples = list(iter_source("urdu_ocr_1m", files=[str(path)]))
            self.assertEqual(len(samples), 1)

    def test_blank_image_is_dropped(self):
        import io

        from qalam_ocr.data.ingest import IngestReport, iter_source
        from qalam_ocr.data.qa import QaStats
        buffer = io.BytesIO()
        Image.new("RGB", (200, 60), "white").save(buffer, format="PNG")
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_parquet(Path(tmp), [(URDU, buffer.getvalue(), "a")])
            report = IngestReport(source="urdu_ocr_1m", qa=QaStats())
            samples = list(iter_source("urdu_ocr_1m", files=[str(path)], report=report))
            self.assertEqual(samples, [])
            self.assertEqual(report.qa.dropped_images, 1)

    def test_local_pairs_ingest(self):
        from qalam_ocr.data.ingest import iter_local_pairs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "utrset-real"
            root.mkdir()
            text_image().save(root / "line_1.png")
            (root / "line_1.txt").write_text(URDU, encoding="utf-8")
            text_image().save(root / "no_label.png")
            samples = list(iter_local_pairs(root))
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].text_norm, normalize(URDU))
            self.assertEqual(samples[0].source, "local")

    def test_local_ingest_handles_bom_labels(self):
        from qalam_ocr.data.ingest import iter_local_pairs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text_image().save(root / "l.png")
            (root / "l.txt").write_text("\ufeff" + URDU, encoding="utf-8")
            samples = list(iter_local_pairs(root))
            self.assertEqual(len(samples), 1)
            self.assertNotIn("\ufeff", samples[0].text_norm)

    def test_missing_directory_raises(self):
        from qalam_ocr.data.ingest import iter_local_pairs
        with self.assertRaises(FileNotFoundError):
            list(iter_local_pairs("/nonexistent/path"))


if __name__ == "__main__":
    unittest.main()


class RemoteImageTests(unittest.TestCase):
    """Datasets that store image *URLs* instead of bytes must still ingest."""

    def test_http_reference_is_fetched(self):
        import io as _io
        from unittest import mock

        from qalam_ocr.data.ingest import _to_image

        buffer = _io.BytesIO()
        text_image().save(buffer, format="PNG")
        payload = buffer.getvalue()

        class _Response:
            def __init__(self): self._buf = _io.BytesIO(payload)
            def read(self, n=-1): return self._buf.read(n)
            def __enter__(self): return self
            def __exit__(self, *exc): return False

        with mock.patch("qalam_ocr.data.ingest.urlopen", return_value=_Response()) as patched:
            image = _to_image("https://example.invalid/a.png")
        self.assertEqual(image.mode, "RGB")
        self.assertIn("https://example.invalid/a.png", patched.call_args[0][0].full_url)

    def test_non_http_scheme_is_refused(self):
        from qalam_ocr.data.ingest import _to_image
        with self.assertRaises(ValueError):
            _to_image("file:///etc/passwd")

    def test_oversized_remote_body_is_refused(self):
        from unittest import mock

        from qalam_ocr.data import ingest

        class _Response:
            def read(self, n=-1): return b"\x00" * (ingest._REMOTE_MAX_BYTES + 1)
            def __enter__(self): return self
            def __exit__(self, *exc): return False

        with mock.patch.object(ingest, "urlopen", return_value=_Response()):
            with self.assertRaises(ValueError):
                ingest._to_image("https://example.invalid/huge.png")


class PrefetchTests(unittest.TestCase):
    """Concurrent ingest must stay ordered and bounded."""

    def test_order_is_preserved(self):
        import time as _time

        from qalam_ocr.data.ingest import prefetch

        def slow(value):
            _time.sleep(0.01 * (5 - value))   # later items finish first
            return value * 2

        self.assertEqual(list(prefetch(slow, range(5), workers=5, window=8)),
                         [0, 2, 4, 6, 8])

    def test_bounded_window_does_not_consume_everything(self):
        from qalam_ocr.data.ingest import prefetch
        consumed: list[int] = []

        def source():
            for i in range(1000):
                consumed.append(i)
                yield i

        stream = prefetch(lambda v: v, source(), workers=1, window=8)
        next(stream)
        self.assertLess(len(consumed), 10)   # workers=1 -> lazily sequential

    def test_workers_one_is_sequential(self):
        from qalam_ocr.data.ingest import prefetch
        self.assertEqual(list(prefetch(str, [1, 2, 3], workers=1)), ["1", "2", "3"])


class CorpusTests(unittest.TestCase):
    """UPTI 2.0 is a text-only deposit; it feeds the renderer as a corpus."""

    def _zip(self, tmp: Path) -> Path:
        import zipfile
        path = Path(tmp) / "UPTI-2.zip"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("groundtruth/train/1.txt", "پہلی سطر ہے۔\n")
            zf.writestr("groundtruth/test/2.txt", "دوسری سطر ہے۔")
            zf.writestr("groundtruth/test/3.txt", "  مختصر  ")      # too short
            zf.writestr("groundtruth/test/notes.md", "ignored")
        return path

    def test_reads_both_splits_and_skips_noise(self):
        from qalam_ocr.data.corpora import iter_upti_zip
        with tempfile.TemporaryDirectory() as tmp:
            lines = list(iter_upti_zip(self._zip(tmp)))
        self.assertEqual(len(lines), 2)
        self.assertIn("دوسری سطر ہے۔", lines)

    def test_split_filter(self):
        from qalam_ocr.data.corpora import iter_upti_zip
        with tempfile.TemporaryDirectory() as tmp:
            lines = list(iter_upti_zip(self._zip(tmp), splits=("test",)))
        self.assertEqual(lines, ["دوسری سطر ہے۔"])

    def test_missing_archive_is_explicit(self):
        from qalam_ocr.data.corpora import iter_upti_zip
        with self.assertRaises(FileNotFoundError):
            list(iter_upti_zip("/nonexistent/UPTI-2.zip"))

    def test_write_corpus_dedupes(self):
        from qalam_ocr.data.corpora import write_corpus
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "corpus.txt"
            n = write_corpus(["الف", "الف", " ب ", ""], out)
            self.assertEqual(n, 2)
            self.assertEqual(out.read_text(encoding="utf-8"), "الف\nب\n")


class QaariSourceTests(unittest.TestCase):
    """The upstream model's own train/test split must stay separated by role."""

    def test_train_and_eval_entries_are_distinct_roles(self):
        from qalam_ocr.data.sources import get_source
        train = get_source("qaari_news")
        held_out = get_source("qaari_news_eval")
        self.assertEqual(train.role, "train")
        self.assertEqual(held_out.role, "benchmark")
        self.assertTrue(train.commercial_ok and held_out.commercial_ok)
        self.assertEqual([glob for _dir, glob in train.dir_patterns], ["train-*.parquet"])
        self.assertEqual([glob for _dir, glob in held_out.dir_patterns], ["test-*.parquet"])
        self.assertNotEqual(train.dir_patterns, held_out.dir_patterns)

    def test_held_out_split_cannot_enter_training(self):
        from qalam_ocr.data.build_shards import training_allowed
        from qalam_ocr.data.schema import Sample
        sample = Sample(text=URDU, text_norm=normalize(URDU), image=text_image(),
                        source="qaari_news_eval", split_group="g")
        self.assertEqual(training_allowed(sample), (False, "role:benchmark"))


class IngestReportTests(unittest.TestCase):
    def test_report_without_qa_stats_is_initialised(self):
        # Regression: a manually built IngestReport used to pass qa=None into the
        # ingest loop and crash on the first sample.
        from qalam_ocr.data.ingest import IngestReport
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text(URDU, encoding="utf-8")
            text_image().save(root / "a.png")
            report = IngestReport("local")
            samples = list(iter_local_pairs(root, report=report))
        self.assertEqual(len(samples), 1)
        self.assertIsNotNone(report.qa)
        self.assertEqual(report.samples, 1)
