"""Tests for the synthetic generator and the data CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from conftest import requires_fonts

from qalam_ocr.data.corpora import BUILTIN_SENTENCES, corpus_stats, iter_texts
from qalam_ocr.data.generate import SyntheticPlan, generate_synthetic
from qalam_ocr.data.qa import QaStats


class CorpusTests(unittest.TestCase):
    def test_builtin_pool_is_urdu(self):
        stats = corpus_stats(BUILTIN_SENTENCES)
        self.assertGreater(stats["documents"], 10)
        self.assertGreater(stats["unique_characters"], 25)

    def test_iter_texts_defaults_to_builtin(self):
        texts = list(iter_texts())
        self.assertEqual(texts, list(BUILTIN_SENTENCES))

    def test_iter_texts_honours_limit(self):
        self.assertEqual(len(list(iter_texts(BUILTIN_SENTENCES, limit=5))), 5)

    def test_iter_texts_reads_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_text("\n".join(BUILTIN_SENTENCES[:4]), encoding="utf-8")
            texts = list(iter_texts(path))
            self.assertEqual(len(texts), 4)

    def test_missing_corpus_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            list(iter_texts("/nonexistent/corpus.txt"))


@requires_fonts
class GenerateTests(unittest.TestCase):
    def _samples(self, count: int = 6, seed: int = 0, **kwargs):
        plan = SyntheticPlan(count=count, seed=seed, **kwargs)
        return list(generate_synthetic(plan))

    def test_generates_requested_count(self):
        self.assertEqual(len(self._samples(5)), 5)

    def test_samples_pass_qa(self):
        for sample in self._samples(4):
            self.assertIsNotNone(sample.qa)
            self.assertFalse(sample.qa.blocking)

    def test_labels_are_canonical(self):
        import unicodedata

        from qalam_ocr.normalization import EVAL, normalize
        for sample in self._samples(4):
            self.assertEqual((sample.text_norm,
                              unicodedata.normalize("NFC", sample.text_norm)),
                             (normalize(sample.text_norm, EVAL), sample.text_norm))

    def test_same_seed_reproduces_bytes(self):
        first = self._samples(3, seed=11)
        second = self._samples(3, seed=11)
        self.assertEqual([s.image.tobytes() for s in first],
                         [s.image.tobytes() for s in second])
        self.assertEqual([s.text_norm for s in first], [s.text_norm for s in second])

    def test_different_seeds_differ(self):
        first = self._samples(3, seed=1)
        second = self._samples(3, seed=2)
        self.assertNotEqual([s.text_norm for s in first], [s.text_norm for s in second])

    def test_split_groups_follow_text_not_sample(self):
        samples = self._samples(30, seed=5)
        by_group: dict[str, set[str]] = {}
        for sample in samples:
            by_group.setdefault(sample.split_group, set()).add(sample.text_norm)
        for group, texts in by_group.items():
            self.assertEqual(len(texts), 1, f"{group} mixes {len(texts)} texts")

    def test_layout_filter_is_respected(self):
        samples = self._samples(6, seed=3, layouts=[("table", 1.0)])
        self.assertEqual({s.meta["layout"] for s in samples}, {"table"})

    def test_degradation_can_be_disabled(self):
        samples = self._samples(3, seed=4, degrade_probability=0.0)
        self.assertTrue(all(s.meta["degradation"] is None for s in samples))

    def test_stats_track_generated_and_skipped(self):
        stats = QaStats()
        list(generate_synthetic(SyntheticPlan(count=4, seed=9), stats=stats))
        data = stats.to_dict()
        self.assertEqual(data["kept"], 4)
        self.assertGreaterEqual(data["images_dropped"], 0)

    def test_font_subset_is_used(self):
        from qalam_ocr.data.fonts import available_fonts
        font = available_fonts()[0]
        samples = self._samples(4, seed=6, fonts=[font])
        self.assertEqual({s.meta["font"] for s in samples}, {font})

    def test_variety_of_layouts_appears(self):
        samples = self._samples(20, seed=8)
        layouts = Counter(s.meta["layout"] for s in samples)
        self.assertGreaterEqual(len(layouts), 3, layouts)

    def test_unknown_font_raises(self):
        plan = SyntheticPlan(count=1, fonts=["does-not-exist"])
        with self.assertRaises(KeyError):
            list(generate_synthetic(plan))


class CliTests(unittest.TestCase):
    def test_ingest_limit_defaults_to_whole_source(self):
        # A silent 100-row cap once truncated a "full" eval-set ingest.
        from qalam_ocr.data.cli import build_parser
        args = build_parser().parse_args(["ingest", "unb", "--out", "/tmp/x"])
        self.assertIsNone(args.limit)

    def test_parser_builds(self):
        from qalam_ocr.data.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["sources"])
        self.assertEqual(args.command, "sources")

    def test_sources_command_lists_registry(self):
        from qalam_ocr.data.cli import main
        self.assertEqual(main(["sources", "--json"]), 0)

    def test_stats_command_without_manifest_fails_cleanly(self):
        from qalam_ocr.data.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["stats", tmp]), 2)

    @requires_fonts
    def test_generate_command_writes_dataset(self):
        from qalam_ocr.data.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            code = main(["generate", "--count", "4", "--out", tmp,
                         "--layouts", "line", "table"])
            self.assertEqual(code, 0)
            root = Path(tmp)
            self.assertTrue((root / "manifest.jsonl").exists())
            self.assertTrue((root / "labels").exists())
            manifest = [json.loads(line) for line
                        in (root / "manifest.jsonl").read_text().splitlines() if line]
            self.assertEqual(len(manifest), 4)
            images = list(root.glob("*/*.png"))
            self.assertEqual(len(images), 4)

    @requires_fonts
    def test_verify_command_roundtrip(self):
        from qalam_ocr.data.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["generate", "--count", "3", "--out", tmp]), 0)
            self.assertEqual(main(["verify", str(Path(tmp) / "manifest.jsonl")]), 0)


if __name__ == "__main__":
    unittest.main()
