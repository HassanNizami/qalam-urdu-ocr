"""Tests for the synthetic generator and the data CLI."""

from __future__ import annotations

import json
import tempfile
import traceback
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from conftest import requires_fonts
from PIL import Image, ImageDraw

from qalam_ocr.data import generate
from qalam_ocr.data.corpora import BUILTIN_SENTENCES, corpus_stats, iter_texts
from qalam_ocr.data.fonts import FONTS
from qalam_ocr.data.generate import SyntheticPlan, generate_synthetic
from qalam_ocr.data.provenance import corpus_digest
from qalam_ocr.data.qa import QaStats
from qalam_ocr.data.render import RenderedItem, RenderError, RenderStyle
from qalam_ocr.data.splits import Manifest

# Synthetic fixture text, not loaded content: one U+0627 that passes label QA.
POOL_TEXT = "\u0627"


def fake_item(*_args, is_blank: bool = False) -> RenderedItem:
    """A deterministic in-memory stand-in for a render; no text or font rendering.

    Accepts and ignores the _render_one arguments; *is_blank* makes a degenerate
    image that the image-QA gate rejects.
    """
    image = Image.new("RGB", (64, 32), "white")
    if not is_blank:
        ImageDraw.Draw(image).rectangle([8, 8, 48, 24], fill="black")
    return RenderedItem(image=image, text=POOL_TEXT, meta={"layout": "fake"})


def _other_font_key(font_key: str) -> str:
    return next(key for key in FONTS if key != font_key)


def _json_strings(value):
    """Yield every string, including keys, from a JSON-like structure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _json_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _json_strings(item)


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


class AttemptExhaustionTests(unittest.TestCase):
    """Exhaustion must fail loudly; no fonts, rendering, corpora or output writes."""

    def _generate(self, count: int, render_one) -> tuple[list, int]:
        # ``resolved_fonts`` bypasses the font registry. ``random_style`` also validates
        # font keys, so it is faked too and never touches a font file; ``_render_one``
        # is the only rendering surface, faked in memory.
        font = next(iter(FONTS))
        plan = SyntheticPlan(count=count, seed=1234, max_attempts=1,
                             degrade_probability=0.0, layouts=[("line", 1.0)])
        with mock.patch.object(SyntheticPlan, "resolved_fonts",
                               return_value=["dummy-font"]), \
                mock.patch.object(generate, "random_style",
                                  return_value=RenderStyle(font_key=font)), \
                mock.patch.object(generate, "_render_one", side_effect=render_one) as fake:
            samples = list(generate_synthetic(plan, pool=[POOL_TEXT]))
        return samples, fake.call_count

    def test_exhaustion_raises_after_fifty_one_attempts(self):
        calls: list[int] = []

        def always_fails(*_args):
            calls.append(1)
            raise RenderError("fake renderer failure")

        with self.assertRaises(RenderError) as caught:
            self._generate(1, always_fails)
        self.assertEqual(len(calls), 51)
        message = str(caught.exception)
        for expected in ("requested=1", "produced=0", "attempts=51"):
            self.assertIn(expected, message)
        self.assertNotIn(POOL_TEXT, message)

    def test_partial_production_exhaustion_raises(self):
        calls: list[int] = []

        def first_ok_then_fails(*_args):
            calls.append(1)
            if len(calls) == 1:
                return fake_item()
            raise RenderError("fake renderer failure")

        with self.assertRaises(RenderError) as caught:
            self._generate(2, first_ok_then_fails)
        self.assertEqual(len(calls), 52)
        message = str(caught.exception)
        for expected in ("requested=2", "produced=1", "attempts=52"):
            self.assertIn(expected, message)
        self.assertNotIn(POOL_TEXT, message)

    def test_image_qa_skip_exhaustion_raises(self):
        # Degenerate images are skipped without raising; that path must exhaust too.
        calls: list[int] = []

        def always_blank(*_args):
            calls.append(1)
            return fake_item(is_blank=True)

        with self.assertRaises(RenderError) as caught:
            self._generate(1, always_blank)
        self.assertEqual(len(calls), 51)
        message = str(caught.exception)
        for expected in ("requested=1", "produced=0", "attempts=51"):
            self.assertIn(expected, message)
        self.assertNotIn(POOL_TEXT, message)

    def test_count_zero_returns_empty_without_rendering(self):
        def never_called(*_args):
            raise AssertionError("the renderer must not run for count=0")

        samples, call_count = self._generate(0, never_called)
        self.assertEqual(samples, [])
        self.assertEqual(call_count, 0)

    def test_fake_runs_are_deterministic(self):
        first, first_calls = self._generate(3, fake_item)
        second, second_calls = self._generate(3, fake_item)
        self.assertEqual((first_calls, second_calls), (3, 3))
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 3)
        self.assertEqual([s.text_norm for s in first], [s.text_norm for s in second])
        for left, right in zip(first, second, strict=True):
            self.assertEqual(left.image.size, right.image.size)
            self.assertEqual(left.image.mode, right.image.mode)
            self.assertEqual(left.image.tobytes(), right.image.tobytes())


class ProvenanceTests(unittest.TestCase):
    """Corpus/font provenance metadata; no fonts, files or real rendering."""

    font_key = next(iter(FONTS))
    other_font_key = _other_font_key(font_key)

    def _plan(self, count: int, seed: int) -> SyntheticPlan:
        return SyntheticPlan(count=count, seed=seed, max_attempts=1,
                             degrade_probability=0.0, layouts=[("line", 1.0)])

    @contextmanager
    def _patched(self, font_key=None, render=fake_item):
        font = font_key or self.font_key
        # Same no-font surfaces as AttemptExhaustionTests: registry, style and
        # renderer are all faked, so no font file or real rendering is touched.
        with mock.patch.object(SyntheticPlan, "resolved_fonts",
                               return_value=["dummy-font"]), \
                mock.patch.object(generate, "random_style",
                                  return_value=RenderStyle(font_key=font)), \
                mock.patch.object(generate, "_render_one",
                                  side_effect=render) as fake:
            yield fake

    @contextmanager
    def _patched_styles(self, style_keys):
        keys = list(style_keys)
        selected: list[str] = []

        def choose_style(*_args, **_kwargs):
            key = keys[len(selected) % len(keys)]
            selected.append(key)
            return RenderStyle(font_key=key)

        with mock.patch.object(SyntheticPlan, "resolved_fonts",
                               return_value=["dummy-font"]), \
                mock.patch.object(generate, "random_style",
                                  side_effect=choose_style), \
                mock.patch.object(generate, "_render_one",
                                  side_effect=fake_item) as fake:
            yield fake, selected

    def _samples(self, count: int, pool: list[str], *, seed: int = 1234,
                 font_key=None) -> list:
        with self._patched(font_key) as fake:
            samples = list(generate_synthetic(self._plan(count, seed), pool=pool))
        self.assertEqual(fake.call_count, count)
        return samples

    def _samples_with_renderer(self, count: int, pool, render, *,
                               seed: int = 1234) -> list:
        with self._patched(render=render) as fake:
            samples = list(generate_synthetic(self._plan(count, seed), pool=pool))
        self.assertEqual(fake.call_count, count)
        return samples

    def _expected(self, pool: list[str], seed: int,
                  font_key=None) -> dict[str, object]:
        corpus = corpus_digest(pool)
        return {
            "generator_schema_version": "qalam-generate-synthetic/v1",
            "plan_seed": seed,
            "corpus_schema_version": corpus.schema_version,
            "corpus_sha256": corpus.sha256,
            "corpus_document_count": corpus.document_count,
            "corpus_codepoint_count": corpus.codepoint_count,
            "corpus_utf8_byte_count": corpus.utf8_byte_count,
            "font_sha256": FONTS[font_key or self.font_key].sha256,
        }

    def test_exact_provenance_fields(self):
        pool = [POOL_TEXT, "ab"]
        expected = self._expected(pool, 2026)
        self.assertEqual(
            expected["corpus_sha256"],
            "aad7df814c741fe1b1e2064d8ad4366d1792424a2ac1d9a81043ca6cda885478")
        self.assertEqual(generate.__all__,
                         ["SyntheticPlan", "generate_synthetic", "LAYOUT_WEIGHTS"])
        for sample in self._samples(2, pool, seed=2026):
            self.assertEqual({key: sample.meta[key] for key in expected}, expected)
            self.assertIs(type(sample.meta["plan_seed"]), int)

    def test_manifest_retains_scalars_and_redacts_source_text(self):
        pool = [POOL_TEXT, "ab"]
        expected = self._expected(pool, 7)
        samples = self._samples(2, pool, seed=7)
        for sample in samples:
            manifest_meta = sample.to_manifest("train")["meta"]
            self.assertEqual({key: manifest_meta[key] for key in expected}, expected)
            emitted = set(_json_strings(sample.meta))
            self.assertNotIn(POOL_TEXT, emitted)
            self.assertNotIn("ab", emitted)
        payload = Manifest.from_samples(samples).to_jsonl()
        entries = [json.loads(line) for line in payload.splitlines() if line]
        self.assertEqual(len(entries), 2)
        for entry in entries:
            self.assertEqual({key: entry["meta"][key] for key in expected}, expected)
            self.assertNotIn("documents", entry["meta"])
            emitted = set(_json_strings(entry))
            self.assertNotIn(POOL_TEXT, emitted)
            self.assertNotIn("ab", emitted)

    def test_pool_identity_changes_digest_without_text_leak(self):
        first = self._samples(2, [POOL_TEXT, "ab"], seed=42)
        second = self._samples(2, ["ab", POOL_TEXT], seed=42)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 2)
        self.assertEqual(len({sample.meta["corpus_sha256"] for sample in first}), 1)
        self.assertNotEqual(first[0].meta["corpus_sha256"],
                            second[0].meta["corpus_sha256"])
        self.assertEqual(
            {sample.meta["corpus_document_count"] for sample in first + second},
            {2})
        for sample in first + second:
            emitted = set(_json_strings(sample.meta))
            self.assertNotIn(POOL_TEXT, emitted)
            self.assertNotIn("ab", emitted)

    def test_same_seed_is_deterministic_and_seed_changes_plan_seed(self):
        pool = [POOL_TEXT, "ab"]
        first = self._samples(3, pool, seed=11)
        second = self._samples(3, pool, seed=11)
        self.assertEqual([sample.meta for sample in first],
                         [sample.meta for sample in second])
        self.assertEqual([sample.text_norm for sample in first],
                         [sample.text_norm for sample in second])
        self.assertEqual([sample.image.tobytes() for sample in first],
                         [sample.image.tobytes() for sample in second])
        changed = self._samples(3, pool, seed=12)
        self.assertEqual({sample.meta["plan_seed"] for sample in first}, {11})
        self.assertEqual({sample.meta["plan_seed"] for sample in changed}, {12})
        self.assertEqual({sample.meta["corpus_sha256"] for sample in changed},
                         {first[0].meta["corpus_sha256"]})

    def test_invalid_surrogate_fails_closed_before_render(self):
        sentinel = "SECRET-SOURCE-DOCUMENT"
        bad = chr(0xD800)
        with self._patched() as fake:
            with self.assertRaises(ValueError) as caught:
                list(generate_synthetic(self._plan(1, 5), pool=[sentinel, bad]))
        self.assertEqual(fake.call_count, 0)
        exc = caught.exception
        self.assertIsNone(exc.__cause__)
        self.assertIsNone(exc.__context__)
        self.assertEqual(exc.args, ("document at index 1 is not valid UTF-8",))
        self.assertNotIn(sentinel, str(exc))
        self.assertNotIn(sentinel, repr(exc))
        self.assertNotIn(bad, str(exc))
        self.assertNotIn(bad, repr(exc))
        visible = "".join(traceback.format_exception(
            type(exc), exc, exc.__traceback__))
        self.assertNotIn(sentinel, visible)

    def test_empty_pool_fails_closed_before_render(self):
        with self._patched() as fake:
            with self.assertRaises(ValueError) as caught:
                list(generate_synthetic(self._plan(1, 5), pool=[]))
        self.assertEqual(fake.call_count, 0)
        exc = caught.exception
        self.assertEqual(exc.args, ("corpus must contain at least one document",))
        self.assertIsNone(exc.__cause__)
        self.assertIsNone(exc.__context__)

    def test_zero_count_with_empty_pool_is_compatible(self):
        for count in (0, -1):
            with self.subTest(count=count):
                with self._patched() as fake:
                    samples = list(generate_synthetic(self._plan(count, 5), pool=[]))
                self.assertEqual(samples, [])
                self.assertEqual(fake.call_count, 0)

    def test_single_pass_generator_and_iterator_pools_match_list_pool(self):
        pool = [POOL_TEXT, "ab", "abc"]
        baseline = self._samples(3, pool, seed=2026)

        seen: list[str] = []
        rendered_pools: list[list[str]] = []

        def source():
            for text in pool:
                seen.append(text)
                yield text

        def record(layout, rng, style, texts):
            self.assertEqual(list(texts), pool)
            rendered_pools.append(list(texts))
            return fake_item()

        generator = source()
        samples = self._samples_with_renderer(3, generator, record, seed=2026)
        self.assertEqual(seen, pool)
        self.assertEqual(rendered_pools, [pool] * 3)
        self.assertEqual(list(generator), [])
        self.assertEqual([sample.meta for sample in samples],
                         [sample.meta for sample in baseline])
        self.assertEqual([sample.text_norm for sample in samples],
                         [sample.text_norm for sample in baseline])
        self.assertEqual([sample.image.tobytes() for sample in samples],
                         [sample.image.tobytes() for sample in baseline])

        class CountingIterator:
            def __init__(self, items):
                self._items = iter(items)
                self.iter_calls = 0
                self.next_calls = 0

            def __iter__(self):
                self.iter_calls += 1
                return self

            def __next__(self):
                self.next_calls += 1
                return next(self._items)

        rendered_pools.clear()
        iterator = CountingIterator(pool)
        iterator_samples = self._samples_with_renderer(3, iterator, record, seed=2026)
        self.assertEqual(iterator.iter_calls, 1)
        self.assertEqual(iterator.next_calls, len(pool) + 1)
        self.assertEqual(rendered_pools, [pool] * 3)
        self.assertEqual(list(iterator), [])
        self.assertEqual([sample.meta for sample in iterator_samples],
                         [sample.meta for sample in baseline])
        self.assertEqual([sample.text_norm for sample in iterator_samples],
                         [sample.text_norm for sample in baseline])
        self.assertEqual([sample.image.tobytes() for sample in iterator_samples],
                         [sample.image.tobytes() for sample in baseline])

    def test_multi_font_styles_bind_each_sample_and_share_corpus(self):
        pool = [POOL_TEXT, "ab"]
        keys = [self.font_key, self.other_font_key]
        with self._patched_styles(keys) as (fake, selected):
            samples = list(generate_synthetic(self._plan(4, 2026), pool=pool))
        self.assertEqual(fake.call_count, 4)
        self.assertEqual(len(samples), 4)
        self.assertEqual(selected, keys * 2)
        self.assertEqual(len({sample.meta["font_sha256"] for sample in samples}), 2)
        corpus = corpus_digest(pool)
        for sample, key in zip(samples, selected, strict=True):
            self.assertEqual(sample.meta["font_sha256"], FONTS[key].sha256)
            self.assertEqual(sample.meta["corpus_sha256"], corpus.sha256)
            self.assertEqual(sample.meta["corpus_document_count"],
                             corpus.document_count)
            self.assertEqual(sample.meta["corpus_codepoint_count"],
                             corpus.codepoint_count)
            self.assertEqual(sample.meta["corpus_utf8_byte_count"],
                             corpus.utf8_byte_count)

    def test_counts_are_exact_ints_and_documents_are_absent(self):
        pool = [POOL_TEXT, "ab"]
        samples = self._samples(2, pool, seed=2026)
        count_fields = (
            "plan_seed",
            "corpus_document_count",
            "corpus_codepoint_count",
            "corpus_utf8_byte_count",
        )
        for sample in samples:
            for field in count_fields:
                self.assertIs(type(sample.meta[field]), int, field)
            self.assertNotIn("documents", sample.meta)
        payload = Manifest.from_samples(samples).to_jsonl()
        entries = [json.loads(line) for line in payload.splitlines() if line]
        self.assertEqual(len(entries), 2)
        for entry in entries:
            for field in count_fields:
                self.assertIs(type(entry["meta"][field]), int, field)
            self.assertNotIn("documents", entry["meta"])
            self.assertNotIn("documents", entry)
        self.assertNotIn("documents", payload)

    def test_font_hash_binds_to_selected_registry_entry(self):
        info = FONTS[self.other_font_key]
        samples = self._samples(2, [POOL_TEXT], font_key=self.other_font_key)
        for sample in samples:
            self.assertEqual(sample.meta["font_sha256"], info.sha256)
            self.assertNotEqual(sample.meta["font_sha256"], info.file_name)
            self.assertNotEqual(sample.meta["font_sha256"], info.key)
            self.assertNotEqual(sample.meta["font_sha256"], "dummy-font")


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
