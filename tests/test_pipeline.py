"""Tests for the page pipeline using the deterministic echo backend."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from PIL import Image, ImageDraw

from qalam_ocr.engine import (
    BackendUnavailable,
    EchoBackend,
    OcrResult,
    PagePipeline,
    build_backend,
    render_output,
)
from qalam_ocr.engine.backend import TransformersBackend

try:  # torch ships with the optional [transformers] extra, not with core
    import torch
except ImportError:  # pragma: no cover - core install
    torch = None


def two_column_page(width: int = 700, height: int = 420) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for x0 in (40, width - 40 - 220):
        y = 40
        for _ in range(3):
            draw.rectangle([x0, y, x0 + 220, y + 22], fill="black")
            y += 48
    return image


class RecordingBackend:
    """Echo backend that records how many images each call received.

    Deliberately has no ``generate_scored``: it stands in for a backend (or a
    third-party adapter) that cannot report confidence.
    """

    name = "recording"

    def __init__(self) -> None:
        self.calls: list[int] = []

    def generate(self, images, prompt):
        self.calls.append(len(images))
        return [f"[rec {img.width}x{img.height}]" for img in images]

    def describe(self):
        return {"backend": self.name}


class ScoredBackend:
    """Backend implementing the optional ``generate_scored`` extension.

    Scores are handed out in call order from a fixed table, so a test can assert
    exactly which region received which confidence.
    """

    name = "scored"

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.issued = 0

    def generate(self, images, prompt):
        return [f"[scored {img.width}x{img.height}]" for img in images]

    def generate_scored(self, images, prompt):
        texts = self.generate(images, prompt)
        pairs = []
        for text in texts:
            score = self.scores[self.issued % len(self.scores)]
            self.issued += 1
            pairs.append((text, score))
        return pairs

    def describe(self):
        return {"backend": self.name}


class PipelineDirectTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = PagePipeline(EchoBackend())

    def test_direct_mode_single_block(self):
        result = self.pipeline.run(Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertIsInstance(result, OcrResult)
        self.assertEqual(result.resolved_mode, "direct")
        self.assertEqual(len(result.blocks), 1)
        self.assertIn("[echo", result.text)

    def test_direct_block_covers_whole_image(self):
        result = self.pipeline.run(Image.new("RGB", (320, 90), "white"), mode="direct")
        self.assertEqual(result.blocks[0].bbox, (0, 0, 320, 90))

    def test_preprocessing_metadata_present(self):
        result = self.pipeline.run(Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertIn("deskew_angle", result.preprocessing)
        self.assertIn("upscale_factor", result.preprocessing)

    def test_no_normalize_keeps_raw_output(self):
        result = self.pipeline.run(
            Image.new("RGB", (300, 80), "white"), mode="direct", normalize_output=False)
        self.assertEqual(result.text, result.raw_text)

    def test_processing_time_recorded(self):
        result = self.pipeline.run(Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertGreaterEqual(result.processing_ms, 0)

    def test_backend_metadata_embedded(self):
        result = self.pipeline.run(Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertEqual(result.backend["backend"], "echo")


class FormattingBackend:
    """Backend emitting text with correctable punctuation/whitespace spacing."""

    name = "formatting"

    def __init__(self, text: str = "سلام  ،دنیا") -> None:
        self.text = text

    def generate(self, images, prompt):
        return [self.text for _ in images]

    def describe(self):
        return {"backend": self.name}


class PipelineFormattingTests(unittest.TestCase):
    def test_format_output_cleans_text_and_keeps_raw(self):
        pipeline = PagePipeline(FormattingBackend())
        image = Image.new("RGB", (300, 80), "white")
        plain = pipeline.run(image, mode="direct", normalize_output=False)
        self.assertEqual(plain.text, "سلام  ،دنیا")
        self.assertFalse(plain.formatting["format_output"])
        cleaned = pipeline.run(
            image, mode="direct", normalize_output=False, format_output=True)
        self.assertEqual(cleaned.text, "سلام، دنیا")
        self.assertEqual(cleaned.raw_text, "سلام  ،دنیا")
        self.assertTrue(cleaned.formatting["changed"])
        self.assertEqual(cleaned.blocks[0].raw_text, "سلام  ،دنیا")
        self.assertEqual(cleaned.blocks[0].text, "سلام، دنیا")

    def test_format_output_in_columns_mode(self):
        pipeline = PagePipeline(FormattingBackend())
        result = pipeline.run(
            two_column_page(), mode="columns", normalize_output=False, format_output=True)
        self.assertEqual(result.formatting["changed_blocks"], 6)
        self.assertTrue(all(block.text == "سلام، دنیا" for block in result.blocks))
        self.assertTrue(all(block.raw_text == "سلام  ،دنیا" for block in result.blocks))

    def test_to_dict_includes_formatting(self):
        result = PagePipeline(FormattingBackend()).run(
            Image.new("RGB", (300, 80), "white"), mode="direct", format_output=True)
        self.assertIn("formatting", result.to_dict())


class PipelineColumnsTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = PagePipeline(EchoBackend())

    def test_columns_mode_segments_page(self):
        result = self.pipeline.run(two_column_page(), mode="columns")
        self.assertEqual(result.resolved_mode, "columns")
        self.assertEqual(len(result.blocks), 6)

    def test_blocks_carry_bboxes_and_order(self):
        result = self.pipeline.run(two_column_page(), mode="columns")
        self.assertEqual([b.order for b in result.blocks], list(range(6)))
        for block in result.blocks:
            self.assertIsNotNone(block.bbox)
            self.assertEqual(len(block.bbox), 4)

    def test_multi_column_reported(self):
        result = self.pipeline.run(two_column_page(), mode="columns")
        self.assertTrue(result.preprocessing["is_multi_column"])
        self.assertEqual(result.preprocessing["columns"], 2)

    def test_direct_first_block_is_rightmost(self):
        page = two_column_page()
        result = self.pipeline.run(page, mode="columns")
        self.assertGreater(result.blocks[0].bbox[0], page.width / 2)

    def test_batch_size_is_respected(self):
        backend = RecordingBackend()
        pipeline = PagePipeline(backend, batch_size=4)
        pipeline.run(two_column_page(), mode="columns")
        self.assertEqual(backend.calls, [4, 2])

    def test_blank_page_falls_back_gracefully(self):
        result = self.pipeline.run(Image.new("RGB", (400, 300), "white"), mode="columns")
        self.assertEqual(len(result.blocks), 1)
        self.assertIn("note", result.preprocessing)

    def test_auto_resolves_multicolumn(self):
        result = self.pipeline.run(two_column_page(), mode="auto")
        self.assertEqual(result.resolved_mode, "columns")

    def test_auto_keeps_small_line_direct(self):
        result = self.pipeline.run(Image.new("RGB", (400, 60), "white"), mode="auto")
        self.assertEqual(result.resolved_mode, "direct")

    def test_auto_keeps_inked_line_crop_direct(self):
        from PIL import ImageDraw

        image = Image.new("RGB", (128, 32), "white")
        draw = ImageDraw.Draw(image)
        for x in (8, 32, 56, 80, 104):
            draw.rectangle([x, 8, x + 10, 24], fill="black")
        result = self.pipeline.run(image, mode="auto")
        self.assertEqual(result.resolved_mode, "direct")
        self.assertEqual(len(result.blocks), 1)

    def test_tall_single_column_page_uses_columns(self):
        tall = Image.new("RGB", (500, 2000), "white")
        draw = ImageDraw.Draw(tall)
        for y in range(40, 1900, 60):
            draw.rectangle([40, y, 460, y + 24], fill="black")
        result = self.pipeline.run(tall, mode="auto")
        self.assertEqual(result.resolved_mode, "columns")


class ResultSerializationTests(unittest.TestCase):
    def test_to_dict_shape(self):
        result = PagePipeline(EchoBackend()).run(two_column_page(), mode="columns")
        data = result.to_dict()
        for key in ("text", "blocks", "resolved_mode", "backend", "processing_ms"):
            self.assertIn(key, data)
        self.assertEqual(data["block_count"], len(data["blocks"]))

    def test_json_lines_render_is_valid_json(self):
        import json
        result = PagePipeline(EchoBackend()).run(
            two_column_page(), mode="columns", output_format="json_lines")
        parsed = json.loads(render_output(result))
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 6)

    def test_prompt_matches_requested_format(self):
        pipeline = PagePipeline(EchoBackend())
        text_result = pipeline.run(Image.new("RGB", (300, 80), "white"), output_format="text")
        md_result = pipeline.run(Image.new("RGB", (300, 80), "white"), output_format="markdown")
        self.assertNotEqual(text_result.prompt, md_result.prompt)

    def test_custom_instruction_overrides_prompt(self):
        result = PagePipeline(EchoBackend()).run(
            Image.new("RGB", (300, 80), "white"), instruction="read this")
        self.assertEqual(result.prompt, "read this")


class PipelineConfidenceTests(unittest.TestCase):
    """Per-region confidence plus page-level abstention."""

    def test_echo_backend_is_certain(self):
        result = PagePipeline(EchoBackend()).run(
            Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertEqual(result.confidence, 1.0)
        self.assertEqual(result.blocks[0].confidence, 1.0)
        self.assertFalse(result.abstained)
        self.assertIsNone(result.abstain_threshold)

    def test_backend_without_scoring_reports_unknown_confidence(self):
        result = PagePipeline(RecordingBackend()).run(
            Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertIsNone(result.confidence)
        self.assertIsNone(result.blocks[0].confidence)
        self.assertFalse(result.abstained)

    def test_scored_backend_surfaces_direct_confidence(self):
        pipeline = PagePipeline(ScoredBackend([0.72]))
        result = pipeline.run(Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertAlmostEqual(result.blocks[0].confidence, 0.72)
        self.assertAlmostEqual(result.confidence, 0.72)

    def test_columns_mode_scores_each_region(self):
        scores = [0.91, 0.85, 0.33, 0.96, 0.78, 0.64]
        pipeline = PagePipeline(ScoredBackend(scores))
        result = pipeline.run(two_column_page(), mode="columns")
        self.assertEqual([b.confidence for b in result.blocks], scores)

    def test_result_confidence_is_minimum_over_regions(self):
        scores = [0.91, 0.85, 0.33, 0.96, 0.78, 0.64]
        pipeline = PagePipeline(ScoredBackend(scores))
        result = pipeline.run(two_column_page(), mode="columns")
        self.assertAlmostEqual(result.confidence, 0.33)

    def test_page_abstains_below_threshold(self):
        pipeline = PagePipeline(ScoredBackend([0.9, 0.6, 0.2, 0.9, 0.9, 0.9]))
        result = pipeline.run(
            two_column_page(), mode="columns", abstain_threshold=0.5)
        self.assertTrue(result.abstained)
        self.assertEqual(result.abstain_threshold, 0.5)

    def test_page_does_not_abstain_above_threshold(self):
        pipeline = PagePipeline(ScoredBackend([0.9, 0.8, 0.7]))
        result = pipeline.run(two_column_page(), mode="columns", abstain_threshold=0.5)
        self.assertFalse(result.abstained)
        self.assertAlmostEqual(result.confidence, 0.7)

    def test_threshold_without_scores_never_abstains(self):
        result = PagePipeline(RecordingBackend()).run(
            Image.new("RGB", (300, 80), "white"), mode="direct", abstain_threshold=0.9)
        self.assertIsNone(result.confidence)
        self.assertFalse(result.abstained)
        self.assertEqual(result.abstain_threshold, 0.9)

    def test_unusable_scores_become_unknown(self):
        result = PagePipeline(ScoredBackend([float("nan")])).run(
            Image.new("RGB", (300, 80), "white"), mode="direct")
        self.assertIsNone(result.confidence)

    def test_miscounted_score_list_is_rejected(self):
        class ShortScoredBackend(ScoredBackend):
            def generate_scored(self, images, prompt):
                return [(text, 0.5) for text in self.generate(images, prompt)][:-1]

        with self.assertRaises(ValueError):
            PagePipeline(ShortScoredBackend([0.5])).run(
                Image.new("RGB", (300, 80), "white"), mode="direct")

    def test_to_dict_includes_confidence_fields(self):
        pipeline = PagePipeline(ScoredBackend([0.4]))
        data = pipeline.run(
            Image.new("RGB", (300, 80), "white"), mode="direct",
            abstain_threshold=0.5).to_dict()
        self.assertAlmostEqual(data["confidence"], 0.4)
        self.assertTrue(data["abstained"])
        self.assertEqual(data["abstain_threshold"], 0.5)
        self.assertAlmostEqual(data["blocks"][0]["confidence"], 0.4)

    def test_to_dict_keeps_unknown_confidence_as_none(self):
        data = PagePipeline(RecordingBackend()).run(
            Image.new("RGB", (300, 80), "white"), mode="direct").to_dict()
        self.assertIn("confidence", data)
        self.assertIsNone(data["confidence"])
        self.assertFalse(data["abstained"])
        self.assertIsNone(data["blocks"][0]["confidence"])


@unittest.skipUnless(torch is not None, "torch not installed (optional dependency)")
class TransformersScoringTests(unittest.TestCase):
    """The scored path derives confidence from generation scores, CPU-only.

    No model is loaded and nothing is downloaded: a stand-in object supplies the
    ``sequences``/``scores`` pair that ``model.generate(..., output_scores=True)``
    would return, so only the confidence arithmetic is under test.
    """

    def setUp(self):
        self.backend = TransformersBackend(model_id="test/model")
        self.backend._torch = torch  # bypass lazy loading; no weights needed

    def output(self, step_scores, generated_tokens=(1, 3, 0), prompt_len=2):
        tokens = torch.tensor([[5, 6, *generated_tokens]])
        return SimpleNamespace(sequences=tokens, scores=tuple(step_scores)), prompt_len

    def test_uniform_logits_give_one_over_vocab(self):
        step = torch.zeros(1, 4)
        generated, prompt_len = self.output([step, step, step])
        self.assertAlmostEqual(self.backend._score(generated, prompt_len), 0.25, places=6)

    def test_confident_tokens_give_high_confidence(self):
        # Step 0 predicts the first generated token, which is 1.
        step = torch.tensor([[0.0, 12.0, 0.0, 0.0]])
        generated, prompt_len = self.output([step])
        confidence = self.backend._score(generated, prompt_len)
        self.assertGreater(confidence, 0.99)
        self.assertLessEqual(confidence, 1.0)

    def test_confidence_is_the_geometric_mean_over_tokens(self):
        peaked = torch.tensor([[0.0, 12.0, 0.0, 0.0]])  # token 1, nearly certain
        flat = torch.zeros(1, 4)  # uniform 1/4 for token 3
        generated, prompt_len = self.output([peaked, flat])
        confidence = self.backend._score(generated, prompt_len)
        self.assertLess(confidence, 0.5)  # sqrt(~1.0 * 0.25) ~ 0.5
        self.assertGreater(confidence, 0.25)

    def test_unlikely_tokens_give_low_but_positive_confidence(self):
        step = torch.tensor([[0.0, 0.0, 0.0, 12.0]])  # argmax is 3, chosen is 1
        generated, prompt_len = self.output([step])
        confidence = self.backend._score(generated, prompt_len)
        self.assertIsNotNone(confidence)
        self.assertGreater(confidence, 0.0)  # clamped away from 0
        self.assertLess(confidence, 1e-4)

    def test_missing_scores_yield_unknown(self):
        generated, prompt_len = self.output([], generated_tokens=())
        generated.scores = None
        self.assertIsNone(self.backend._score(generated, prompt_len))

    def test_tuple_output_is_supported(self):
        step = torch.zeros(1, 4)
        generated, prompt_len = self.output([step])
        self.assertAlmostEqual(
            self.backend._score((generated.sequences, generated.scores), prompt_len),
            0.25, places=6,
        )

    def test_score_vocab_mismatch_degrades_to_unknown(self):
        # A score row too small for the chosen token must not crash the server.
        generated, prompt_len = self.output([torch.zeros(1, 2)], generated_tokens=(3,))
        self.assertIsNone(self.backend._score(generated, prompt_len))

    def test_generate_keeps_returning_plain_text(self):
        backend = TransformersBackend(model_id="test/model")
        backend._decode = lambda images, prompt, want_scores: [("\u06a9\u06d2", 0.9)]
        self.assertEqual(backend.generate([Image.new("RGB", (4, 4))], "p"), ["\u06a9\u06d2"])
        self.assertEqual(
            backend.generate_scored([Image.new("RGB", (4, 4))], "p"), [("\u06a9\u06d2", 0.9)])


class BackendSelectionTests(unittest.TestCase):
    def test_echo_backend_builds(self):
        self.assertEqual(build_backend("echo").name, "echo")

    def test_unknown_backend_raises(self):
        with self.assertRaises(ValueError):
            build_backend("nonsense")

    def test_unimplemented_backend_raises_actionable(self):
        with self.assertRaises(BackendUnavailable):
            build_backend("llamacpp")

    def test_transformers_backend_describe_without_loading(self):
        backend = TransformersBackend(model_id="test/model")
        info = backend.describe()
        self.assertEqual(info["model"], "test/model")
        self.assertIsNone(backend._model)  # no model loaded at import/describe time


if __name__ == "__main__":
    unittest.main()
