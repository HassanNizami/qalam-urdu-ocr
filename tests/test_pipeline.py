"""Tests for the page pipeline using the deterministic echo backend."""

from __future__ import annotations

import unittest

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
    """Echo backend that records how many images each call received."""

    name = "recording"

    def __init__(self) -> None:
        self.calls: list[int] = []

    def generate(self, images, prompt):
        self.calls.append(len(images))
        return [f"[rec {img.width}x{img.height}]" for img in images]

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
