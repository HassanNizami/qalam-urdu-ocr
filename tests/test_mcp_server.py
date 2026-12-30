"""End-to-end tests for the MCP server tools.

Two layers are covered:

* in-process tool calls through the SDK (``call_tool``), which is what an MCP
  client ultimately receives, including the structured payload;
* one real subprocess handshake over stdio, to prove the installed console entry
  point actually speaks MCP rather than only importing cleanly.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

import qalam_ocr.mcp_server.server as server_module
from qalam_ocr.engine import PagePipeline
from qalam_ocr.mcp_server.schemas import OcrBlockModel, OcrResponse
from qalam_ocr.mcp_server.server import (
    _expand_paths,
    _parse_pages,
    create_server,
    load_image,
    reset_runtime,
)

URDU_KAF = "\u06a9"
ARABIC_KAF = "\u0643"

EXPECTED_TOOLS = {
    "urdu_models",
    "urdu_normalize",
    "urdu_format_text",
    "urdu_score",
    "urdu_ocr_image",
    "urdu_ocr_pdf",
    "urdu_ocr_batch",
}


def make_page(path: Path, width: int = 600, height: int = 300) -> Path:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for x0 in (30, width - 30 - 200):
        y = 30
        for _ in range(3):
            draw.rectangle([x0, y, x0 + 200, y + 20], fill="black")
            y += 40
    image.save(path)
    return path


class ScoredBackend:
    """Backend that reports a fixed confidence, to exercise abstention routing."""

    name = "scored"

    def __init__(self, confidence: float) -> None:
        self.confidence = confidence

    def generate(self, images, prompt):
        return [f"[scored {img.width}x{img.height}]" for img in images]

    def generate_scored(self, images, prompt):
        return [(text, self.confidence) for text in self.generate(images, prompt)]

    def describe(self):
        return {"backend": self.name}


class ToolRegistrationTests(unittest.TestCase):
    def test_expected_tools_exposed(self):
        server = create_server()
        tools = asyncio.run(server.list_tools())
        self.assertEqual({t.name for t in tools}, EXPECTED_TOOLS)

    def test_tools_have_descriptions(self):
        server = create_server()
        tools = asyncio.run(server.list_tools())
        for tool in tools:
            self.assertTrue(tool.description, f"{tool.name} lacks a description")

    def test_normalize_schema_has_expected_properties(self):
        server = create_server()
        tools = {t.name: t for t in asyncio.run(server.list_tools())}
        tool = tools["urdu_normalize"]
        # SDK v2 exposes input_schema; v1 exposed inputSchema.
        schema = getattr(tool, "input_schema", None) or tool.inputSchema
        self.assertIn("text", schema["properties"])
        self.assertIn("preset", schema["properties"])


class ToolCallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        reset_runtime()
        self._env_backend = os.environ.get("QALAM_BACKEND")
        os.environ["QALAM_BACKEND"] = "echo"
        self.server = create_server()

    def tearDown(self):
        reset_runtime()
        if self._env_backend is None:
            os.environ.pop("QALAM_BACKEND", None)
        else:
            os.environ["QALAM_BACKEND"] = self._env_backend

    async def call(self, name: str, arguments: dict) -> dict:
        result = await self.server.call_tool(name, arguments)
        payload = result.structured_content
        assert payload is not None, f"{name} returned no structured content"
        return payload

    # -- urdu_models -------------------------------------------------------
    async def test_models_lists_every_registry_model(self):
        payload = await self.call("urdu_models", {})
        self.assertTrue(payload["ok"])
        rows = {row["name"]: row for row in payload["models"]}
        self.assertEqual(
            set(rows), {"newsprint", "docs", "print", "handwriting", "newspaper"})
        self.assertEqual(payload["default_model"], "newsprint")
        for row in rows.values():
            self.assertIn("available", row)
            self.assertIn("configured", row)
            self.assertIn("backend_kind", row)
            self.assertIn("license", row)
            self.assertIn("notes", row)

    # -- urdu_normalize ----------------------------------------------------
    async def test_normalize_folds_arabic_kaf(self):
        payload = await self.call("urdu_normalize", {"text": ARABIC_KAF, "preset": "eval"})
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["normalized"], URDU_KAF)
        self.assertTrue(payload["changed"])

    async def test_normalize_reports_diagnostics(self):
        payload = await self.call("urdu_normalize", {"text": ARABIC_KAF})
        codes = {d["code"] for d in payload["diagnostics"]}
        self.assertIn("arabic_variant", codes)

    async def test_normalize_digit_style(self):
        payload = await self.call(
            "urdu_normalize", {"text": "2026", "digit_style": "urdu"})
        self.assertEqual(payload["normalized"], "\u06f2\u06f0\u06f2\u06f6")

    async def test_normalize_lenient_strips_diacritics(self):
        payload = await self.call(
            "urdu_normalize", {"text": "\u0645\u064e\u062d", "preset": "lenient"})
        self.assertNotIn("\u064e", payload["normalized"])

    # -- urdu_format_text --------------------------------------------------
    async def test_format_text_cleans_spacing(self):
        payload = await self.call("urdu_format_text", {"text": "سلام  ،دنیا"})
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["formatted"], "سلام، دنیا")
        self.assertTrue(payload["changed"])

    async def test_format_text_leaves_clean_text_unchanged(self):
        payload = await self.call("urdu_format_text", {"text": "سلام دنیا"})
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["formatted"], "سلام دنیا")
        self.assertFalse(payload["changed"])

    # -- urdu_score --------------------------------------------------------
    async def test_score_perfect_predictions(self):
        payload = await self.call("urdu_score", {
            "references": ["\u06a9\u06d2", "\u0644\u06cc\u06d2"],
            "hypotheses": ["\u06a9\u06d2", "\u0644\u06cc\u06d2"],
            "split": "unit",
        })
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["reports"]["eval"]["cer"], 0.0)
        self.assertIn("| split |", payload["table"])

    async def test_score_reports_presets(self):
        payload = await self.call("urdu_score", {
            "references": [ARABIC_KAF + ARABIC_KAF],
            "hypotheses": [URDU_KAF + URDU_KAF],
        })
        self.assertEqual(set(payload["reports"]), {"raw", "eval"})
        self.assertGreater(payload["reports"]["raw"]["cer"], 0.0)
        self.assertEqual(payload["reports"]["eval"]["cer"], 0.0)

    async def test_score_returns_worst_examples(self):
        payload = await self.call("urdu_score", {
            "references": ["\u0627\u0628\u067e", "\u0627\u0628\u067e"],
            "hypotheses": ["\u0627\u0628\u067e", "zzz"],
            "worst_examples": 1,
        })
        self.assertEqual(len(payload["worst_examples"]), 1)
        self.assertEqual(payload["worst_examples"][0]["index"], 1)

    async def test_score_length_mismatch_is_error_not_crash(self):
        payload = await self.call("urdu_score", {
            "references": ["a"], "hypotheses": ["a", "b"]})
        self.assertFalse(payload["ok"])
        self.assertIn("same length", payload["error"])

    # -- urdu_ocr_image ----------------------------------------------------
    async def test_ocr_image_with_echo_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            payload = await self.call("urdu_ocr_image", {"image_source": str(path)})
        self.assertTrue(payload["ok"], payload.get("error"))
        self.assertIn("[echo", payload["text"])
        self.assertGreaterEqual(payload["block_count"], 1)

    async def test_ocr_image_columns_mode_reports_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            payload = await self.call(
                "urdu_ocr_image", {"image_source": str(path), "mode": "columns"})
        self.assertTrue(payload["ok"], payload.get("error"))
        self.assertEqual(payload["resolved_mode"], "columns")
        self.assertEqual(payload["block_count"], 6)
        self.assertEqual(len(payload["blocks"]), 6)
        self.assertEqual(len(payload["blocks"][0]["bbox"]), 4)

    async def test_ocr_image_reports_confidence_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            payload = await self.call(
                "urdu_ocr_image", {"image_source": str(path), "mode": "columns"})
        self.assertTrue(payload["ok"], payload.get("error"))
        self.assertEqual(payload["confidence"], 1.0)  # echo backend is certain
        self.assertFalse(payload["abstained"])
        self.assertIsNone(payload["abstain_threshold"])
        self.assertEqual(payload["blocks"][0]["confidence"], 1.0)

    async def test_ocr_image_passes_abstain_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            payload = await self.call("urdu_ocr_image", {
                "image_source": str(path), "abstain_threshold": 0.5})
            # Flipping the threshold below the score must not abstain either.
            low = await self.call("urdu_ocr_image", {
                "image_source": str(path), "abstain_threshold": 1.5})
        self.assertTrue(payload["ok"], payload.get("error"))
        self.assertEqual(payload["abstain_threshold"], 0.5)
        self.assertFalse(payload["abstained"])
        self.assertTrue(low["abstained"])
        self.assertEqual(low["abstain_threshold"], 1.5)

    async def test_ocr_image_abstains_on_low_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            server_module._pipeline = PagePipeline(ScoredBackend(0.31))
            try:
                payload = await self.call("urdu_ocr_image", {
                    "image_source": str(path), "abstain_threshold": 0.5})
                accepted = await self.call("urdu_ocr_image", {
                    "image_source": str(path), "abstain_threshold": 0.2})
            finally:
                reset_runtime()
        self.assertTrue(payload["ok"], payload.get("error"))
        self.assertAlmostEqual(payload["confidence"], 0.31)
        self.assertTrue(payload["abstained"])
        self.assertAlmostEqual(payload["blocks"][0]["confidence"], 0.31)
        self.assertFalse(accepted["abstained"])

    async def test_ocr_image_format_output_and_raw_text(self):
        class FormattingBackend:
            name = "formatting"

            def generate(self, images, prompt):
                return ["سلام  ،دنیا" for _ in images]

            def describe(self):
                return {"backend": self.name}

        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            server_module._pipeline = PagePipeline(FormattingBackend())
            try:
                cleaned = await self.call("urdu_ocr_image", {
                    "image_source": str(path), "mode": "direct",
                    "normalize_output": False})
                plain = await self.call("urdu_ocr_image", {
                    "image_source": str(path), "mode": "direct",
                    "normalize_output": False, "format_output": False})
            finally:
                reset_runtime()
        self.assertTrue(cleaned["ok"], cleaned.get("error"))
        self.assertEqual(cleaned["text"], "سلام، دنیا")
        self.assertEqual(cleaned["raw_text"], "سلام  ،دنیا")
        self.assertTrue(cleaned["formatting"]["changed"])
        self.assertEqual(plain["text"], "سلام  ،دنیا")
        self.assertFalse(plain["formatting"]["format_output"])

    async def test_ocr_image_missing_file_reports_error(self):
        payload = await self.call("urdu_ocr_image", {"image_source": "/nonexistent/x.png"})
        self.assertFalse(payload["ok"])
        self.assertIn("not found", payload["error"])

    async def test_ocr_image_rejects_remote_by_default(self):
        payload = await self.call(
            "urdu_ocr_image", {"image_source": "https://example.com/x.png"})
        self.assertFalse(payload["ok"])
        self.assertIn("remote", payload["error"].lower())

    # -- urdu_ocr_batch ----------------------------------------------------
    async def test_batch_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            make_page(directory / "a.png")
            make_page(directory / "b.png")
            out = directory / "out.jsonl"
            payload = await self.call("urdu_ocr_batch", {
                "paths": [str(directory)], "output_jsonl": str(out)})
            self.assertTrue(payload["ok"], payload.get("error"))
            self.assertEqual(payload["processed"], 2)
            self.assertEqual(payload["failed"], 0)
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            record = json.loads(lines[0])
            self.assertIn("path", record)
            self.assertIn("text", record)
            self.assertIn("blocks", record)

    async def test_batch_empty_directory_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = await self.call("urdu_ocr_batch", {"paths": [tmp]})
        self.assertFalse(payload["ok"])
        self.assertIn("no image files", payload["error"])

    # -- urdu_ocr_pdf ------------------------------------------------------
    async def test_pdf_tool_without_pypdfium2_is_actionable(self):
        payload = await self.call("urdu_ocr_pdf", {"pdf_path": "/nonexistent.pdf"})
        self.assertFalse(payload["ok"])
        self.assertTrue(
            "pypdfium2" in payload["error"] or "not found" in payload["error"],
            payload["error"])


class MissingBackendTests(unittest.IsolatedAsyncioTestCase):
    """Without a model the OCR tools must explain themselves, never traceback."""

    def setUp(self):
        reset_runtime()
        self._env_backend = os.environ.get("QALAM_BACKEND")
        os.environ["QALAM_BACKEND"] = "transformers"
        self.server = create_server()

    def tearDown(self):
        reset_runtime()
        if self._env_backend is None:
            os.environ.pop("QALAM_BACKEND", None)
        else:
            os.environ["QALAM_BACKEND"] = self._env_backend

    async def test_ocr_without_model_returns_ok_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "page.png")
            payload = await self.server.call_tool(
                "urdu_ocr_image", {"image_source": str(path)})
        data = payload.structured_content
        self.assertFalse(data["ok"])
        self.assertIn("backend unavailable", data["error"])

    async def test_normalize_still_works_without_model(self):
        payload = await self.server.call_tool("urdu_normalize", {"text": ARABIC_KAF})
        self.assertTrue(payload.structured_content["ok"])


class SchemaRoundTripTests(unittest.TestCase):
    """The structured payload must carry confidence/abstention losslessly."""

    def test_confidence_fields_default_to_absent(self):
        response = OcrResponse(ok=True, text="x")
        self.assertIsNone(response.confidence)
        self.assertFalse(response.abstained)
        self.assertIsNone(response.abstain_threshold)
        block = OcrBlockModel(order=0, text="x")
        self.assertIsNone(block.confidence)

    def test_round_trips_new_fields(self):
        response = OcrResponse(
            ok=True,
            text="x",
            confidence=0.42,
            abstained=True,
            abstain_threshold=0.5,
            blocks=[OcrBlockModel(order=0, text="x", confidence=0.42)],
        )
        data = response.model_dump()
        self.assertEqual(data["confidence"], 0.42)
        self.assertTrue(data["abstained"])
        self.assertEqual(data["abstain_threshold"], 0.5)
        self.assertEqual(data["blocks"][0]["confidence"], 0.42)
        self.assertEqual(OcrResponse.model_validate(data), response)

    def test_unknown_confidence_round_trips_as_null(self):
        response = OcrResponse(ok=True, abstained=False)
        data = json.loads(response.model_dump_json())
        self.assertIsNone(data["confidence"])
        self.assertIsNone(data["abstain_threshold"])
        self.assertFalse(data["abstained"])


class InputHandlingTests(unittest.TestCase):
    def test_data_uri_is_decoded(self):
        import base64
        import io
        buffer = io.BytesIO()
        Image.new("RGB", (12, 8), "white").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        image = load_image(f"data:image/png;base64,{encoded}")
        self.assertEqual(image.size, (12, 8))

    def test_data_uri_without_base64_is_rejected(self):
        with self.assertRaises(ValueError):
            load_image("data:image/png,malformed")

    def test_allowed_roots_blocks_outside_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["QALAM_ALLOWED_ROOTS"] = tmp
            try:
                with self.assertRaises(PermissionError):
                    load_image("/etc/hostname")
            finally:
                os.environ.pop("QALAM_ALLOWED_ROOTS", None)

    def test_parse_pages_range(self):
        self.assertEqual(_parse_pages("1-3", 10), [0, 1, 2])
        self.assertEqual(_parse_pages("2,4", 10), [1, 3])
        self.assertEqual(_parse_pages(None, 3), [0, 1, 2])

    def test_parse_pages_out_of_range(self):
        with self.assertRaises(ValueError):
            _parse_pages("9-12", 10)

    def test_expand_paths_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_page(Path(tmp) / "a.png")
            files = _expand_paths([str(path), str(path)])
        self.assertEqual(len(files), 1)


class StdioHandshakeTests(unittest.TestCase):
    """One real subprocess round-trip over stdio."""

    def test_stdio_server_lists_tools(self):
        async def run() -> list[str]:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            src = str(Path(__file__).resolve().parents[1] / "src")
            existing = os.environ.get("PYTHONPATH", "")
            pythonpath = src + (os.pathsep + existing if existing else "")
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "qalam_ocr.mcp_server", "--echo-backend"],
                env={**os.environ, "QALAM_BACKEND": "echo", "PYTHONPATH": pythonpath},
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    return [t.name for t in tools.tools]

        names = asyncio.run(asyncio.wait_for(run(), timeout=90))
        self.assertEqual(set(names), EXPECTED_TOOLS)


if __name__ == "__main__":
    unittest.main()
