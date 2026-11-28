"""Checkpoint registry and the ``model`` argument of the MCP OCR tools.

Checkpoint paths point at this test file (an existing file) so no weights, network
or temp directories are needed.
"""

from __future__ import annotations

import base64
import io
import os
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import qalam_ocr.mcp_server.server as server_module
from qalam_ocr.engine.backend import EchoBackend
from qalam_ocr.mcp_server import models
from qalam_ocr.mcp_server.server import create_server, reset_runtime

EXISTING = Path(__file__).resolve()
ENV_NAMES = ("QALAM_MODEL_NEWSPRINT", "QALAM_MODEL_DOCS", "QALAM_BACKEND",
             "QALAM_UTRNET_CKPT")


def _data_uri() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in ENV_NAMES}
        for name in ENV_NAMES:
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_resolve_unset_env_names_the_variable(self):
        with self.assertRaises(models.ModelUnavailable) as ctx:
            models.resolve("newsprint")
        message = str(ctx.exception)
        self.assertIn("QALAM_MODEL_NEWSPRINT", message)
        self.assertIn("CC BY-NC-SA 4.0", message)

    def test_resolve_missing_path_names_the_variable(self):
        os.environ["QALAM_MODEL_DOCS"] = str(EXISTING.parent / "no-such-checkpoint.pth")
        with self.assertRaises(models.ModelUnavailable) as ctx:
            models.resolve("docs")
        self.assertIn("QALAM_MODEL_DOCS", str(ctx.exception))

    def test_resolve_returns_path_and_spec(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(EXISTING)
        path, spec = models.resolve("newsprint")
        self.assertEqual(path, EXISTING)
        self.assertEqual(spec["license"], "CC BY-NC-SA 4.0")

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            models.resolve("nonsense")

    def test_available_reports_newsprint_only_when_docs_absent(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(EXISTING)
        self.assertEqual(set(models.available()), {"newsprint"})
        self.assertEqual(models.available()["newsprint"]["path"], str(EXISTING))

    def test_available_reports_both_when_both_present(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(EXISTING)
        os.environ["QALAM_MODEL_DOCS"] = str(EXISTING)
        self.assertEqual(set(models.available()), {"newsprint", "docs"})

    def test_auto_resolves_to_newsprint_when_docs_absent(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(EXISTING)
        self.assertEqual(server_module._select_model("auto"), ("newsprint", EXISTING))

    def test_auto_without_any_checkpoint_resolves_to_unconfigured_newsprint(self):
        self.assertEqual(server_module._select_model("auto"), ("newsprint", None))


class ToolModelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in ENV_NAMES}
        for name in ENV_NAMES:
            os.environ.pop(name, None)
        os.environ["QALAM_BACKEND"] = "echo"
        reset_runtime()
        self.server = create_server()

    def tearDown(self):
        reset_runtime()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    async def call(self, name: str, arguments: dict) -> dict:
        result = await self.server.call_tool(name, arguments)
        payload = result.structured_content
        assert payload is not None
        return payload

    async def test_default_call_keeps_single_model_backend(self):
        with mock.patch.object(server_module, "build_backend",
                               wraps=server_module.build_backend) as build:
            payload = await self.call("urdu_ocr_image", {"image_source": _data_uri()})
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["model"], "newsprint")
        build.assert_called_once_with()  # no checkpoint kwarg: unchanged behaviour

    async def test_auto_records_resolved_model(self):
        payload = await self.call(
            "urdu_ocr_image", {"image_source": _data_uri(), "model": "auto"})
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["model"], "newsprint")

    async def test_configured_newsprint_passes_checkpoint_to_backend(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(EXISTING)
        with mock.patch.object(server_module, "build_backend",
                               side_effect=lambda **kw: EchoBackend()) as build:
            payload = await self.call(
                "urdu_ocr_image", {"image_source": _data_uri(), "model": "newsprint"})
        self.assertTrue(payload["ok"])
        build.assert_called_once_with(model_id=str(EXISTING))

    async def test_docs_without_checkpoint_is_an_actionable_error(self):
        payload = await self.call(
            "urdu_ocr_image", {"image_source": _data_uri(), "model": "docs"})
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["model"], "docs")
        self.assertIn("QALAM_MODEL_DOCS", payload["error"])

    async def test_batch_rejects_missing_docs_checkpoint(self):
        payload = await self.call(
            "urdu_ocr_batch", {"paths": [str(EXISTING)], "model": "docs"})
        self.assertFalse(payload["ok"])
        self.assertIn("QALAM_MODEL_DOCS", payload["error"])

    async def test_pdf_rejects_missing_docs_checkpoint(self):
        payload = await self.call(
            "urdu_ocr_pdf", {"pdf_path": str(EXISTING), "model": "docs"})
        self.assertFalse(payload["ok"])


if __name__ == "__main__":
    unittest.main()
