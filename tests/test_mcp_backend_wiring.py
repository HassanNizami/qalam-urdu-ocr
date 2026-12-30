"""_get_backend resolves the registry path and kind, with build_backend mocked out.

No weights, no torch: the checkpoint path is this test file (an existing file).
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

import qalam_ocr.mcp_server.server as server_module
from qalam_ocr.engine.backend import EchoBackend
from qalam_ocr.mcp_server.server import reset_runtime

EXISTING = Path(__file__).resolve()
ENV_NAMES = ("QALAM_UTRNET_CKPT", "QALAM_UTRNET_REPO", "QALAM_MODEL_NEWSPRINT",
             "QALAM_MODEL_DOCS", "QALAM_MODEL_PRINT", "QALAM_MODEL_HANDWRITING",
             "QALAM_MODEL_NEWSPAPER", "QALAM_BACKEND", "QALAM_MODELS_DIR")


class BackendWiringTests(unittest.TestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in ENV_NAMES}
        for name in ENV_NAMES:
            os.environ.pop(name, None)
        reset_runtime()

    def tearDown(self):
        reset_runtime()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_utrnet_ckpt_passes_kind_and_path(self):
        os.environ["QALAM_UTRNET_CKPT"] = str(EXISTING)
        with mock.patch.object(server_module, "build_backend",
                               side_effect=lambda **kw: EchoBackend()) as build:
            server_module._get_backend()
        build.assert_called_once_with(kind="utrnet", model_id=str(EXISTING))

    def test_registry_path_without_utrnet_passes_no_kind(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(EXISTING)
        with mock.patch.object(server_module, "build_backend",
                               side_effect=lambda **kw: EchoBackend()) as build:
            server_module._get_backend()
        build.assert_called_once_with(model_id=str(EXISTING))
        self.assertNotIn("kind", build.call_args.kwargs)

    def test_configured_docs_passes_owned_kind_and_path(self):
        os.environ["QALAM_MODEL_DOCS"] = str(EXISTING)
        with mock.patch.object(server_module, "build_backend",
                               side_effect=lambda **kw: EchoBackend()) as build:
            server_module._get_backend("docs")
        build.assert_called_once_with(kind="owned", model_id=str(EXISTING))

    def test_configured_print_and_handwriting_pass_owned_kind_and_path(self):
        for name, env in (("print", "QALAM_MODEL_PRINT"),
                          ("handwriting", "QALAM_MODEL_HANDWRITING"),
                          ("newspaper", "QALAM_MODEL_NEWSPAPER")):
            os.environ[env] = str(EXISTING)
            with mock.patch.object(server_module, "build_backend",
                                   side_effect=lambda **kw: EchoBackend()) as build:
                server_module._get_backend(name)
            build.assert_called_once_with(kind="owned", model_id=str(EXISTING))
            os.environ.pop(env, None)

    def test_unconfigured_newsprint_keeps_legacy_call(self):
        with mock.patch.object(server_module, "build_backend",
                               side_effect=lambda **kw: EchoBackend()) as build:
            first = server_module._get_backend()
            second = server_module._get_backend()
        build.assert_called_once_with()  # no kwargs: legacy behaviour, built once
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
