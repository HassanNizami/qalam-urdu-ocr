"""UTRNet backend: env handling, describe contract, pad width, registry routing.

Nothing here loads torch weights. The backend is pointed at this test directory (an
existing directory) and at this file (an existing file) so construction succeeds
without a checkpoint.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from qalam_ocr.engine.backend import BackendUnavailable, build_backend
from qalam_ocr.engine.utrnet_backend import CKPT_ENV, REPO_ENV, UtrnetBackend, block_width
from qalam_ocr.lm import CharLM
from qalam_ocr.mcp_server import models

HERE = Path(__file__).resolve()
TESTS_DIR = HERE.parent
ENV_NAMES = (REPO_ENV, CKPT_ENV, "QALAM_MODEL_NEWSPRINT", "QALAM_MODEL_DOCS", "QALAM_BACKEND")


class _EnvIsolated(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ENV_NAMES:
            os.environ.pop(name, None)


class MissingEnvTests(_EnvIsolated):
    def test_missing_repo_env_names_the_variable(self):
        os.environ[CKPT_ENV] = str(HERE)
        with self.assertRaises(BackendUnavailable) as ctx:
            UtrnetBackend()
        self.assertIn(REPO_ENV, str(ctx.exception))

    def test_missing_ckpt_env_names_the_variable(self):
        os.environ[REPO_ENV] = str(TESTS_DIR)
        with self.assertRaises(BackendUnavailable) as ctx:
            UtrnetBackend()
        self.assertIn(CKPT_ENV, str(ctx.exception))

    def test_nonexistent_paths_are_rejected_with_variable_name(self):
        os.environ[REPO_ENV] = str(TESTS_DIR / "no-such-repo")
        os.environ[CKPT_ENV] = str(HERE)
        with self.assertRaises(BackendUnavailable) as ctx:
            UtrnetBackend()
        self.assertIn(REPO_ENV, str(ctx.exception))

        os.environ[REPO_ENV] = str(TESTS_DIR)
        os.environ[CKPT_ENV] = str(TESTS_DIR / "no-such-model.pth")
        with self.assertRaises(BackendUnavailable) as ctx:
            UtrnetBackend()
        self.assertIn(CKPT_ENV, str(ctx.exception))

    def test_env_paths_resolve_without_loading_the_model(self):
        os.environ[REPO_ENV] = str(TESTS_DIR)
        os.environ[CKPT_ENV] = str(HERE)
        backend = UtrnetBackend()
        self.assertIsNone(backend._model)
        self.assertEqual(backend.ckpt, HERE)


class DescribeContractTests(_EnvIsolated):
    def _backend(self, **kwargs):
        return UtrnetBackend(repo=TESTS_DIR, ckpt=HERE, **kwargs)

    def test_greedy_describe_keys(self):
        info = self._backend().describe()
        self.assertEqual(info["kind"], "utrnet")
        self.assertEqual(info["backend"], "utrnet")
        self.assertEqual(info["repo"], str(TESTS_DIR))
        self.assertEqual(info["ckpt"], str(HERE))
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["decoder"], "greedy")

    def test_beam_describe_reports_beam_decoder(self):
        lm = CharLM(order=2)
        lm.train(["ابتث", "ثجح"])
        backend = self._backend(beam={"alpha": 0.5, "beta": 1.0, "beam": 4, "lm": lm})
        self.assertEqual(backend.describe()["decoder"], "beam")

    def test_beam_dict_missing_key_is_unavailable(self):
        with self.assertRaises(BackendUnavailable) as ctx:
            self._backend(beam={"alpha": 0.5, "beta": 1.0})
        self.assertIn("beam", str(ctx.exception))

    def test_build_backend_utrnet_kind_and_model_id_alias(self):
        backend = build_backend("utrnet", repo=TESTS_DIR, model_id=str(HERE))
        self.assertIsInstance(backend, UtrnetBackend)
        self.assertEqual(backend.ckpt, HERE)
        self.assertEqual(backend.describe()["decoder"], "greedy")


class BlockWidthTests(unittest.TestCase):
    """Same values as kaggle/utrnet_eval.block_width (imgH 32, cap 800, multiple 8)."""

    CASES = [
        ([(100, 32)], 104),
        ([(400, 32)], 400),
        ([(500, 32), (120, 32)], 504),
        ([(2000, 32)], 800),        # capped at the pad ceiling
        ([(33, 32)], 40),           # rounded up to a multiple of 8
        ([(64, 10), (300, 40)], 240),
        ([(1000, 50)], 640),
        ([(4, 32)], 8),             # never below one multiple
    ]

    def test_block_width_matches_kaggle_semantics(self):
        for sizes, expected in self.CASES:
            with self.subTest(sizes=sizes):
                pieces = [Image.new("L", size) for size in sizes]
                self.assertEqual(block_width(pieces), expected)


class RegistryRoutingTests(_EnvIsolated):
    def test_newsprint_unset_keeps_current_behaviour(self):
        self.assertEqual(models.backend_kind("newsprint"), "transformers")
        self.assertFalse(models.is_configured("newsprint"))
        with self.assertRaises(models.ModelUnavailable) as ctx:
            models.resolve("newsprint")
        self.assertIn("QALAM_MODEL_NEWSPRINT", str(ctx.exception))

    def test_newsprint_maps_to_utrnet_when_ckpt_set(self):
        os.environ[CKPT_ENV] = str(HERE)
        self.assertEqual(models.backend_kind("newsprint"), "utrnet")
        self.assertTrue(models.is_configured("newsprint"))
        path, _spec = models.resolve("newsprint")
        self.assertEqual(path, HERE)

    def test_utrnet_ckpt_takes_precedence_over_model_newsprint(self):
        os.environ["QALAM_MODEL_NEWSPRINT"] = str(TESTS_DIR / "other.pth")
        os.environ[CKPT_ENV] = str(HERE)
        path, _spec = models.resolve("newsprint")
        self.assertEqual(path, HERE)

    def test_missing_utrnet_ckpt_names_the_variable(self):
        os.environ[CKPT_ENV] = str(TESTS_DIR / "no-such-model.pth")
        with self.assertRaises(models.ModelUnavailable) as ctx:
            models.resolve("newsprint")
        self.assertIn(CKPT_ENV, str(ctx.exception))

    def test_docs_is_never_routed_to_utrnet(self):
        os.environ[CKPT_ENV] = str(HERE)
        self.assertEqual(models.backend_kind("docs"), "transformers")


if __name__ == "__main__":
    unittest.main()
