"""Benchmark harness plumbing: eval sets, resumable runs, scoring, reporting.

These tests never touch a GPU or the network: predictors are injected, so the
properties that matter for published numbers - ordering, resumability, prompt
fidelity, honest scoring - are checked deterministically.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from qalam_ocr.bench.models import (
    MODELS,
    PROMPT_OURS,
    PROMPT_QAARI,
    EchoPredictor,
    LineSegmentedPredictor,
    TesseractPredictor,
    TransformerVLPredictor,
    _strip_loop,
    build_predictor,
)
from qalam_ocr.bench.report import collect_runs, markdown_table, score_run, write_report
from qalam_ocr.bench.runner import predictions_path, read_predictions, run_eval
from qalam_ocr.bench.sets import list_eval_sets, load_eval_set

URDU_A = "پاکستان کی قومی زبان اردو ہے۔"
URDU_B = "تعلیم ہر انسان کا بنیادی حق ہے۔"


def make_eval_set(root: Path, n: int = 4) -> Path:
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    lines = []
    for i in range(n):
        name = f"images/{i:03d}.png"
        Image.new("RGB", (80, 30), "white").save(root / name)
        lines.append(json.dumps({
            "uid": f"uid{i:03d}", "source": "test", "split_group": str(i),
            "image": name, "reference": URDU_A if i % 2 else URDU_B,
        }, ensure_ascii=False))
    (root / "references.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "manifest.jsonl.sha256").write_text(
        json.dumps({"root_digest": "deadbeef"}), encoding="utf-8")
    return root


class ModelSpecTests(unittest.TestCase):
    def test_required_candidates_are_registered(self):
        for key in ("qwen35-2b", "qwen3vl-2b", "qwen25vl-3b", "qaari", "qalam-ft",
                    "tesseract"):
            self.assertIn(key, MODELS)

    def test_fine_tuned_adapter_is_configured_by_environment(self):
        # The Kaggle run exports these two vars before scoring `qalam-ft`.
        spec = MODELS["qalam-ft"]
        self.assertEqual(spec.kind, "peft")
        self.assertTrue(spec.model_id)
        self.assertEqual(spec.prompt, PROMPT_OURS)

    def test_every_model_has_a_prompt_or_is_not_a_generator(self):
        for spec in MODELS.values():
            if spec.kind == "tesseract":
                continue
            self.assertGreater(len(spec.prompt), 20, spec.key)

    def test_qaari_prompt_matches_its_model_card(self):
        # If this trips, a published comparison silently changed condition.
        self.assertIn("Do not hallucinate.", PROMPT_QAARI)
        self.assertIn("plain text representation", PROMPT_QAARI)
        self.assertEqual(MODELS["qaari"].prompt, PROMPT_QAARI)

    def test_qaari_is_evaluated_on_its_real_base_model(self):
        spec = MODELS["qaari"]
        self.assertEqual(spec.model_id, "Qwen/Qwen2-VL-2B-Instruct")
        self.assertTrue(spec.adapter_id.startswith("oddadmix/"))

    def test_fp16_alias_resolves_to_torch_float16(self):
        # Kaggle passes --dtype fp16; torch exposes float16, not fp16.
        import sys
        import types
        from unittest import mock

        fake = types.SimpleNamespace(
            float16="float16", bfloat16="bfloat16", float32="float32")
        predictor = TransformerVLPredictor.__new__(TransformerVLPredictor)
        predictor.dtype_name = "fp16"
        predictor.device = "cpu"
        with mock.patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(predictor._resolve_dtype(), "float16")

    def test_unknown_dtype_is_actionable(self):
        import sys
        import types
        from unittest import mock

        fake = types.SimpleNamespace(float16="float16")
        predictor = TransformerVLPredictor.__new__(TransformerVLPredictor)
        predictor.dtype_name = "nope"
        predictor.device = "cpu"
        with mock.patch.dict(sys.modules, {"torch": fake}):
            with self.assertRaises(ValueError) as ctx:
                predictor._resolve_dtype()
        self.assertIn("unknown dtype", str(ctx.exception))

    def test_tesseract_failure_is_actionable(self):
        from unittest import mock
        with mock.patch("qalam_ocr.bench.models.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                TesseractPredictor()
        self.assertIn("tesseract-ocr-urd", str(ctx.exception))


class LineSegmentationTests(unittest.TestCase):
    def test_line_spec_is_registered_with_a_short_token_cap(self):
        for key in ("qwen35-2b-lines", "qwen35-2b-lines-fast", "qalam-ft-lines"):
            spec = MODELS[key]
            self.assertTrue(spec.segment_lines)
            self.assertLess(spec.max_new_tokens, MODELS["qwen35-2b"].max_new_tokens)
            self.assertGreater(spec.repetition_penalty, 1.0)

    def test_line_predictor_crops_a_page_and_joins_in_order(self):
        from PIL import Image, ImageDraw

        page = Image.new("L", (300, 200), 255)
        draw = ImageDraw.Draw(page)
        for y in (30, 70, 110):
            draw.rectangle([20, y, 280, y + 14], fill=0)
        inner = EchoPredictor(lambda image: str(image.height))
        predictor = LineSegmentedPredictor(inner, MODELS["qwen35-2b-lines"])
        texts = predictor.predict([page])
        self.assertEqual(len(texts), 1)
        lines = texts[0].splitlines()
        self.assertGreaterEqual(len(lines), 2)
        self.assertTrue(all(line.isdigit() for line in lines))

    def test_loop_strip_cuts_third_repetition(self):
        self.assertEqual(_strip_loop("abcdabcdabcdrest"), "abcd")
        self.assertEqual(_strip_loop("normal Urdu text"), "normal Urdu text")

    def test_build_predictor_wraps_a_line_spec(self):
        predictor = build_predictor("qwen35-2b-lines", device="cpu")
        self.assertIsInstance(predictor, LineSegmentedPredictor)
        predictor.close()


class EvalSetTests(unittest.TestCase):
    def test_loads_references_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_eval_set(Path(tmp) / "unb")
            eval_set = load_eval_set(root)
        self.assertEqual(len(eval_set), 4)
        self.assertEqual(eval_set.digest, "deadbeef")
        self.assertEqual(eval_set.references[0], URDU_B)

    def test_missing_references_file_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_eval_set(Path(tmp) / "empty")

    def test_missing_image_is_an_error_not_a_silent_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_eval_set(Path(tmp) / "set")
            (root / "images" / "000.png").unlink()
            with self.assertRaises(FileNotFoundError) as ctx:
                load_eval_set(root)
        self.assertIn("incomplete", str(ctx.exception))

    def test_list_eval_sets_discovers_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_eval_set(Path(tmp) / "a")
            make_eval_set(Path(tmp) / "b")
            (Path(tmp) / "not-a-set").mkdir()
            self.assertEqual([s.name for s in list_eval_sets(tmp)], ["a", "b"])
            self.assertEqual(list_eval_sets(Path(tmp) / "nope"), [])


class RunnerTests(unittest.TestCase):
    def test_predictions_are_written_in_dataset_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_set = load_eval_set(make_eval_set(Path(tmp) / "set"))
            out = Path(tmp) / "out"
            seen: list[int] = []

            def transform(image):
                seen.append(1)
                return URDU_A

            outcome = run_eval("qwen35-2b", eval_set, out,
                               predictor=EchoPredictor(transform), progress=False)
            rows = read_predictions(outcome.predictions)
        self.assertEqual(outcome.error, None)
        self.assertEqual([row["uid"] for row in rows], eval_set.uids)
        self.assertEqual(len(seen), len(eval_set))

    def test_resume_skips_finished_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_set = load_eval_set(make_eval_set(Path(tmp) / "set"))
            out = Path(tmp) / "out"
            first = run_eval("qwen35-2b", eval_set, out, limit=2,
                             predictor=EchoPredictor(), progress=False)
            second = run_eval("qwen35-2b", eval_set, out,
                              predictor=EchoPredictor(), progress=False)
            rows = read_predictions(first.predictions)
        self.assertEqual(first.n_done, 2)
        self.assertEqual(second.skipped, 2)
        self.assertEqual(second.n_done, 4)
        self.assertEqual(len({row["uid"] for row in rows}), 4)

    def test_failure_keeps_predictions_already_written(self):
        class Exploding(EchoPredictor):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def predict(self, images):
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("CUDA out of memory")
                return super().predict(images)

        with tempfile.TemporaryDirectory() as tmp:
            eval_set = load_eval_set(make_eval_set(Path(tmp) / "set"))
            outcome = run_eval("qaari", eval_set, Path(tmp) / "out",
                               predictor=Exploding(), progress=False)
            rows = read_predictions(outcome.predictions)
            meta = json.loads((predictions_path(Path(tmp) / "out", "qaari", eval_set.name)
                               .with_suffix(".meta.json")).read_text())
        self.assertIn("CUDA out of memory", outcome.error)
        self.assertEqual(len(rows), 1)                 # partial work survived
        self.assertEqual(meta["error"], outcome.error)  # and was recorded

    def test_meta_records_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_set = load_eval_set(make_eval_set(Path(tmp) / "set"))
            run_eval("qwen35-2b", eval_set, Path(tmp) / "out",
                     predictor=EchoPredictor(), progress=False)
            meta = json.loads(predictions_path(Path(tmp) / "out", "qwen35-2b", eval_set.name)
                              .with_suffix(".meta.json").read_text())
        self.assertEqual(meta["eval_digest"], "deadbeef")
        self.assertEqual(meta["model"]["key"], "qwen35-2b")
        self.assertIn("started", meta)


class ScoringTests(unittest.TestCase):
    def _populate(self, tmp: str):
        eval_set = load_eval_set(make_eval_set(Path(tmp) / "set", n=6))
        out = Path(tmp) / "out"
        run_eval("qwen35-2b", eval_set, out,
                 predictor=EchoPredictor(lambda image: URDU_A), progress=False)
        run_eval("qaari", eval_set, out,
                 predictor=EchoPredictor(lambda image: ""), progress=False)
        return out

    def test_scores_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self._populate(tmp)
            runs = collect_runs(out, n_boot=200)
            self.assertEqual(len(runs), 2)
            by_key = {run.model_key: run for run in runs}
            self.assertLess(by_key["qwen35-2b"].report.cer, by_key["qaari"].report.cer)
            table = markdown_table(runs)
            md_path, json_path = write_report(runs, out)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            md_text = md_path.read_text(encoding="utf-8")
        self.assertIn("| model | eval set |", table)
        self.assertEqual(len(payload["runs"]), 2)
        self.assertTrue(payload["comparisons"])
        comparison = payload["comparisons"][0]
        self.assertEqual(comparison["better"], "qwen35-2b")
        self.assertTrue(comparison["significant"])
        self.assertIn("Paired comparisons", md_text)

    def test_missing_prediction_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self._populate(tmp)
            path = predictions_path(out, "qaari", "set")
            rows = read_predictions(path)
            rows[0]["prediction"] = None
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                score_run(path)




# ---- kaggle/bench.py: cost and throughput arithmetic (no model load) ---------

def _load_kaggle_bench():
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "kaggle" / "bench.py"
    spec = importlib.util.spec_from_file_location("kaggle_bench_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


class KaggleBenchArithmeticTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.bench = _load_kaggle_bench()
        self.torch = torch

    def test_thousand_pages_at_3_6_seconds_each_cost_exactly_the_hourly_rate(self):
        # 1000 pages * 3.6 s = 3600 s = 1 hour, so $/1000 pages equals $/hour.
        self.assertAlmostEqual(self.bench.dollars_per_1000_pages(3.6, 0.35), 0.35, places=12)
        self.assertAlmostEqual(self.bench.dollars_per_1000_pages(3.6, 1.0), 1.0, places=12)

    def test_cost_scales_linearly_with_seconds_and_rate(self):
        # 0.36 s/page: 1000 pages = 360 s = 0.1 h, so at $0.35/h the cost is $0.035.
        self.assertAlmostEqual(self.bench.dollars_per_1000_pages(0.36, 0.35), 0.035, places=12)
        self.assertAlmostEqual(self.bench.dollars_per_1000_pages(7.2, 0.35), 0.70, places=12)

    def test_pages_per_hour_is_3600_over_seconds_per_page(self):
        self.assertEqual(self.bench.pages_per_hour(3.6), 1000.0)
        self.assertEqual(self.bench.pages_per_hour(0.5), 7200.0)
        with self.assertRaises(ValueError):
            self.bench.pages_per_hour(0.0)

    def test_seconds_per_line_handles_zero_lines(self):
        self.assertEqual(self.bench.seconds_per_line(12.0, 4), 3.0)
        self.assertIsNone(self.bench.seconds_per_line(1.0, 0))

    def test_summary_has_every_key_and_correct_derived_values(self):
        seconds = [2.0, 4.0]
        lines = [10, 6]
        scores = [{"cer": 0.10, "wer": 0.20, "len_ratio": 1.0},
                  {"cer": 0.30, "wer": 0.40, "len_ratio": 0.5}]
        summary = self.bench.summarise(Path("ckpt.pt"), self.torch.device("cpu"), 0.35,
                                       seconds, lines, scores)
        expected_keys = {
            "checkpoint", "device", "pages", "lines", "lines_per_page", "total_seconds",
            "s_per_page", "s_per_line", "pages_per_hour", "dollars_per_hour",
            "dollars_per_1000_pages", "scored_pages", "macro_cer", "macro_wer", "len_ratio",
        }
        self.assertEqual(set(summary), expected_keys)
        self.assertEqual(summary["pages"], 2)
        self.assertEqual(summary["lines"], 16)
        self.assertAlmostEqual(summary["lines_per_page"], 8.0)
        self.assertAlmostEqual(summary["s_per_page"], 3.0)
        self.assertAlmostEqual(summary["s_per_line"], 0.375)
        self.assertAlmostEqual(summary["pages_per_hour"], 1200.0)
        self.assertAlmostEqual(summary["dollars_per_1000_pages"], 3.0 * 1000 / 3600 * 0.35)
        self.assertAlmostEqual(summary["macro_cer"], 20.0)
        self.assertAlmostEqual(summary["macro_wer"], 30.0)
        self.assertAlmostEqual(summary["len_ratio"], 0.75)

    def test_summary_without_references_leaves_scores_empty(self):
        summary = self.bench.summarise(Path("ckpt.pt"), self.torch.device("cpu"), 0.35,
                                       [1.0], [3], [])
        self.assertIsNone(summary["macro_cer"])
        self.assertIsNone(summary["macro_wer"])
        self.assertIsNone(summary["len_ratio"])
        self.assertEqual(summary["scored_pages"], 0)

    def test_compare_ratios_are_second_over_first(self):
        base = {"macro_cer": 10.0, "s_per_page": 2.0}
        other = {"macro_cer": 25.0, "s_per_page": 0.5}
        ratios = self.bench.compare_ratios(base, other)
        self.assertAlmostEqual(ratios["cer_ratio_B_over_A"], 2.5)
        self.assertAlmostEqual(ratios["s_per_page_ratio_B_over_A"], 0.25)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
