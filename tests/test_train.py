"""CPU-only tests for Phase-4 training support (no torch/datasets/network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from PIL import Image, ImageDraw

from qalam_ocr.metrics import character_error_rate
from qalam_ocr.normalization import EVAL, normalize
from qalam_ocr.train.cli import main
from qalam_ocr.train.config import TrainConfig
from qalam_ocr.train.data import (
    build_records,
    dataset_stats,
    discover_pairs,
    line_context,
    validate_data_root,
)
from qalam_ocr.train.grpo import cer_reward
from qalam_ocr.train.sft import (
    _collate,
    _encode_example,
    _limit_image_size,
    _training_arguments,
    run_dry,
)

# Arabic-keyboard spellings that EVAL must fold to canonical Urdu.
URDU_RAW = "يہ كتاب ہے"           # yeh + kaf + heh: Arabic keyboard
URDU_EVAL = "یہ کتاب ہے"
DATASET = "synth-tiny"


def tiny_png(path: Path, width: int = 48, height: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), "white").save(path, format="PNG")


def make_root(root: Path, labels: dict[str, str], split: str = "train",
              dataset: str = DATASET) -> Path:
    """Write ``<root>/<dataset>/labels/*.txt`` plus PNGs for *split*."""
    base = root / dataset
    (base / "labels").mkdir(parents=True, exist_ok=True)
    (base / split).mkdir(parents=True, exist_ok=True)
    for name, text in labels.items():
        (base / "labels" / f"{name}.txt").write_text(text, encoding="utf-8")
        tiny_png(base / split / f"{name}.png", width=40 + len(text) % 7)
    return root


class TrainConfigTests(unittest.TestCase):
    def test_defaults(self):
        config = TrainConfig()
        self.assertEqual(config.model_id, "Qwen/Qwen3.5-2B")
        self.assertTrue(config.output_dir)
        self.assertGreater(config.epochs, 0)
        self.assertGreater(config.lr, 0)
        self.assertTrue(config.gradient_checkpointing)
        self.assertTrue(config.augment)
        self.assertTrue(config.freeze_vision)
        self.assertGreaterEqual(config.real_repeat, 1)
        self.assertEqual(config.max_steps, -1)
        self.assertIsNone(config.resume_from)

    def test_dict_round_trip(self):
        config = TrainConfig(model_id="org/model", epochs=3, lora_r=32, limit=50)
        self.assertEqual(TrainConfig.from_dict(config.to_dict()), config)

    def test_json_round_trip(self):
        config = TrainConfig(output_dir="/tmp/run", max_chars=800, bf16=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
            self.assertEqual(TrainConfig.from_json(path), config)

    def test_from_json_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            TrainConfig.from_json("/nonexistent/qalam-train.json")

    def test_unknown_field_is_rejected(self):
        with self.assertRaises(ValueError):
            TrainConfig.from_dict({"epochs": 1, "learning_rate": 3e-4})

    def test_from_args_overlays_only_supplied_flags(self):
        args = Namespace(model_id="org/other", epochs=1, lora_r=None, data_root="ignored")
        config = TrainConfig.from_args(args, base=TrainConfig(lora_r=8))
        self.assertEqual(config.model_id, "org/other")
        self.assertEqual(config.epochs, 1)
        self.assertEqual(config.lora_r, 8)

    def test_invalid_values_rejected(self):
        for kwargs in ({"epochs": 0}, {"lr": 0}, {"batch_size": 0}, {"max_seq_len": 4},
                       {"lora_dropout": 1.5}, {"max_steps": -2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs)


class EncodeExampleSignatureTests(unittest.TestCase):
    def test_transform_kwarg_is_part_of_the_contract(self):
        import inspect
        self.assertIn("transform", inspect.signature(_encode_example).parameters)


class ImageSizeTests(unittest.TestCase):
    def test_training_image_is_capped_at_the_serving_budget(self):
        """The cap must follow the serving budget, not the old 1024x256 box.

        A 4000x400 crop is 1.6 MP, above the 1,003,520 px serving maximum, so it
        is scaled down to that area while keeping its aspect ratio. Capping by
        width/height instead produced a ~96k px image that the serving processor
        then upscaled - the train/serve mismatch that broke three SFT runs.
        """
        from qalam_ocr.engine.backend import SERVE_MAX_PIXELS, SERVE_MIN_PIXELS
        from qalam_ocr.train.sft import MAX_IMAGE_PIXELS

        # The cap is 512 visual tokens (one token per 32x32 px), not the serving
        # maximum: a 1M-px crop would need ~980 tokens and a 768-1024 token sequence
        # would truncate image tokens mid-line.
        self.assertEqual(MAX_IMAGE_PIXELS, 512 * 1024)
        self.assertGreaterEqual(MAX_IMAGE_PIXELS, SERVE_MIN_PIXELS)
        self.assertLessEqual(MAX_IMAGE_PIXELS, SERVE_MAX_PIXELS)

        image = Image.new("RGB", (4000, 400), "white")
        capped = _limit_image_size(image)
        self.assertLessEqual(capped.width * capped.height, MAX_IMAGE_PIXELS)
        self.assertGreater(capped.width * capped.height, MAX_IMAGE_PIXELS * 0.95)
        ratio_before = image.width / image.height
        ratio_after = capped.width / capped.height
        self.assertAlmostEqual(ratio_before, ratio_after, delta=0.05)

    def test_small_image_is_unchanged(self):
        image = Image.new("RGB", (400, 100), "white")
        self.assertEqual(_limit_image_size(image).size, image.size)


class CollatorShapeTests(unittest.TestCase):
    def test_mm_token_type_ids_is_padded_to_batch_by_sequence(self):
        import torch

        def feature(length):
            return {
                "input_ids": torch.arange(length),
                "labels": torch.arange(length),
                "attention_mask": torch.ones(length, dtype=torch.long),
                "mm_token_type_ids": torch.zeros(length, dtype=torch.int),
                "pixel_values": torch.randn(4, 8),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

        batch = _collate([feature(5), feature(7)], 0, torch)
        self.assertEqual(tuple(batch["mm_token_type_ids"].shape), (2, 7))
        self.assertEqual(tuple(batch["attention_mask"].shape), (2, 7))
        self.assertEqual(batch["mm_token_type_ids"].tolist()[1], [0] * 7)
        self.assertEqual(tuple(batch["image_grid_thw"].shape), (2, 3))

    def test_padding_uses_zero_for_masks_and_minus_100_for_labels(self):
        # Regression: attention_mask was padded with pad_token_id (Qwen's is
        # 151643, not 0). transformers builds the additive mask as
        # (1 - mask) * finfo(dtype).min, so a padded slot became
        # (1 - 151643) * -65504 = +9.9e9 -> +inf in fp16 -> NaN on the first
        # softmax. Batch 1 never pads, so every batch > 1 failed instantly.
        import torch

        def feature(length):
            return {
                "input_ids": torch.arange(length),
                "labels": torch.arange(length),
                "attention_mask": torch.ones(length, dtype=torch.long),
                "mm_token_type_ids": torch.zeros(length, dtype=torch.int),
                "pixel_values": torch.randn(4, 8),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

        pad_id = 151643
        batch = _collate([feature(5), feature(7)], pad_id, torch)
        # Row 0 is the shorter sequence, so its last two slots are padding.
        self.assertEqual(batch["attention_mask"].tolist()[0][5:], [0, 0])
        self.assertEqual(batch["labels"].tolist()[0][5:], [-100, -100])
        self.assertEqual(batch["input_ids"].tolist()[0][5:], [pad_id, pad_id])
        # The full-length row keeps its real mask.
        self.assertEqual(batch["attention_mask"].tolist()[1], [1] * 7)


class TrainingArgumentsCompatTests(unittest.TestCase):
    def test_unknown_warmup_ratio_falls_back_to_steps(self):
        from types import SimpleNamespace

        class FakeTrainingArguments:
            def __init__(self, output_dir, num_train_epochs, learning_rate,
                         max_steps=None, prediction_loss_only=None,
                         warmup_steps=None, eval_strategy=None, **kwargs):
                self.output_dir = output_dir
                self.warmup_steps = warmup_steps
                self.eval_strategy = eval_strategy
                self.max_steps = max_steps
                self.prediction_loss_only = prediction_loss_only
                self.extra = kwargs

        args = _training_arguments(
            SimpleNamespace(TrainingArguments=FakeTrainingArguments),
            TrainConfig(), False, False, True)
        self.assertEqual(args.warmup_steps, 20)
        self.assertNotIn("warmup_ratio", args.extra)
        self.assertEqual(args.max_steps, -1)
        self.assertTrue(args.prediction_loss_only)


class BuildRecordsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        make_root(self.root, {
            "b": URDU_RAW,
            "a": "پاکستان",
            "empty": "   ",
            "collapse": "\u200c\u200d\u0640",   # zero-width + kashida: EVAL erases it
        })

    def tearDown(self):
        self._tmp.cleanup()

    def test_pairs_are_found_in_deterministic_order(self):
        pairs = discover_pairs(self.root, "train")
        self.assertEqual([pair.image.stem for pair in pairs], ["a", "b", "collapse", "empty"])

    def test_records_normalize_labels_and_reference_abs_images(self):
        records = build_records(self.root, "train")
        self.assertEqual([r["messages"][1]["content"] for r in records],
                         [normalize("پاکستان", EVAL), URDU_EVAL])
        for record in records:
            user, assistant = record["messages"]
            self.assertEqual(user["role"], "user")
            self.assertIn("Transcribe all text", user["content"])
            self.assertEqual(assistant["role"], "assistant")
            self.assertEqual(len(record["images"]), 1)
            self.assertTrue(Path(record["images"][0]).is_absolute())
            self.assertTrue(Path(record["images"][0]).is_file())

    def test_empty_and_collapsed_labels_are_skipped(self):
        stats = dataset_stats(self.root)["splits"]["train"]
        self.assertEqual(stats["pairs"], 4)
        self.assertEqual(stats["kept"], 2)
        self.assertEqual(stats["skipped"]["empty_label"], 1)
        self.assertEqual(stats["skipped"]["collapsed_label"], 1)

    def test_max_chars_is_enforced(self):
        records = build_records(self.root, "train", max_chars=4)
        # "پاکستان" is 7 chars; the folded URDU_EVAL label is 10 chars.
        self.assertEqual(records, [])
        stats = dataset_stats(self.root, max_chars=4)["splits"]["train"]
        self.assertEqual(stats["skipped"]["too_long"], 2)

    def test_limit_applies_after_filtering(self):
        records = build_records(self.root, "train", limit=1)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["messages"][1]["content"], normalize("پاکستان", EVAL))

    def test_real_datasets_are_oversampled_only_on_train(self):
        make_root(self.root, {"a": "پاکستان", "b": "اردو"}, dataset="synth-tiny")
        make_root(self.root, {"c": "کتاب", "d": "قلم"}, dataset="qaari-train")
        plain = build_records(self.root, "train")
        boosted = build_records(self.root, "train", real_repeat=3)
        self.assertEqual(len(plain), 4)
        self.assertEqual(len(boosted), 2 + 2 * 3)
        self.assertEqual(len(build_records(self.root, "val", real_repeat=3)), 0)

    def test_line_context_adds_deterministic_margins(self):
        image = Image.new("RGB", (100, 30), "white")
        first = line_context(image, seed=7)
        second = line_context(image, seed=7)
        self.assertEqual(first.size, second.size)
        self.assertGreaterEqual(first.width, image.width)
        self.assertGreaterEqual(first.height, image.height)

    def test_split_without_images_is_empty(self):
        self.assertEqual(build_records(self.root, "val"), [])

    def test_dataset_stats_shape(self):
        stats = dataset_stats(self.root)
        self.assertEqual(stats["root"], str(self.root))
        self.assertIn("train", stats["splits"])
        self.assertEqual(stats["splits"]["train"]["datasets"][DATASET]["kept"], 2)
        self.assertIn("min", stats["splits"]["train"]["chars"])


class ValidateDataRootTests(unittest.TestCase):
    def test_missing_root(self):
        with self.assertRaises(FileNotFoundError):
            validate_data_root("/nonexistent/qalam-data-root")

    def test_not_a_directory(self):
        with tempfile.NamedTemporaryFile() as handle:
            with self.assertRaises(NotADirectoryError):
                validate_data_root(handle.name)

    def test_empty_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                validate_data_root(tmp)
            self.assertIn("labels", str(ctx.exception))

    def test_missing_split_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "ds" / "labels").mkdir(parents=True)
            with self.assertRaises(ValueError) as ctx:
                validate_data_root(tmp)
            self.assertIn("split directories", str(ctx.exception))

    def test_labels_without_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(Path(tmp), {"a": "پاکستان"})
            for image in (root / DATASET / "train").iterdir():
                image.unlink()
            with self.assertRaises(ValueError) as ctx:
                validate_data_root(root)
            self.assertIn("empty", str(ctx.exception))

    def test_valid_root_and_single_dataset_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(Path(tmp), {"a": "پاکستان"})
            self.assertEqual(validate_data_root(root), root)
            self.assertEqual(validate_data_root(root / DATASET), root / DATASET)


class RewardTests(unittest.TestCase):
    def test_exact_match_reward_is_zero(self):
        self.assertEqual(cer_reward(URDU_RAW, URDU_EVAL), 0.0)

    def test_empty_hypothesis(self):
        # Empty output means CER 1.0, so the reward is its negation.
        self.assertEqual(character_error_rate(URDU_EVAL, ""), 1.0)
        self.assertEqual(cer_reward(URDU_EVAL, ""), -1.0)

    def test_reward_is_negative_cer(self):
        reference = "پاکستان"
        hypothesis = "پاکستاں"
        self.assertAlmostEqual(
            cer_reward(reference, hypothesis),
            -character_error_rate(reference, hypothesis, config=EVAL),
        )
        self.assertLess(cer_reward(reference, hypothesis), 0.0)


class DryRunAndCliTests(unittest.TestCase):
    def test_run_dry_reports_counts_without_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(Path(tmp), {"a": "پاکستان", "b": URDU_RAW})
            summary = run_dry(TrainConfig(limit=1), root)
            self.assertEqual(summary["train_records"], 1)
            self.assertEqual(len(summary["shapes"]), 1)
            self.assertRegex(summary["shapes"][0], r"^\d+x\d+ RGB$")

    def test_cli_check_returns_zero_on_valid_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(Path(tmp), {"a": "پاکستان"})
            self.assertEqual(main(["check", str(root)]), 0)

    def test_cli_check_fails_on_invalid_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["check", tmp]), 2)

    def test_cli_check_requires_a_root(self):
        self.assertEqual(main(["check"]), 2)

    def test_cli_dry_run_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(Path(tmp), {"a": "پاکستان"})
            self.assertEqual(main(["sft", "--data-root", str(root), "--dry-run"]), 0)


class DtypeSelectionTests(unittest.TestCase):
    """T4 has no bf16: the trainer must fall back to fp16, not fp32."""

    class _Cuda:
        def __init__(self, available: bool, bf16: bool) -> None:
            self._available = available
            self._bf16 = bf16

        def is_available(self) -> bool:
            return self._available

        def is_bf16_supported(self) -> bool:
            return self._bf16

    class _Torch:
        bfloat16 = "bf16"
        float16 = "fp16"
        float32 = "fp32"

        def __init__(self, available: bool, bf16: bool) -> None:
            self.cuda = DtypeSelectionTests._Cuda(available, bf16)

    def test_picks_bf16_when_supported(self):
        from qalam_ocr.train.config import TrainConfig
        from qalam_ocr.train.sft import _cuda_dtype

        dtype, use_bf16, use_fp16 = _cuda_dtype(
            TrainConfig(bf16=True), self._Torch(True, True))
        self.assertEqual((dtype, use_bf16, use_fp16), ("bf16", True, False))

    def test_t4_falls_back_to_fp16(self):
        from qalam_ocr.train.config import TrainConfig
        from qalam_ocr.train.sft import _cuda_dtype

        dtype, use_bf16, use_fp16 = _cuda_dtype(
            TrainConfig(bf16=True), self._Torch(True, False))
        self.assertEqual((dtype, use_bf16, use_fp16), ("fp16", False, True))

    def test_cpu_stays_fp32(self):
        from qalam_ocr.train.config import TrainConfig
        from qalam_ocr.train.sft import _cuda_dtype

        dtype, use_bf16, use_fp16 = _cuda_dtype(
            TrainConfig(bf16=True), self._Torch(False, False))
        self.assertEqual((dtype, use_bf16, use_fp16), ("fp32", False, False))


class NoHeavyImportsTests(unittest.TestCase):
    def test_training_imports_stay_light(self):
        import subprocess
        import sys

        code = (
            "import sys, qalam_ocr.train, qalam_ocr.train.sft, qalam_ocr.train.grpo\n"
            "heavy = [m for m in ('torch', 'transformers', 'peft', 'trl', 'datasets')\n"
            "         if m in sys.modules]\n"
            "print(','.join(heavy))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()


def test_training_processor_budget_matches_serving():
    """Train and serve must build the same images: parity of the pixel budget.

    Regression guard. Training used shortest_edge=16,384 while serving used
    min_pixels=200,704, so a ~96k px line crop became ~94 visual tokens in
    training and ~196 at inference. Three SFT runs regressed by 7-13 CER points
    on every page until the mismatch was found; freezing vision and changing the
    data mix changed nothing, because neither touched the resolution.
    """
    from qalam_ocr.engine.backend import SERVE_MAX_PIXELS, SERVE_MIN_PIXELS
    from qalam_ocr.train.sft import serving_processor_kwargs

    kwargs = serving_processor_kwargs("Qwen/Qwen3.5-2B")
    assert kwargs["size"]["shortest_edge"] == SERVE_MIN_PIXELS
    assert kwargs["size"]["longest_edge"] == SERVE_MAX_PIXELS
    # Non-Qwen models stay untouched.
    assert serving_processor_kwargs("some/other-model") == {}


class ScanAugmentTests(unittest.TestCase):
    """Scan augmentation must be deterministic and keep the image usable."""

    def test_same_seed_is_byte_identical(self):
        import hashlib

        from qalam_ocr.train.scan_augment import scan_augment

        image = Image.new("RGB", (400, 80), "white")
        ImageDraw.Draw(image).text((10, 20), "نمونہ", fill=(0, 0, 0))
        first, first_params = scan_augment(image, seed=17)
        second, second_params = scan_augment(image, seed=17)
        self.assertEqual(first_params, second_params)
        self.assertEqual(
            hashlib.sha256(first.tobytes()).hexdigest(),
            hashlib.sha256(second.tobytes()).hexdigest(),
        )

    def test_different_seeds_differ_and_crop_follows_the_ink(self):
        """The crop tracks the ink box plus jitter, not the original canvas.

        A canvas that is mostly margin must shrink: that is what a detector would
        hand the model. A 300 px band of ink may therefore come out between 300
        and 336 px wide (18 px jitter per side), never the full 400 px canvas.
        """
        from qalam_ocr.train.scan_augment import scan_augment

        image = Image.new("RGB", (400, 80), "white")
        ImageDraw.Draw(image).rectangle([50, 20, 349, 60], fill=(0, 0, 0))  # 300 px ink
        a, _ = scan_augment(image, seed=1)
        b, _ = scan_augment(image, seed=2)
        self.assertNotEqual(a.tobytes(), b.tobytes())
        for out in (a, b):
            self.assertEqual(out.mode, "RGB")
            self.assertLessEqual(out.width, image.width)
            self.assertGreaterEqual(out.width, 300 - 4)   # ink survives, skew tolerance
            self.assertLessEqual(out.width, 300 + 2 * 18 + 4)
