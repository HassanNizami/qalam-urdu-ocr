"""CPU-only tests for Phase-4 training support (no torch/datasets/network)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from qalam_ocr.metrics import character_error_rate
from qalam_ocr.normalization import EVAL, normalize
from qalam_ocr.train.cli import main
from qalam_ocr.train.config import TrainConfig
from qalam_ocr.train.data import (
    _manifest_paths,
    build_records,
    dataset_stats,
    discover_pairs,
    line_context,
    validate_data_root,
)
from qalam_ocr.train.grpo import _grpo_training_kwargs, cer_reward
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
                         warmup_steps=None, eval_strategy=None, save_strategy=None, **kwargs):
                self.output_dir = output_dir
                self.warmup_steps = warmup_steps
                self.eval_strategy = eval_strategy
                self.save_strategy = save_strategy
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
        self.assertEqual(args.save_strategy, "no")
        self.assertNotIn("save_total_limit", args.extra)

    def test_checkpoint_autosave_is_disabled(self):
        from types import SimpleNamespace

        class FakeTrainingArguments:
            def __init__(self, save_strategy, eval_strategy, **kwargs):
                self.save_strategy = save_strategy
                self.extra = kwargs

        args = _training_arguments(
            SimpleNamespace(TrainingArguments=FakeTrainingArguments),
            TrainConfig(), False, False, False)
        self.assertEqual(args.save_strategy, "no")
        self.assertNotIn("save_total_limit", args.extra)

    def test_backend_without_disable_autosave_option_denies(self):
        from types import SimpleNamespace

        class FakeTrainingArguments:
            def __init__(self, output_dir, eval_strategy, **kwargs):
                pass

        with self.assertRaisesRegex(ValueError, "disabling checkpointing"):
            _training_arguments(
                SimpleNamespace(TrainingArguments=FakeTrainingArguments),
                TrainConfig(), False, False, False)

    def test_grpo_checkpoint_autosave_is_disabled(self):
        from types import SimpleNamespace
        deps = SimpleNamespace(
            torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
        kwargs = _grpo_training_kwargs(TrainConfig(), deps)
        self.assertEqual(kwargs["save_strategy"], "no")
        self.assertNotIn("save_total_limit", kwargs)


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


class FilesystemSymlinkIsolationTests(unittest.TestCase):
    """Filesystem pair discovery must ignore symlinks instead of following them."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "shard"
        make_root(self.root, {"control": "پاکستان"})
        self.outside = self.base / "outside"
        self._env = mock.patch.dict(os.environ, {"QALAM_SYNTH_ROOT": ""})
        self._env.start()
        self.addCleanup(self._env.stop)

    def _control_image(self) -> Path:
        return self.root / DATASET / "train" / "control.png"

    def _record_names(self, records: list[dict[str, object]]) -> list[str]:
        return sorted(Path(str(record["images"][0])).name for record in records)

    def _record_text(self, records: list[dict[str, object]]) -> str:
        return " ".join(str(record["messages"][1]["content"]) for record in records)

    def test_symlinked_data_root_is_rejected(self):
        linked_root = self.base / "linked-root"
        linked_root.symlink_to(self.root, target_is_directory=True)

        with self.assertRaises(ValueError) as ctx:
            validate_data_root(linked_root)
        self.assertIn("symlink", str(ctx.exception))
        # The real directory is still a valid root.
        self.assertEqual(validate_data_root(self.root), self.root)

    def test_symlinked_dataset_directory_is_skipped(self):
        make_root(self.outside, {"secret": "SECRET-DATASET"}, dataset="evil")
        (self.root / "evil").symlink_to(self.outside / "evil", target_is_directory=True)

        pairs = discover_pairs(self.root, "train")
        self.assertEqual([pair.image for pair in pairs], [self._control_image()])
        with mock.patch("PIL.Image.open", side_effect=AssertionError("image opened")):
            records = build_records(self.root, "train")
        self.assertEqual(self._record_names(records), ["control.png"])
        self.assertNotIn("SECRET-DATASET", self._record_text(records))

    def test_symlinked_split_directory_is_skipped(self):
        dataset = self.root / "linked-split"
        (dataset / "labels").mkdir(parents=True)
        (dataset / "labels" / "escape.txt").write_text("SECRET-SPLIT", encoding="utf-8")
        outside_split = self.outside / "train"
        tiny_png(outside_split / "escape.png")
        (dataset / "train").symlink_to(outside_split, target_is_directory=True)

        pairs = discover_pairs(self.root, "train")
        self.assertEqual([pair.image for pair in pairs], [self._control_image()])
        with mock.patch("PIL.Image.open", side_effect=AssertionError("image opened")):
            records = build_records(self.root, "train")
        self.assertEqual(self._record_names(records), ["control.png"])
        self.assertNotIn("SECRET-SPLIT", self._record_text(records))

    def test_symlinked_train_and_val_images_are_not_paired(self):
        dataset = self.root / DATASET
        secret = self.root / "test" / "secret.png"
        tiny_png(secret)
        outside_image = self.outside / "outside.png"
        tiny_png(outside_image)
        (dataset / "val").mkdir()
        for split in ("train", "val"):
            (dataset / split / "secret.png").symlink_to(secret)
            (dataset / split / "outside.png").symlink_to(outside_image)

        self.assertEqual([pair.image for pair in discover_pairs(self.root, "train")],
                         [self._control_image()])
        self.assertEqual(discover_pairs(self.root, "val"), [])
        with mock.patch("PIL.Image.open", side_effect=AssertionError("image opened")):
            train = build_records(self.root, "train")
            val = build_records(self.root, "val")
        self.assertEqual(self._record_names(train), ["control.png"])
        self.assertEqual(val, [])
        self.assertEqual(self._record_text(train), "پاکستان")

    def test_symlinked_label_sidecars_are_not_read(self):
        dataset = self.root / DATASET
        self.outside.mkdir(parents=True)
        outside_label = self.outside / "outside.txt"
        outside_label.write_text("SECRET-OUTSIDE", encoding="utf-8")
        test_label = self.root / "test" / "secret.txt"
        test_label.parent.mkdir(parents=True)
        test_label.write_text("SECRET-TEST", encoding="utf-8")
        tiny_png(dataset / "train" / "a.png")
        tiny_png(dataset / "train" / "b.png")
        (dataset / "labels" / "a.txt").symlink_to(outside_label)
        (dataset / "labels" / "b.txt").symlink_to(test_label)

        from qalam_ocr.train import data as train_data

        read: list[str] = []
        original = train_data._read_label

        def tracking(path: Path) -> str:
            read.append(Path(path).name)
            return original(path)

        with mock.patch.object(train_data, "_read_label", side_effect=tracking):
            pairs = discover_pairs(self.root, "train")
            records = build_records(self.root, "train")
        self.assertEqual([pair.image.name for pair in pairs], ["control.png"])
        self.assertEqual(read, ["control.txt"])
        self.assertEqual(self._record_names(records), ["control.png"])
        self.assertNotIn("SECRET", self._record_text(records))

    def test_symlinked_labels_dir_of_single_dataset_root_is_rejected(self):
        dataset = self.base / "single"
        (dataset / "train").mkdir(parents=True)
        tiny_png(dataset / "train" / "escape.png")
        outside_labels = self.outside / "labels"
        outside_labels.mkdir(parents=True)
        (outside_labels / "escape.txt").write_text("SECRET-LABELS", encoding="utf-8")
        (dataset / "labels").symlink_to(outside_labels, target_is_directory=True)

        from qalam_ocr.train import data as train_data

        with mock.patch.object(
            train_data, "_read_label", side_effect=AssertionError("label read")
        ):
            with self.assertRaises(ValueError) as ctx:
                validate_data_root(dataset)
            with self.assertRaises(ValueError):
                discover_pairs(dataset, "train")
        self.assertIn("labels", str(ctx.exception))

    def test_symlinked_labels_dir_of_child_dataset_is_skipped(self):
        evil = self.root / "evil-labels"
        (evil / "train").mkdir(parents=True)
        tiny_png(evil / "train" / "escape.png")
        outside_labels = self.outside / "labels"
        outside_labels.mkdir(parents=True)
        (outside_labels / "escape.txt").write_text("SECRET-CHILD-LABELS", encoding="utf-8")
        (evil / "labels").symlink_to(outside_labels, target_is_directory=True)

        from qalam_ocr.train import data as train_data

        read: list[str] = []
        original = train_data._read_label

        def tracking(path: Path) -> str:
            read.append(Path(path).name)
            return original(path)

        with mock.patch.object(train_data, "_read_label", side_effect=tracking):
            pairs = discover_pairs(self.root, "train")
            records = build_records(self.root, "train")
        self.assertEqual([pair.image for pair in pairs], [self._control_image()])
        self.assertEqual(read, ["control.txt"])
        self.assertEqual(self._record_names(records), ["control.png"])
        self.assertNotIn("SECRET", self._record_text(records))

    def test_root_with_only_a_symlinked_split_fails_as_empty(self):
        root = self.base / "split-link-only"
        (root / "ds" / "labels").mkdir(parents=True)
        (root / "ds" / "labels" / "escape.txt").write_text("SECRET-SPLIT", encoding="utf-8")
        outside_split = self.outside / "train"
        tiny_png(outside_split / "escape.png")
        (root / "ds" / "train").symlink_to(outside_split, target_is_directory=True)

        from qalam_ocr.train import data as train_data

        with mock.patch.object(
            train_data, "_read_label", side_effect=AssertionError("label read")
        ):
            with self.assertRaises(ValueError) as ctx:
                validate_data_root(root)
            with self.assertRaises(ValueError):
                build_records(root, "train")
        self.assertIn("split directories", str(ctx.exception))
        self.assertIn("empty", str(ctx.exception))

    def test_root_with_only_symlinked_images_fails_as_empty(self):
        root = self.base / "image-link-only"
        (root / "ds" / "labels").mkdir(parents=True)
        (root / "ds" / "labels" / "escape.txt").write_text("SECRET-IMAGE", encoding="utf-8")
        (root / "ds" / "train").mkdir(parents=True)
        outside_image = self.outside / "outside.png"
        tiny_png(outside_image)
        (root / "ds" / "train" / "escape.png").symlink_to(outside_image)

        with self.assertRaises(ValueError) as ctx:
            validate_data_root(root)
        self.assertIn("empty", str(ctx.exception))

    def test_symlinked_root_ancestor_is_rejected(self):
        origin = self.base / "origin"
        real_root = origin / "shard"
        make_root(real_root, {"control": "پاکستان"})
        alias = self.base / "alias"
        alias.symlink_to(origin, target_is_directory=True)

        # The root itself is not a link, but the path to it goes through one.
        for candidate in (alias / "shard", alias / "missing" / "shard"):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError) as ctx:
                validate_data_root(candidate)
            self.assertIn("symlink", str(ctx.exception))
        with self.assertRaises(ValueError):
            discover_pairs(alias / "shard", "train")

        # The real tree is still valid and records keep its absolute lexical path.
        self.assertEqual(validate_data_root(real_root), real_root)
        pairs = discover_pairs(real_root, "train")
        expected = real_root / DATASET / "train" / "control.png"
        self.assertTrue(expected.is_absolute())
        self.assertEqual([pair.image for pair in pairs], [expected])
        self.assertNotIn("..", str(pairs[0].image))

    def test_broken_root_symlink_raises_valueerror(self):
        broken = self.base / "broken-root"
        broken.symlink_to(self.base / "missing-target", target_is_directory=True)

        with self.assertRaises(ValueError) as ctx:
            validate_data_root(broken)
        self.assertIn("symlink", str(ctx.exception))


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


def manifest_row(image: str | Path, reference: str) -> str:
    return json.dumps({"image": str(image), "reference": reference}, ensure_ascii=False)


def write_manifest(path: Path, rows: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def synthetic_images(records: list[dict[str, object]]) -> list[Path]:
    return [
        Path(str(record["images"][0]))
        for record in records
        if record.get("source") == "synthetic"
    ]


class ManifestSplitIsolationTests(unittest.TestCase):
    """Split-aware manifest discovery must never leak test data into train/val."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        make_root(self.root, {"base": "پاکستان"})
        self._env = mock.patch.dict(os.environ, {"QALAM_SYNTH_ROOT": ""})
        self._env.start()
        self.addCleanup(self._env.stop)

    def _temp_dir(self) -> Path:
        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        return Path(handle.name)

    def image(self, relative: str) -> Path:
        path = self.root / relative
        tiny_png(path)
        return path

    def test_excluded_test_manifests_are_never_opened(self) -> None:
        secret = self.image("test/secret.png")
        nested = self.image("sub/test/secret.png")
        ambiguous = self.image("train/test/secret.png")
        excluded = [
            write_manifest(self.root / "test" / "images.jsonl", [
                "{not valid json",
                manifest_row(secret, "TEST-ROOT-SENTINEL"),
            ]),
            write_manifest(self.root / "sub" / "test" / "images.jsonl", [
                "{also not valid json",
                manifest_row(nested, "TEST-NESTED-SENTINEL"),
            ]),
            write_manifest(self.root / "train" / "test" / "images.jsonl", [
                "{still not valid json",
                manifest_row(ambiguous, "TEST-AMBIGUOUS-SENTINEL"),
            ]),
        ]
        opened: list[Path] = []
        parsed: list[str] = []
        original_read = Path.read_text
        original_loads = json.loads

        def tracking_read(path_self, *args, **kwargs):
            opened.append(Path(path_self))
            return original_read(path_self, *args, **kwargs)

        def tracking_loads(text, *args, **kwargs):
            parsed.append(text)
            return original_loads(text, *args, **kwargs)

        with mock.patch.object(Path, "read_text", tracking_read), \
                mock.patch.object(json, "loads", tracking_loads):
            train = build_records(self.root, "train")
            val = build_records(self.root, "val")

        self.assertFalse(any(record.get("source") == "synthetic" for record in train + val))
        self.assertEqual(parsed, [])
        for manifest in excluded:
            self.assertNotIn(manifest, opened)

    def test_conflicting_non_test_split_manifests_are_never_opened(self) -> None:
        # A manifest under train/val (or its mixed-case equivalent) belongs to two
        # splits at once. Its rows are valid records, so split selection alone must
        # keep them out: data.py has to reject the manifest before opening it rather
        # than leaning on per-image containment to drop the rows afterwards.
        ambiguous_images = [
            self.image("shared-ambiguous/lower.png"),
            self.image("shared-ambiguous/mixed.png"),
        ]
        ambiguous = [
            write_manifest(self.root / "train" / "val" / "images.jsonl", [
                manifest_row(ambiguous_images[0], "AMBIGUOUS-LOWER-SENTINEL"),
            ]),
            write_manifest(self.root / "Train" / "Val" / "images.jsonl", [
                manifest_row(ambiguous_images[1], "AMBIGUOUS-MIXED-SENTINEL"),
            ]),
        ]

        # The manifests are valid on their own: one parseable row whose image
        # exists. They are excluded by their location, not by corruption.
        for manifest in ambiguous:
            rows = manifest.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 1)
            row = json.loads(rows[0])
            self.assertTrue(Path(str(row["image"])).is_file())
            self.assertTrue(str(row["reference"]).endswith("SENTINEL"))

        # Controls prove the spies see the manifests that are legitimately opened.
        control_images = {}
        controls = {}
        for split in ("train", "val", "test"):
            control_images[split] = self.image(f"{split}/control.png")
            controls[split] = write_manifest(self.root / split / "images.jsonl", [
                manifest_row(control_images[split], f"{split.upper()}-CONTROL"),
            ])

        opened: list[Path] = []
        parsed: list[str] = []
        original_read = Path.read_text
        original_loads = json.loads

        def tracking_read(path_self, *args, **kwargs):
            opened.append(Path(path_self))
            return original_read(path_self, *args, **kwargs)

        def tracking_loads(text, *args, **kwargs):
            parsed.append(text)
            return original_loads(text, *args, **kwargs)

        with mock.patch.object(Path, "read_text", tracking_read), \
                mock.patch.object(json, "loads", tracking_loads):
            records = {
                split: build_records(self.root, split)
                for split in ("train", "val", "test")
            }

        opened_paths = {path.resolve() for path in opened}
        for manifest in ambiguous:
            self.assertNotIn(manifest, opened)
            self.assertNotIn(manifest.resolve(), opened_paths)
        contents = " ".join(
            str(record["messages"][1]["content"])
            for split_records in records.values()
            for record in split_records
        )
        for sentinel in ("AMBIGUOUS-LOWER-SENTINEL", "AMBIGUOUS-MIXED-SENTINEL"):
            self.assertFalse(any(sentinel in text for text in parsed))
            self.assertNotIn(sentinel, contents)

        for split in ("train", "val", "test"):
            self.assertIn(controls[split], opened)
            self.assertTrue(any(f"{split.upper()}-CONTROL" in text for text in parsed))
            self.assertEqual(synthetic_images(records[split]), [control_images[split]])
            selected = set(_manifest_paths(self.root, split))
            for manifest in ambiguous:
                self.assertNotIn(manifest, selected)

    def test_train_and_val_manifests_do_not_cross_contaminate(self) -> None:
        train_image = self.image("train/train.png")
        val_image = self.image("val/val.png")
        write_manifest(self.root / "train" / "images.jsonl", [
            manifest_row(train_image, "TRAIN"),
        ])
        write_manifest(self.root / "val" / "images.jsonl", [
            manifest_row(val_image, "VAL"),
        ])

        self.assertEqual(synthetic_images(build_records(self.root, "train")), [train_image])
        self.assertEqual(synthetic_images(build_records(self.root, "val")), [val_image])

    def test_test_split_uses_only_test_manifests(self) -> None:
        train_image = self.image("train/train.png")
        val_image = self.image("val/val.png")
        shared_image = self.image("shared/shared.png")
        test_image = self.image("test/test.png")
        write_manifest(self.root / "train" / "images.jsonl", [
            manifest_row(train_image, "TRAIN"),
        ])
        write_manifest(self.root / "val" / "images.jsonl", [
            manifest_row(val_image, "VAL"),
        ])
        write_manifest(self.root / "images.jsonl", [
            manifest_row(shared_image, "SHARED"),
        ])
        write_manifest(self.root / "test" / "images.jsonl", [
            manifest_row(test_image, "TEST"),
        ])

        self.assertEqual(synthetic_images(build_records(self.root, "test")), [test_image])

    def test_test_only_manifest_does_not_leak_into_train_or_val(self) -> None:
        test_image = self.image("test/only.png")
        write_manifest(self.root / "test" / "images.jsonl", [
            manifest_row(test_image, "ONLY-TEST"),
        ])

        self.assertEqual(synthetic_images(build_records(self.root, "train")), [])
        self.assertEqual(synthetic_images(build_records(self.root, "val")), [])
        self.assertEqual(synthetic_images(build_records(self.root, "test")), [test_image])

    def test_shared_manifests_are_train_and_val_only(self) -> None:
        root_image = self.image("shared-root.png")
        common_image = self.image("common/common.png")
        write_manifest(self.root / "images.jsonl", [
            manifest_row(root_image, "ROOT-SHARED"),
        ])
        write_manifest(self.root / "common" / "images.jsonl", [
            manifest_row(common_image, "COMMON-SHARED"),
        ])

        expected = [common_image, root_image]
        self.assertEqual(synthetic_images(build_records(self.root, "train")), expected)
        self.assertEqual(synthetic_images(build_records(self.root, "val")), expected)
        self.assertEqual(synthetic_images(build_records(self.root, "test")), [])

    def test_split_components_are_whole_names_not_substrings(self) -> None:
        shared_images = []
        for name in ("contest", "latest", "eval_notes", "untrained"):
            image = self.image(f"{name}/image.png")
            shared_images.append(image)
            write_manifest(self.root / name / "images.jsonl", [
                manifest_row(image, name.upper()),
            ])

        train_image = self.image("nested/Train/train.png")
        val_image = self.image("nested/VAL/val.png")
        test_image = self.image("nested/TEST/test.png")
        write_manifest(self.root / "nested" / "Train" / "images.jsonl", [
            manifest_row(train_image, "MIXED-CASE-TRAIN"),
        ])
        write_manifest(self.root / "nested" / "VAL" / "images.jsonl", [
            manifest_row(val_image, "MIXED-CASE-VAL"),
        ])
        write_manifest(self.root / "nested" / "TEST" / "images.jsonl", [
            manifest_row(test_image, "MIXED-CASE-TEST"),
        ])
        for name in ("train/test", "Train/Test"):
            write_manifest(self.root / "mixed" / name / "images.jsonl", [
                "{malformed",
                manifest_row(self.root / "mixed" / "sentinel.png", f"MULTI-{name}"),
            ])

        self.assertEqual(
            set(synthetic_images(build_records(self.root, "train"))),
            {*shared_images, train_image},
        )
        self.assertEqual(
            set(synthetic_images(build_records(self.root, "val"))),
            {*shared_images, val_image},
        )
        self.assertEqual(
            set(synthetic_images(build_records(self.root, "test"))),
            {test_image},
        )

    def test_traversal_and_symlinks_are_rejected_without_opening_images(self) -> None:
        train_image = self.image("train/ok.png")
        secret = self.image("test/secret.png")
        outside = self._temp_dir()
        outside_image = outside / "outside.png"
        tiny_png(outside_image)
        outside_manifest = write_manifest(outside / "images.jsonl", [
            manifest_row(outside_image, "SYMLINK-DIR-SENTINEL"),
        ])

        # A symlinked image, a symlinked manifest, and a symlinked directory all
        # point at test/outside data and must be ignored rather than followed.
        (self.root / "train" / "escape.png").symlink_to(secret)
        linked_manifest = self.root / "link-manifest" / "images.jsonl"
        linked_manifest.parent.mkdir()
        linked_manifest.symlink_to(outside_manifest)
        (self.root / "linked").symlink_to(outside, target_is_directory=True)

        traversal = self.root / "train" / ".." / "test" / "secret.png"
        write_manifest(self.root / "train" / "images.jsonl", [
            manifest_row(traversal, "TRAVERSAL"),
            manifest_row("../test/secret.png", "RELATIVE-TRAVERSAL"),
            manifest_row(outside_image, "OUTSIDE-DIRECT"),
            manifest_row("escape.png", "SYMLINK-IMAGE"),
            manifest_row(train_image, "TRAIN-OK"),
        ])

        with mock.patch("PIL.Image.open", side_effect=AssertionError("image opened")):
            records = build_records(self.root, "train")

        self.assertEqual(synthetic_images(records), [train_image])
        contents = " ".join(
            str(record["messages"][1]["content"]) for record in records
        )
        for sentinel in ("TRAVERSAL", "OUTSIDE-DIRECT", "SYMLINK-IMAGE",
                         "SYMLINK-DIR-SENTINEL"):
            self.assertNotIn(sentinel, contents)

    def test_symlinked_external_root_is_not_followed(self) -> None:
        outside = self._temp_dir()
        outside_image = outside / "outside.png"
        tiny_png(outside_image)
        write_manifest(outside / "images.jsonl", [
            manifest_row(outside_image, "SYMLINK-EXTERNAL-SENTINEL"),
        ])
        linked_root = self.root / "external-link"
        linked_root.symlink_to(outside, target_is_directory=True)

        with mock.patch.dict(os.environ, {"QALAM_SYNTH_ROOT": str(linked_root)}):
            train = build_records(self.root, "train")

        self.assertFalse(any(record.get("source") == "synthetic" for record in train))

    def test_manifest_order_and_dedup_are_deterministic(self) -> None:
        # Create in reverse order; discovery must sort by relative POSIX path.
        zeta = self.image("zeta/zeta.png")
        train_b = self.image("train/b/b.png")
        train_a = self.image("train/a/a.png")
        alpha = self.image("alpha/alpha.png")
        write_manifest(self.root / "zeta" / "images.jsonl", [manifest_row(zeta, "ZETA")])
        write_manifest(self.root / "train" / "b" / "images.jsonl", [
            manifest_row(train_b, "TRAIN-B"),
        ])
        write_manifest(self.root / "train" / "a" / "images.jsonl", [
            manifest_row(train_a, "TRAIN-A"),
        ])
        write_manifest(self.root / "alpha" / "images.jsonl", [manifest_row(alpha, "ALPHA")])

        ext_one = self._temp_dir()
        ext_two = self._temp_dir()
        ext_one_image = ext_one / "z" / "one.png"
        ext_two_image = ext_two / "a" / "two.png"
        tiny_png(ext_one_image)
        tiny_png(ext_two_image)
        write_manifest(ext_one / "z" / "images.jsonl", [
            manifest_row(ext_one_image, "EXT-ONE"),
        ])
        write_manifest(ext_two / "a" / "images.jsonl", [
            manifest_row(ext_two_image, "EXT-TWO"),
        ])

        synth = os.pathsep.join([str(ext_one), str(ext_two), str(ext_one)])
        with mock.patch.dict(os.environ, {"QALAM_SYNTH_ROOT": synth}):
            first = synthetic_images(build_records(self.root, "train"))
            second = synthetic_images(build_records(self.root, "train"))

        expected = [alpha, train_a, train_b, zeta, ext_one_image, ext_two_image]
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertEqual(len(first), len(set(first)))

    def test_external_roots_use_their_own_origin_for_split_rules(self) -> None:
        external = self._temp_dir() / "test" / "synth"
        shared_image = external / "shared.png"
        train_image = external / "train" / "train.png"
        val_image = external / "val" / "val.png"
        test_image = external / "test" / "test.png"
        for image in (shared_image, train_image, val_image, test_image):
            tiny_png(image)
        write_manifest(external / "images.jsonl", [manifest_row(shared_image, "EXT-SHARED")])
        write_manifest(external / "train" / "images.jsonl", [
            manifest_row(train_image, "EXT-TRAIN"),
        ])
        write_manifest(external / "val" / "images.jsonl", [
            manifest_row(val_image, "EXT-VAL"),
        ])
        write_manifest(external / "test" / "images.jsonl", [
            manifest_row(test_image, "EXT-TEST"),
        ])

        with mock.patch.dict(os.environ, {"QALAM_SYNTH_ROOT": str(external)}):
            train = synthetic_images(build_records(self.root, "train"))
            val = synthetic_images(build_records(self.root, "val"))
            test = synthetic_images(build_records(self.root, "test"))

        self.assertEqual(train, [shared_image, train_image])
        self.assertEqual(val, [shared_image, val_image])
        self.assertEqual(test, [test_image])

    def test_validator_manifest_union_matches_train_val_discovery(self) -> None:
        import importlib.util

        # Use a single-dataset fixture here: a container root whose test child
        # looks like a dataset is deliberately denied as ambiguous by the
        # binding, but this parity test needs test/ to be a legitimate split.
        self.root = self._temp_dir()
        make_root(self.root, {"base": "پاکستان"}, dataset=".")

        root_shared = self.image("shared-root.png")
        common_shared = self.image("common/common.png")
        train_image = self.image("train/train.png")
        val_image = self.image("val/val.png")
        test_image = self.image("test/test.png")
        ambiguous = self.image("train/test/ambiguous.png")
        write_manifest(self.root / "images.jsonl", [manifest_row(root_shared, "ROOT")])
        write_manifest(self.root / "common" / "images.jsonl", [
            manifest_row(common_shared, "COMMON"),
        ])
        write_manifest(self.root / "train" / "images.jsonl", [
            manifest_row(train_image, "TRAIN"),
        ])
        write_manifest(self.root / "val" / "images.jsonl", [
            manifest_row(val_image, "VAL"),
        ])
        write_manifest(self.root / "test" / "images.jsonl", [
            manifest_row(test_image, "TEST"),
        ])
        write_manifest(self.root / "train" / "test" / "images.jsonl", [
            manifest_row(ambiguous, "AMBIGUOUS"),
        ])
        # The binding inventories every image of the single dataset, so each
        # manifest image needs its matching labels/<stem>.txt sidecar.
        for image in (root_shared, common_shared, train_image, val_image,
                      test_image, ambiguous):
            label = self.root / "labels" / f"{image.stem}.txt"
            label.write_text(image.name, encoding="utf-8")

        ext_one = self._temp_dir()
        ext_two = self._temp_dir()
        ext_shared = ext_one / "shared.png"
        ext_train = ext_one / "train" / "train.png"
        ext_val = ext_one / "val" / "val.png"
        ext_test = ext_one / "test" / "test.png"
        ext_common = ext_two / "common" / "common.png"
        for image in (ext_shared, ext_train, ext_val, ext_test, ext_common):
            tiny_png(image)
            (image.parent / "labels").mkdir(exist_ok=True)
            (image.parent / "labels" / f"{image.stem}.txt").write_text(
                image.name, encoding="utf-8"
            )
        write_manifest(ext_one / "images.jsonl", [manifest_row(ext_shared, "EXT-SHARED")])
        write_manifest(ext_one / "train" / "images.jsonl", [
            manifest_row(ext_train, "EXT-TRAIN"),
        ])
        write_manifest(ext_one / "val" / "images.jsonl", [
            manifest_row(ext_val, "EXT-VAL"),
        ])
        write_manifest(ext_one / "test" / "images.jsonl", [
            manifest_row(ext_test, "EXT-TEST"),
        ])
        write_manifest(ext_two / "common" / "images.jsonl", [
            manifest_row(ext_common, "EXT-COMMON"),
        ])

        synth = os.pathsep.join([str(ext_one), str(ext_two)])
        binding_path = Path(__file__).resolve().parents[1] / "scripts" / "qalam_train_input_binding.py"
        spec = importlib.util.spec_from_file_location(
            "qalam_train_input_binding_parity", binding_path
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        binding = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(binding)

        config_bytes = json.dumps(TrainConfig().to_dict(), ensure_ascii=False).encode("utf-8")
        report = binding.bind_training_inputs(
            config_bytes,
            data_root=self.root,
            synth_root=synth,
            environ={"QALAM_SYNTH_ROOT": synth},
            initializer={
                "model_id": TrainConfig().model_id,
                "revision": "a" * 40,
                "sha256": "b" * 64,
            },
        )
        self.assertEqual(report["decision"], "match", report["reason_codes"])
        reported = {Path(entry["path"]) for entry in report["manifests"]}
        with mock.patch.dict(os.environ, {"QALAM_SYNTH_ROOT": synth}):
            discovered = set(_manifest_paths(self.root, "train")) | set(
                _manifest_paths(self.root, "val")
            )

        self.assertEqual(reported, discovered)
        self.assertEqual(len(discovered), 8)
        for excluded in (
            self.root / "test" / "images.jsonl",
            self.root / "train" / "test" / "images.jsonl",
            ext_one / "test" / "images.jsonl",
        ):
            self.assertNotIn(excluded, discovered)


if __name__ == "__main__":
    unittest.main()
