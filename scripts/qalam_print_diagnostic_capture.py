#!/usr/bin/env python3
"""CAP-004 print diagnostic capture runner (NON-CERTIFYING, diagnostic only).

Two subcommands, no bypass flags:

    python scripts/qalam_print_diagnostic_capture.py preflight --card <card>
    python scripts/qalam_print_diagnostic_capture.py run --card <card>

The trust anchor is the hard-pinned owner-delegation JSON.  Its SHA256 pins the exact
capture contract (card path, output root, manifests, checkpoints, source map, serving
configuration).  The card sidecar is only an edit detector, never the approval.

The runner writes only ``preflight.json``, two ``<arm>.jsonl`` prediction journals
(or ``.partial`` journals retained after failure), and ``result.json`` beneath the
pinned output root.  No tensor, logit value, reference, score, or CER is persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import stat
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import PIL
import timm
import torch
from PIL import Image

from qalam_ocr.engine.hrnet_ctc import build_charset, decode_greedy
from qalam_ocr.engine.owned_recogniser import load_owned_checkpoint, preprocess_line

ANCHOR_SCHEMA_VERSION = "qalam-owner-delegation/1"
SCHEMA_VERSION = "qalam-print-diagnostic-capture/1"
PREFLIGHT_SCHEMA = "qalam-print-diagnostic-capture-preflight/1"
JOURNAL_SCHEMA = "qalam-print-diagnostic-capture-journal/1"
RESULT_SCHEMA = "qalam-print-diagnostic-capture-result/1"

TRUST_ANCHOR_PATH = Path(
    "/home/hassan/.deepai-code/scratch/qalam-urdu-ocr/research/"
    "urdu-pro-evidence-and-sources/owner-delegation-2026-12-08-r2.json"
)
TRUST_ANCHOR_SHA256 = "6b969f3c91adba82579471e4d2b836651c990784ad316b05dcb1a4da8d3220e5"
OWNER_DECISION_ID = "owner-decision-2026-12-08-r1"
OWNER_DECISION_SHA256 = (
    "1b0acf898dc239d2fb4f091ad09acc7580357237d5b3c8c9bd9e906d203e31aa"
)
BEST_RESULTS_MEANING = (
    "richest diagnostic evidence, not a performance comparison, adoption choice, "
    "or model-selection decision"
)
BOSS_UNAVAILABLE_TRIGGER = (
    "non_2xx", "403_theos_insufficient", "timeout", "guard_deny"
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

RUNNER_RELATIVE_PATH = "scripts/qalam_print_diagnostic_capture.py"
OWNED_RECOGNISER_RELATIVE_PATH = "src/qalam_ocr/engine/owned_recogniser.py"
HRNET_CTC_RELATIVE_PATH = "src/qalam_ocr/engine/hrnet_ctc.py"

_SOURCE_PATHS = {
    "runner": RUNNER_RELATIVE_PATH,
    "owned_recogniser": OWNED_RECOGNISER_RELATIVE_PATH,
    "hrnet_ctc": HRNET_CTC_RELATIVE_PATH,
}

_ARM_STEPS = {
    "base_print_v5_22000": (22000, "restricted_baseline_comparator"),
    "print_pro": (16500, "quarantined_diagnostic_arm"),
}
_ARM_ORDER = ("base_print_v5_22000", "print_pro")
_MANIFEST_NAMES = ("val", "val_eval")
_CLASS_COUNT = 260
_IMAGE_HEIGHT = 32
_IMAGE_WIDTH = 800
_WIDTH_MULTIPLE = 32
_BANNED_PARTS = frozenset({
    "locked", "locked-test", "locked_test", "unb", "ref400", "ref345",
    "nust", "pucit", "utrset",
})
_VAL_MANIFEST_KEYS = frozenset({"image", "text"})
_EVAL_MANIFEST_KEYS = frozenset({"uid", "image", "reference"})

_HEX_RE = re.compile(r"[0-9a-f]{64}\Z")
_UID_SEQUENCE_RE = re.compile(r"([A-Za-z]+)(\d+)\.\.([A-Za-z]+)(\d+)\Z")
_SAFE_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")

_REASON_KEYS = (
    "uid", "index", "path", "field", "arm_id", "expected", "actual",
    "expected_sha256", "actual_sha256", "expected_count", "actual_count",
)

_ANCHOR_KEYS = {
    "schema", "decision_id", "decision_channel", "thread_id",
    "owner_decision_ref", "decided_at", "decided_by", "delegated_to",
    "owner_instruction", "plain_language_decision", "best_results_meaning",
    "model_selected_by_results", "arms_fixed_before_capture", "choices",
    "capture_contract", "automation_escalation", "unchanged_prohibitions",
}
_ANCHOR_REF_KEYS = {"decision_id", "sha256"}
_ANCHOR_CHOICE_KEYS = {"source_map_and_tree", "print_pro_artifact"}
_SOURCE_CHOICE_KEYS = {
    "value", "selected_by", "allowed_use", "rationale", "old_image_root",
    "new_image_root", "conversion_summary", "source_proposal",
}
_PROPOSAL_REF_KEYS = {"path", "sha256", "tree_sha256", "row_count"}
_CONVERSION_KEYS = {"path", "sha256"}
_PRINT_PRO_CHOICE_KEYS = {
    "value", "selected_by", "artifact_id", "path", "sha256", "allowed_use",
    "rationale", "scoring_authorized_by_this_choice", "training_authorized",
    "model_selection_authorized", "certification_authorized",
    "logit_capture_authorized",
}
_ANCHOR_CONTRACT_KEYS = {
    "schema", "run_id", "card_path", "output_root", "cohort_id", "cohort_role",
    "row_count", "uid_sequence", "book_counts", "manifests", "arms", "serving",
    "logit_capture", "scoring", "historical_reproduction",
    "interpretation_allowed", "training_allowed", "official_validation_allowed",
    "model_selection_allowed", "certification_allowed",
    "locked_test_read_allowed",
}
_ANCHOR_MANIFEST_KEYS = {"name", "path", "sha256"}
_ANCHOR_ARM_KEYS = {
    "arm_id", "model_id", "path", "sha256", "step", "role", "allowed_use",
}
_SERVING_KEYS = {
    "device", "batch", "threads", "interop_threads", "seed", "image_height",
    "image_width", "width_multiple", "decoder", "blank", "beam", "lm",
    "normalization", "dtype", "layout", "grayscale", "horizontal_flip",
    "resample", "canvas_value", "content_origin_after_flip", "intensity_scale",
    "deterministic_algorithms", "charset", "num_classes",
    "strict_state_dict_load", "pretrained",
}
_AUTOMATION_KEYS = {
    "ask_owner_once_in_plain_language", "include_recommendation",
    "if_unanswered_ask_boss_once", "boss_request_scope", "if_boss_unavailable",
    "boss_unavailable_trigger", "max_boss_requests_per_question",
    "never_bypass_explicit_prohibitions",
}
_BOSS_UNAVAILABLE_VALUE = (
    "record_unavailability_and_Kimi_chooses_best_conservative_authorized_option"
)

_CARD_KEYS = {
    "schema_version", "run_id", "approvals", "cohort", "manifests",
    "source_map", "arms", "serving", "environment", "source", "output",
    "prohibitions",
}
_APPROVAL_KEYS = {"owner_decision", "policy", "delegation"}
_DOCUMENT_REF_KEYS = {"path", "sha256"}
_COHORT_KEYS = {"cohort_id", "cohort_role", "row_count", "uid_sequence", "book_counts"}
_CARD_MANIFEST_KEYS = {"name", "path", "sha256"}
_SOURCE_MAP_KEYS = {
    "old_image_root", "new_image_root", "conversion_summary", "source_proposal",
    "scope", "historical_reproduction",
}
_CARD_ARM_KEYS = {"arm_id", "model_id", "path", "sha256", "step", "role"}
_ENVIRONMENT_KEYS = {"python", "torch", "numpy", "pillow", "timm"}
_SOURCE_KEYS = {"runner", "owned_recogniser", "hrnet_ctc"}
_PROHIBITION_KEYS = {
    "diagnostic_only", "certifying", "interpretation_allowed", "training_allowed",
    "official_validation_allowed", "model_selection_allowed",
    "certification_allowed", "locked_test_read_allowed", "logit_capture",
    "scoring_allowed", "historical_reproduction",
}
_PROHIBITION_TRUE = {"diagnostic_only"}

_PROPOSAL_KEYS = {
    "schema", "proposal_id", "status", "approval_status", "scope",
    "inference_allowed", "capture_preflight", "owner_decision_sha256",
    "parent_repo", "old_image_root", "new_image_root", "conversion_summary",
    "manifests", "row_count", "book_counts", "tree_sha256", "rows",
}
_PROPOSAL_ROW_KEYS = {
    "uid", "relative_path", "book", "raw_sha256", "width", "height", "mode",
    "format",
}

_ROW_KEYS = {
    "record_type", "index", "uid", "book", "source_path", "image_sha256",
    "image_width", "image_height", "image_mode", "image_format",
    "tensor_sha256", "tensor_shape", "tensor_dtype", "logits_shape",
    "logits_dtype", "logits_finite", "prediction", "prediction_sha256",
    "prediction_codepoints", "elapsed_ms", "row_sha256",
}
_HEADER_KEYS = {
    "record_type", "schema_version", "run_id", "card_path", "card_sha256",
    "trust_anchor_path", "trust_anchor_sha256", "arm", "checkpoint_sha256",
    "cohort", "manifests", "conversion_summary_sha256",
    "source_proposal_sha256", "source_tree_sha256", "charset", "backbone",
    "source_digest", "environment_digest", "serving_config_digest",
    "prohibitions", "created_at_utc",
}
_TRAILER_KEYS = {
    "record_type", "row_count", "empty_prediction_count", "row_hash_chain",
    "completed_at_utc",
}
_ROW_HASH_KEYS = (
    "index", "uid", "book", "source_path", "image_sha256", "image_width",
    "image_height", "image_mode", "image_format", "tensor_sha256",
    "tensor_shape", "tensor_dtype", "logits_shape", "logits_dtype",
    "logits_finite", "prediction", "prediction_sha256", "prediction_codepoints",
)


class CaptureError(Exception):
    """A fixed-code error whose details never include reference/prediction text."""

    def __init__(self, code: str, exit_code: int = 2, **details: Any) -> None:
        super().__init__(code)
        self.code = code
        self.exit_code = exit_code
        self.details = {key: value for key, value in details.items()
                        if key in _REASON_KEYS and value is not None}

    def reason(self) -> dict[str, Any]:
        return {"code": self.code, **self.details}


class EvidenceError(CaptureError):
    """A valid card failed evidence checks; preflight records BLOCKED_NO_INFERENCE."""

    def __init__(self, code: str, **details: Any) -> None:
        super().__init__(code, exit_code=3, **details)


class OutputConflictError(CaptureError):
    def __init__(self, code: str, **details: Any) -> None:
        super().__init__(code, exit_code=4, **details)


class RuntimeFailure(CaptureError):
    def __init__(self, code: str, **details: Any) -> None:
        super().__init__(code, exit_code=5, **details)


@dataclass(frozen=True)
class CardState:
    path: Path
    sidecar_path: Path
    sha256: str
    sidecar_sha256: str
    data: dict[str, Any]


@dataclass
class Evidence:
    manifest_rows: list[dict[str, str]]
    images: list[dict[str, Any]]
    arms: list[dict[str, Any]]
    serving_config: dict[str, Any]
    serving_config_digest: str
    charset_sha256: str
    source_digest: str
    environment_digest: str


@dataclass
class JournalInfo:
    arm_id: str
    path: Path
    sha256: str
    row_count: int
    empty_prediction_count: int
    row_hash_chain: str
    header: dict[str, Any]
    rows: list[dict[str, Any]]


@dataclass
class InferenceState:
    """Truthful, failure-sticky marker for an attempted model forward."""

    executed: bool = False

    def note_forward(self) -> None:
        self.executed = True


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _expect_obj(value: Any, keys: set[str], where: str,
                code: str = "CARD_SCHEMA") -> dict[str, Any]:
    if type(value) is not dict:
        raise CaptureError(code, field=where)
    missing = sorted(keys - set(value))
    extra = sorted(set(value) - keys)
    if missing or extra:
        raise CaptureError(code, field=where)
    return value


def _expect_str(value: Any, where: str, code: str = "CARD_SCHEMA") -> str:
    if type(value) is not str or not value:
        raise CaptureError(code, field=where)
    return value


def _expect_int(value: Any, where: str, code: str = "CARD_SCHEMA") -> int:
    if type(value) is not int:
        raise CaptureError(code, field=where)
    return value


def _expect_bool(value: Any, where: str, code: str = "CARD_SCHEMA") -> bool:
    if type(value) is not bool:
        raise CaptureError(code, field=where)
    return value


def _expect_sha(value: Any, where: str, code: str = "CARD_SCHEMA") -> str:
    if type(value) is not str or not _HEX_RE.fullmatch(value):
        raise CaptureError("CARD_PLACEHOLDER" if code == "CARD_SCHEMA" else code,
                           field=where)
    if value == "0" * 64:
        raise CaptureError("CARD_PLACEHOLDER", field=where)
    return value


def _json_loads_strict(text: str, where: str,
                       code: str = "CARD_SCHEMA") -> Any:
    def no_constant(token: str) -> Any:
        raise ValueError(token)

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        return json.loads(text, object_pairs_hook=pairs,
                          parse_constant=no_constant)
    except (ValueError, TypeError):
        raise CaptureError(code, field=where) from None


def _fsync_dir(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json_exclusive(path: Path, value: Any) -> str:
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(path, flags, 0o644)
    except FileExistsError:
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(path)) from None
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        raise OutputConflictError("OUTPUT_WRITE_FAILED", path=str(path)) from None
    _fsync_dir(path.parent)
    return _sha256_bytes(data)


def _path_error(code: str, exit_code: int, **details: Any) -> CaptureError:
    if exit_code == 3:
        return EvidenceError(code, **details)
    return CaptureError(code, exit_code=exit_code, **details)


def _ensure_no_symlinks(path: Path, *, require_exists: bool = False,
                        code: str = "PATH_SYMLINK",
                        exit_code: int = 3) -> None:
    absolute = Path(os.path.abspath(path))
    parts = absolute.parts
    current = Path(parts[0])
    for part in parts[1:]:
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            if require_exists:
                raise _path_error("PATH_MISSING", exit_code, path=str(path)) from None
            return
        except OSError:
            raise _path_error("PATH_UNREADABLE", exit_code, path=str(path)) from None
        if stat.S_ISLNK(mode):
            raise _path_error(code, exit_code, path=str(path)) from None
    if require_exists and not os.path.exists(absolute):
        raise _path_error("PATH_MISSING", exit_code, path=str(path))


def _read_regular_file(path: Path, *, exit_code: int = 3) -> bytes:
    if _banned(Path(os.path.abspath(path))):
        raise _path_error("PATH_FORBIDDEN", exit_code, path=str(path))
    _ensure_no_symlinks(path, require_exists=True, exit_code=exit_code)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise _path_error("PATH_MISSING", exit_code, path=str(path)) from None
    except OSError:
        raise _path_error("PATH_UNREADABLE", exit_code, path=str(path)) from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _path_error("PATH_NOT_REGULAR", exit_code, path=str(path))
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError:
        raise _path_error("PATH_UNREADABLE", exit_code, path=str(path)) from None
    finally:
        os.close(fd)


def _checkpoint_sha256(path: Path) -> str:
    if _banned(Path(os.path.abspath(path))):
        raise EvidenceError("PATH_FORBIDDEN", path=str(path))
    _ensure_no_symlinks(path, require_exists=True)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise EvidenceError("CHECKPOINT_MISSING", path=str(path)) from None
    except OSError:
        raise EvidenceError("CHECKPOINT_UNREADABLE", path=str(path)) from None
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise EvidenceError("CHECKPOINT_NOT_REGULAR", path=str(path))
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    except OSError:
        raise EvidenceError("CHECKPOINT_UNREADABLE", path=str(path)) from None
    finally:
        os.close(fd)
    return digest.hexdigest()


def _repo_relative_path(value: Any, where: str,
                        code: str = "CARD_SCHEMA") -> Path:
    text = _expect_str(value, where, code)
    candidate = Path(text)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise CaptureError(code, field=where)
    root = Path(os.path.abspath(_REPO_ROOT))
    absolute = Path(os.path.abspath(root / candidate))
    try:
        if os.path.commonpath((str(root), str(absolute))) != str(root):
            raise CaptureError(code, field=where)
    except ValueError:
        raise CaptureError(code, field=where) from None
    return absolute


def _absolute_path(value: Any, where: str, code: str = "CARD_SCHEMA") -> Path:
    text = _expect_str(value, where, code)
    candidate = Path(text)
    if not candidate.is_absolute():
        raise CaptureError(code, field=where)
    return Path(os.path.abspath(candidate))


def _banned_component(part: str) -> bool:
    return part.casefold() in _BANNED_PARTS


def _banned(path: Path) -> bool:
    return any(_banned_component(part) for part in path.parts)


def _runtime_versions() -> dict[str, str]:
    # Card validation requires exact str; torch.__version__ is a str subclass.
    return {
        "python": str(platform.python_version()),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "pillow": str(PIL.__version__),
        "timm": str(timm.__version__),
    }


def _uid_range(sequence: str, row_count: int) -> list[str]:
    match = _UID_SEQUENCE_RE.fullmatch(sequence)
    if match is None:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.uid_sequence")
    prefix_start, start_text, prefix_end, end_text = match.groups()
    if prefix_start != prefix_end or len(start_text) != len(end_text):
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.uid_sequence")
    start = int(start_text)
    end = int(end_text)
    if end < start or end - start + 1 != row_count:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.row_count")
    width = len(start_text)
    return [f"{prefix_start}{number:0{width}d}" for number in range(start, end + 1)]


def _validate_serving(value: Any, where: str,
                      code: str = "CARD_CONTRACT") -> dict[str, Any]:
    serving = _expect_obj(value, _SERVING_KEYS, where, code)
    expected = {
        "device": "cpu",
        "batch": 1,
        "threads": 1,
        "interop_threads": 1,
        "seed": 0,
        "image_height": _IMAGE_HEIGHT,
        "image_width": _IMAGE_WIDTH,
        "width_multiple": _WIDTH_MULTIPLE,
        "decoder": "greedy",
        "blank": 0,
        "beam": None,
        "lm": None,
        "normalization": "none",
        "dtype": "float32",
        "layout": None,
        "grayscale": True,
        "horizontal_flip": True,
        "resample": "bicubic",
        "canvas_value": 255,
        "content_origin_after_flip": "x=0,y=0",
        "intensity_scale": "divide_by_255",
        "deterministic_algorithms": True,
        "charset": "build_charset()",
        "num_classes": _CLASS_COUNT,
        "strict_state_dict_load": True,
        "pretrained": False,
    }
    if serving != expected:
        raise CaptureError(code, field=where)
    return serving


def _validate_anchor(data: Any) -> dict[str, Any]:
    anchor = _expect_obj(data, _ANCHOR_KEYS, "anchor", "ANCHOR_SCHEMA")
    if anchor["schema"] != ANCHOR_SCHEMA_VERSION:
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.schema")
    for key in ("decision_id", "decision_channel", "thread_id", "decided_at",
                "decided_by", "delegated_to", "owner_instruction",
                "plain_language_decision", "best_results_meaning"):
        _expect_str(anchor[key], f"anchor.{key}", "ANCHOR_SCHEMA")
    if anchor["best_results_meaning"] != BEST_RESULTS_MEANING:
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.best_results_meaning")
    if _expect_bool(anchor["model_selected_by_results"],
                    "anchor.model_selected_by_results", "ANCHOR_SCHEMA"):
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.model_selected_by_results")
    if not _expect_bool(anchor["arms_fixed_before_capture"],
                        "anchor.arms_fixed_before_capture", "ANCHOR_SCHEMA"):
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.arms_fixed_before_capture")
    decision_ref = _expect_obj(anchor["owner_decision_ref"], _ANCHOR_REF_KEYS,
                               "anchor.owner_decision_ref", "ANCHOR_SCHEMA")
    decision_id = _expect_str(decision_ref["decision_id"],
                              "anchor.owner_decision_ref.decision_id",
                              "ANCHOR_SCHEMA")
    if decision_id != OWNER_DECISION_ID:
        raise CaptureError("ANCHOR_SCHEMA",
                           field="anchor.owner_decision_ref.decision_id")
    decision_sha = _expect_sha(decision_ref["sha256"],
                              "anchor.owner_decision_ref.sha256", "ANCHOR_SCHEMA")
    if decision_sha != OWNER_DECISION_SHA256:
        raise CaptureError("ANCHOR_SCHEMA",
                           field="anchor.owner_decision_ref.sha256")

    choices = _expect_obj(anchor["choices"], _ANCHOR_CHOICE_KEYS, "anchor.choices",
                          "ANCHOR_SCHEMA")
    source_choice = _expect_obj(choices["source_map_and_tree"],
                                _SOURCE_CHOICE_KEYS,
                                "anchor.choices.source_map_and_tree",
                                "ANCHOR_SCHEMA")
    if source_choice["value"] != "approve":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.source_map.value")
    if source_choice["selected_by"] != "Kimi_under_explicit_owner_delegation":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.source_map.selected_by")
    _expect_str(source_choice["rationale"], "anchor.source_map.rationale",
                "ANCHOR_SCHEMA")
    if source_choice["allowed_use"] != "diagnostic_capture_only_non_reproduction":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.source_map.allowed_use")
    conversion = _expect_obj(source_choice["conversion_summary"],
                             _CONVERSION_KEYS, "anchor.conversion_summary",
                             "ANCHOR_SCHEMA")
    proposal_ref = _expect_obj(source_choice["source_proposal"],
                               _PROPOSAL_REF_KEYS, "anchor.source_proposal",
                               "ANCHOR_SCHEMA")
    print_pro = _expect_obj(choices["print_pro_artifact"],
                            _PRINT_PRO_CHOICE_KEYS,
                            "anchor.choices.print_pro_artifact",
                            "ANCHOR_SCHEMA")
    if print_pro["value"] != "approve":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.print_pro.value")
    if print_pro["selected_by"] != "Kimi_under_explicit_owner_delegation":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.print_pro.selected_by")
    _expect_str(print_pro["rationale"], "anchor.print_pro.rationale",
                "ANCHOR_SCHEMA")
    if print_pro["artifact_id"] != "PRINT-PRO-QUARANTINED":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.print_pro.artifact_id")
    _expect_sha(print_pro["sha256"], "anchor.print_pro.sha256", "ANCHOR_SCHEMA")
    if print_pro["allowed_use"] != "diagnostic_capture_only":
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.print_pro.allowed_use")
    for key in ("scoring_authorized_by_this_choice", "training_authorized",
                "model_selection_authorized", "certification_authorized",
                "logit_capture_authorized"):
        if _expect_bool(print_pro[key], f"anchor.print_pro.{key}",
                        "ANCHOR_SCHEMA"):
            raise CaptureError("ANCHOR_SCHEMA", field=f"anchor.print_pro.{key}")

    contract = _expect_obj(anchor["capture_contract"], _ANCHOR_CONTRACT_KEYS,
                           "anchor.capture_contract", "ANCHOR_SCHEMA")
    if contract["schema"] != SCHEMA_VERSION:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.schema")
    run_id = _expect_str(contract["run_id"], "capture_contract.run_id",
                         "ANCHOR_SCHEMA")
    card_path = _absolute_path(contract["card_path"], "capture_contract.card_path",
                               "ANCHOR_SCHEMA")
    output_root = _absolute_path(contract["output_root"],
                                 "capture_contract.output_root", "ANCHOR_SCHEMA")
    cohort_id = _expect_str(contract["cohort_id"], "capture_contract.cohort_id",
                            "ANCHOR_SCHEMA")
    cohort_role = _expect_str(contract["cohort_role"],
                              "capture_contract.cohort_role", "ANCHOR_SCHEMA")
    row_count = _expect_int(contract["row_count"], "capture_contract.row_count",
                            "ANCHOR_SCHEMA")
    if row_count < 1:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.row_count")
    uid_sequence = _expect_str(contract["uid_sequence"],
                               "capture_contract.uid_sequence", "ANCHOR_SCHEMA")
    uids = _uid_range(uid_sequence, row_count)
    book_counts_raw = contract["book_counts"]
    if type(book_counts_raw) is not dict or not book_counts_raw:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.book_counts")
    book_counts: dict[str, int] = {}
    for book, count in book_counts_raw.items():
        if type(book) is not str or not _SAFE_NAME_RE.fullmatch(book):
            raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.book_counts")
        book_counts[book] = _expect_int(count, "capture_contract.book_counts",
                                        "ANCHOR_SCHEMA")
    if sum(book_counts.values()) != row_count:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.book_counts")

    manifests_raw = contract["manifests"]
    if type(manifests_raw) is not list or len(manifests_raw) != 2:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.manifests")
    manifests: list[dict[str, str]] = []
    for index, item in enumerate(manifests_raw):
        entry = _expect_obj(item, _ANCHOR_MANIFEST_KEYS,
                            f"capture_contract.manifests[{index}]", "ANCHOR_SCHEMA")
        name = _expect_str(entry["name"], "manifest.name", "ANCHOR_SCHEMA")
        if name != _MANIFEST_NAMES[index]:
            raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.manifests")
        manifests.append({
            "name": name,
            "path": _expect_str(entry["path"], "manifest.path", "ANCHOR_SCHEMA"),
            "sha256": _expect_sha(entry["sha256"], "manifest.sha256",
                                  "ANCHOR_SCHEMA"),
        })
    _repo_relative_path(manifests[0]["path"], "manifest.path", "ANCHOR_SCHEMA")
    _repo_relative_path(manifests[1]["path"], "manifest.path", "ANCHOR_SCHEMA")

    arms_raw = contract["arms"]
    if type(arms_raw) is not list or len(arms_raw) != 2:
        raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.arms")
    arms: list[dict[str, Any]] = []
    for index, item in enumerate(arms_raw):
        entry = _expect_obj(item, _ANCHOR_ARM_KEYS,
                            f"capture_contract.arms[{index}]", "ANCHOR_SCHEMA")
        arm_id = _expect_str(entry["arm_id"], "arm.arm_id", "ANCHOR_SCHEMA")
        if arm_id != _ARM_ORDER[index] or not _SAFE_NAME_RE.fullmatch(arm_id):
            raise CaptureError("ANCHOR_SCHEMA", field="capture_contract.arms")
        expected_step, expected_role = _ARM_STEPS[arm_id]
        step = _expect_int(entry["step"], "arm.step", "ANCHOR_SCHEMA")
        role = _expect_str(entry["role"], "arm.role", "ANCHOR_SCHEMA")
        if step != expected_step or role != expected_role:
            raise CaptureError("ANCHOR_SCHEMA",
                               field=f"capture_contract.arms[{index}]")
        arms.append({
            "arm_id": arm_id,
            "model_id": _expect_str(entry["model_id"], "arm.model_id",
                                    "ANCHOR_SCHEMA"),
            "path": _expect_str(entry["path"], "arm.path", "ANCHOR_SCHEMA"),
            "sha256": _expect_sha(entry["sha256"], "arm.sha256", "ANCHOR_SCHEMA"),
            "allowed_use": _expect_str(entry["allowed_use"], "arm.allowed_use",
                                       "ANCHOR_SCHEMA"),
            "step": step,
            "role": role,
        })
        _repo_relative_path(arms[index]["path"], "arm.path", "ANCHOR_SCHEMA")
    if arms[0]["allowed_use"] != "black_box_scoring_only":
        raise CaptureError("ANCHOR_SCHEMA", field="arms[0].allowed_use")
    if arms[1]["allowed_use"] != "diagnostic_capture_only":
        raise CaptureError("ANCHOR_SCHEMA", field="arms[1].allowed_use")

    serving = _validate_serving(contract["serving"],
                                "capture_contract.serving", "ANCHOR_SCHEMA")
    flags = {}
    for key in ("logit_capture", "scoring", "historical_reproduction",
                "interpretation_allowed", "training_allowed",
                "official_validation_allowed", "model_selection_allowed",
                "certification_allowed", "locked_test_read_allowed"):
        if _expect_bool(contract[key], f"capture_contract.{key}", "ANCHOR_SCHEMA"):
            raise CaptureError("ANCHOR_SCHEMA", field=f"capture_contract.{key}")
        flags[key] = False

    automation = _expect_obj(anchor["automation_escalation"], _AUTOMATION_KEYS,
                             "anchor.automation_escalation", "ANCHOR_SCHEMA")
    for key in ("ask_owner_once_in_plain_language", "include_recommendation",
                "if_unanswered_ask_boss_once",
                "never_bypass_explicit_prohibitions"):
        if not _expect_bool(automation[key], f"anchor.automation.{key}",
                            "ANCHOR_SCHEMA"):
            raise CaptureError("ANCHOR_SCHEMA", field=f"anchor.automation.{key}")
    if automation["boss_request_scope"] != "single_issue_no_search_inline_evidence":
        raise CaptureError("ANCHOR_SCHEMA",
                           field="anchor.automation.boss_request_scope")
    if automation["if_boss_unavailable"] != _BOSS_UNAVAILABLE_VALUE:
        raise CaptureError("ANCHOR_SCHEMA",
                           field="anchor.automation.if_boss_unavailable")
    trigger = automation["boss_unavailable_trigger"]
    if type(trigger) is not list or tuple(trigger) != BOSS_UNAVAILABLE_TRIGGER:
        raise CaptureError("ANCHOR_SCHEMA",
                           field="anchor.automation.boss_unavailable_trigger")
    if _expect_int(automation["max_boss_requests_per_question"],
                   "anchor.automation.max_boss_requests_per_question",
                   "ANCHOR_SCHEMA") != 1:
        raise CaptureError("ANCHOR_SCHEMA",
                           field="anchor.automation.max_boss_requests_per_question")
    prohibitions = anchor["unchanged_prohibitions"]
    if (type(prohibitions) is not list or not prohibitions
            or any(type(item) is not str or not item for item in prohibitions)):
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.unchanged_prohibitions")

    conversion_path = _expect_str(conversion["path"], "anchor.conversion.path",
                                  "ANCHOR_SCHEMA")
    conversion_sha = _expect_sha(conversion["sha256"], "anchor.conversion.sha256",
                                 "ANCHOR_SCHEMA")
    proposal_path = _expect_str(proposal_ref["path"], "anchor.proposal.path",
                                "ANCHOR_SCHEMA")
    proposal_sha = _expect_sha(proposal_ref["sha256"], "anchor.proposal.sha256",
                               "ANCHOR_SCHEMA")
    proposal_tree = _expect_sha(proposal_ref["tree_sha256"],
                                "anchor.proposal.tree_sha256", "ANCHOR_SCHEMA")
    proposal_rows = _expect_int(proposal_ref["row_count"],
                                "anchor.proposal.row_count", "ANCHOR_SCHEMA")
    old_root = _absolute_path(source_choice["old_image_root"],
                              "anchor.source_map.old_root", "ANCHOR_SCHEMA")
    new_root = _absolute_path(source_choice["new_image_root"],
                              "anchor.source_map.new_root", "ANCHOR_SCHEMA")
    if proposal_rows != row_count:
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.proposal.row_count")
    if source_choice["old_image_root"] != str(old_root):
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.source_map.old_root")
    if source_choice["new_image_root"] != str(new_root):
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.source_map.new_root")
    if print_pro["path"] != arms[1]["path"] or print_pro["sha256"] != arms[1]["sha256"]:
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.print_pro")

    return {
        "anchor_path": Path(os.path.abspath(TRUST_ANCHOR_PATH)),
        "anchor_sha256": TRUST_ANCHOR_SHA256,
        "decision_id": decision_id,
        "decision_sha256": decision_sha,
        "run_id": run_id,
        "card_path": card_path,
        "output_root": output_root,
        "cohort_id": cohort_id,
        "cohort_role": cohort_role,
        "row_count": row_count,
        "uid_sequence": uid_sequence,
        "uids": uids,
        "book_counts": book_counts,
        "manifests": manifests,
        "arms": arms,
        "serving": serving,
        "old_image_root": str(old_root),
        "new_image_root": str(new_root),
        "conversion": {"path": conversion_path, "sha256": conversion_sha},
        "proposal": {
            "path": proposal_path, "sha256": proposal_sha,
            "tree_sha256": proposal_tree, "row_count": proposal_rows,
        },
        "print_pro": print_pro,
        "flags": flags,
    }


def _load_anchor() -> dict[str, Any]:
    path = Path(os.path.abspath(TRUST_ANCHOR_PATH))
    _ensure_no_symlinks(path, require_exists=True, code="ANCHOR_SYMLINK",
                        exit_code=2)
    data = _read_regular_file(path, exit_code=2)
    actual = _sha256_bytes(data)
    if actual != TRUST_ANCHOR_SHA256:
        raise CaptureError("ANCHOR_HASH", path=str(path),
                           expected_sha256=TRUST_ANCHOR_SHA256,
                           actual_sha256=actual)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise CaptureError("ANCHOR_SCHEMA", path=str(path)) from None
    parsed = _json_loads_strict(text, "anchor", "ANCHOR_SCHEMA")
    return _validate_anchor(parsed)


def _resolve_document(value: Any, where: str) -> Path:
    text = _expect_str(value, where)
    candidate = Path(text)
    if candidate.is_absolute():
        path = Path(os.path.abspath(candidate))
    else:
        path = _repo_relative_path(text, where)
    _ensure_no_symlinks(path, require_exists=True, exit_code=2)
    return path


def _find_record(records: Any, key: str, value: str, where: str) -> dict[str, Any]:
    if type(records) is not list:
        raise CaptureError("APPROVAL_CONTENT", field=where)
    for record in records:
        if type(record) is dict and record.get(key) == value:
            return record
    raise CaptureError("APPROVAL_CONTENT", field=where)


def _validate_decision(data: Any, contract: dict[str, Any]) -> None:
    if type(data) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision")
    if data.get("schema_version") != "qalam-owner-decision/1":
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.schema")
    if data.get("decision_id") != contract["decision_id"]:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.id")
    answers = data.get("answers")
    if type(answers) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.answers")
    baselines = answers.get("A_baselines")
    cohort = answers.get("B_print_val_select_3709_capture")
    if type(baselines) is not dict or type(cohort) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.answers")
    if baselines.get("value") != "approve":
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.baselines")
    artifacts = baselines.get("artifacts")
    if type(artifacts) is not list or contract["arms"][0]["model_id"] not in artifacts:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.baselines")
    if baselines.get("scope") != "ocr_performance_comparison_only":
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.baselines.scope")
    if baselines.get("allowed_use") != "black_box_scoring_only":
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.baselines.use")
    for key in ("training_or_fine_tuning_authorized",):
        if _expect_bool(baselines.get(key), f"owner_decision.baselines.{key}",
                        "APPROVAL_CONTENT"):
            raise CaptureError("APPROVAL_CONTENT",
                               field=f"owner_decision.baselines.{key}")
    if cohort.get("value") != "approve":
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.cohort")
    if cohort.get("cohort_id") != contract["cohort_id"]:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.cohort.id")
    if cohort.get("scope") != "troubleshooting_and_diagnostic_analysis_only":
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.cohort.scope")
    if cohort.get("cohort_role") != contract["cohort_role"]:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision.cohort.role")
    for key in ("training_authorized", "official_validation_authorized",
                "model_selection_authorized", "certification_authorized",
                "locked_test_read_authorized"):
        if _expect_bool(cohort.get(key), f"owner_decision.cohort.{key}",
                        "APPROVAL_CONTENT"):
            raise CaptureError("APPROVAL_CONTENT",
                               field=f"owner_decision.cohort.{key}")


def _validate_policy(data: Any, contract: dict[str, Any],
                     decision_sha: str, manifests: list[dict[str, str]]) -> None:
    if type(data) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="policy")
    if data.get("schema_version") != "qalam-owner-operating-policy/1":
        raise CaptureError("APPROVAL_CONTENT", field="policy.schema")
    revision = data.get("revision")
    if type(revision) is not int or revision < 3:
        raise CaptureError("APPROVAL_CONTENT", field="policy.revision")
    decision_ref = data.get("decision_ref")
    if type(decision_ref) is not dict or decision_ref.get("decision_id") != contract["decision_id"]:
        raise CaptureError("APPROVAL_CONTENT", field="policy.decision_ref")
    if decision_ref.get("sha256") != decision_sha:
        raise CaptureError("APPROVAL_CONTENT", field="policy.decision_ref.sha256")
    delegation_ref = data.get("delegation_ref")
    if type(delegation_ref) is not dict or delegation_ref.get("sha256") != contract["anchor_sha256"]:
        raise CaptureError("APPROVAL_CONTENT", field="policy.delegation_ref")
    candidate = data.get("dev_val_candidate")
    if type(candidate) is not dict or candidate.get("cohort_id") != contract["cohort_id"]:
        raise CaptureError("APPROVAL_CONTENT", field="policy.dev_val_candidate")
    source_map = candidate.get("source_map_approval")
    if type(source_map) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="policy.source_map_approval")
    expected_map = {
        "old_image_root": contract["old_image_root"],
        "new_image_root": contract["new_image_root"],
        "conversion_summary_sha256": contract["conversion"]["sha256"],
        "source_proposal_sha256": contract["proposal"]["sha256"],
        "source_tree_sha256": contract["proposal"]["tree_sha256"],
        "row_count": contract["row_count"],
    }
    for key, expected in expected_map.items():
        if source_map.get(key) != expected:
            raise CaptureError("APPROVAL_CONTENT", field=f"policy.source_map.{key}")
    for key in ("training_authorized", "historical_reproduction_allowed"):
        if _expect_bool(source_map.get(key), f"policy.source_map.{key}",
                        "APPROVAL_CONTENT"):
            raise CaptureError("APPROVAL_CONTENT", field=f"policy.source_map.{key}")
    fields = candidate.get("val_sha256"), candidate.get("val_eval_sha256")
    if fields != (manifests[0]["sha256"], manifests[1]["sha256"]):
        raise CaptureError("APPROVAL_CONTENT", field="policy.dev_val_candidate.hashes")
    registry = data.get("diagnostic_artifact_registry")
    if type(registry) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="policy.diagnostic_registry")
    record = _find_record(registry.get("records"), "artifact_id",
                          contract["print_pro"]["artifact_id"],
                          "policy.diagnostic_registry")
    if record.get("path") != contract["arms"][1]["path"] or record.get("model_sha256") != contract["arms"][1]["sha256"]:
        raise CaptureError("APPROVAL_CONTENT", field="policy.print_pro")
    if record.get("allowed_use") != "diagnostic_capture_only":
        raise CaptureError("APPROVAL_CONTENT", field="policy.print_pro.use")
    for key in ("scoring_authorized", "training_authorized",
                "model_selection_authorized", "certification_eligible",
                "logit_capture_authorized"):
        if _expect_bool(record.get(key), f"policy.print_pro.{key}",
                        "APPROVAL_CONTENT"):
            raise CaptureError("APPROVAL_CONTENT", field=f"policy.print_pro.{key}")
    baseline = data.get("baseline_registry")
    if type(baseline) is not dict:
        raise CaptureError("APPROVAL_CONTENT", field="policy.baseline_registry")
    base_record = _find_record(baseline.get("records"), "baseline_id",
                               contract["arms"][0]["model_id"],
                               "policy.baseline_registry")
    if base_record.get("path") != contract["arms"][0]["path"] or base_record.get("model_sha256") != contract["arms"][0]["sha256"]:
        raise CaptureError("APPROVAL_CONTENT", field="policy.baseline")
    if base_record.get("allowed_use") != "black_box_scoring_only":
        raise CaptureError("APPROVAL_CONTENT", field="policy.baseline.use")
    if _expect_bool(base_record.get("training_authorized"),
                    "policy.baseline.training", "APPROVAL_CONTENT"):
        raise CaptureError("APPROVAL_CONTENT", field="policy.baseline.training")
    if _expect_bool(base_record.get("certification_eligible"),
                    "policy.baseline.certification", "APPROVAL_CONTENT"):
        raise CaptureError("APPROVAL_CONTENT",
                           field="policy.baseline.certification")


def _load_card(card_argument: str | Path, contract: dict[str, Any]) -> CardState:
    if not isinstance(card_argument, (str, Path)):
        raise CaptureError("CARD_PATH")
    card_path = Path(os.path.abspath(card_argument))
    if str(card_path) != str(contract["card_path"]):
        raise CaptureError("CARD_PATH", path=str(card_path))
    if _banned(card_path):
        raise CaptureError("CARD_PATH_FORBIDDEN", path=str(card_path))
    _ensure_no_symlinks(card_path, require_exists=True, code="CARD_SYMLINK",
                        exit_code=2)
    card_bytes = _read_regular_file(card_path, exit_code=2)
    card_sha = _sha256_bytes(card_bytes)
    sidecar_path = Path(str(card_path) + ".sha256")
    _ensure_no_symlinks(sidecar_path, require_exists=True, code="CARD_SYMLINK",
                        exit_code=2)
    sidecar_bytes = _read_regular_file(sidecar_path, exit_code=2)
    try:
        sidecar_text = sidecar_bytes.decode("ascii")
    except UnicodeDecodeError:
        raise CaptureError("CARD_SIDECAR", path=str(sidecar_path)) from None
    if sidecar_text != card_sha + "\n":
        raise CaptureError("CARD_SIDECAR", path=str(sidecar_path))
    sidecar_sha = _sha256_bytes(sidecar_bytes)
    try:
        text = card_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise CaptureError("CARD_SCHEMA", path=str(card_path)) from None
    data = _json_loads_strict(text, "card", "CARD_SCHEMA")
    _validate_card(data, contract)
    state = CardState(card_path, sidecar_path, card_sha, sidecar_sha, data)
    _validate_approvals(state, contract)
    return state


def _validate_card(data: Any, contract: dict[str, Any]) -> None:
    card = _expect_obj(data, _CARD_KEYS, "card")
    if card["schema_version"] != SCHEMA_VERSION:
        raise CaptureError("CARD_SCHEMA", field="card.schema_version")
    if card["run_id"] != contract["run_id"]:
        raise CaptureError("CARD_CONTRACT", field="card.run_id")
    approvals = _expect_obj(card["approvals"], _APPROVAL_KEYS, "card.approvals")
    for name in ("owner_decision", "policy"):
        _expect_obj(approvals[name], _DOCUMENT_REF_KEYS, f"card.approvals.{name}")
        _expect_sha(approvals[name]["sha256"], f"card.approvals.{name}.sha256")
        _expect_str(approvals[name]["path"], f"card.approvals.{name}.path")
    _expect_obj(approvals["delegation"], _DOCUMENT_REF_KEYS,
                "card.approvals.delegation")
    _expect_sha(approvals["delegation"]["sha256"],
                "card.approvals.delegation.sha256")
    if approvals["delegation"]["path"] != str(contract["anchor_path"]) or approvals["delegation"]["sha256"] != contract["anchor_sha256"]:
        raise CaptureError("CARD_CONTRACT", field="card.approvals.delegation")
    if approvals["owner_decision"]["sha256"] != contract["decision_sha256"]:
        raise CaptureError("CARD_CONTRACT", field="card.approvals.owner_decision")

    cohort = _expect_obj(card["cohort"], _COHORT_KEYS, "card.cohort")
    expected_cohort = {
        "cohort_id": contract["cohort_id"],
        "cohort_role": contract["cohort_role"],
        "row_count": contract["row_count"],
        "uid_sequence": contract["uid_sequence"],
        "book_counts": contract["book_counts"],
    }
    if cohort != expected_cohort:
        raise CaptureError("CARD_CONTRACT", field="card.cohort")

    manifests_raw = card["manifests"]
    if type(manifests_raw) is not list or len(manifests_raw) != 2:
        raise CaptureError("CARD_SCHEMA", field="card.manifests")
    card_manifests: list[dict[str, str]] = []
    for index, item in enumerate(manifests_raw):
        entry = _expect_obj(item, _CARD_MANIFEST_KEYS,
                            f"card.manifests[{index}]")
        card_manifests.append({
            "name": _expect_str(entry["name"], "card.manifest.name"),
            "path": _expect_str(entry["path"], "card.manifest.path"),
            "sha256": _expect_sha(entry["sha256"], "card.manifest.sha256"),
        })
    if card_manifests != contract["manifests"]:
        raise CaptureError("CARD_CONTRACT", field="card.manifests")

    source_map = _expect_obj(card["source_map"], _SOURCE_MAP_KEYS,
                             "card.source_map")
    expected_proposal = {
        "path": contract["proposal"]["path"],
        "sha256": contract["proposal"]["sha256"],
        "tree_sha256": contract["proposal"]["tree_sha256"],
        "row_count": contract["proposal"]["row_count"],
    }
    expected_source_map = {
        "old_image_root": contract["old_image_root"],
        "new_image_root": contract["new_image_root"],
        "conversion_summary": contract["conversion"],
        "source_proposal": expected_proposal,
        "scope": "diagnostic_capture_only/non_reproduction",
        "historical_reproduction": False,
    }
    if source_map != expected_source_map:
        raise CaptureError("CARD_CONTRACT", field="card.source_map")

    arms_raw = card["arms"]
    if type(arms_raw) is not list or len(arms_raw) != 2:
        raise CaptureError("CARD_SCHEMA", field="card.arms")
    card_arms: list[dict[str, Any]] = []
    for index, item in enumerate(arms_raw):
        entry = _expect_obj(item, _CARD_ARM_KEYS, f"card.arms[{index}]")
        card_arms.append({
            "arm_id": _expect_str(entry["arm_id"], "card.arm.arm_id"),
            "model_id": _expect_str(entry["model_id"], "card.arm.model_id"),
            "path": _expect_str(entry["path"], "card.arm.path"),
            "sha256": _expect_sha(entry["sha256"], "card.arm.sha256"),
            "step": _expect_int(entry["step"], "card.arm.step"),
            "role": _expect_str(entry["role"], "card.arm.role"),
        })
    expected_arms = [
        {"arm_id": item["arm_id"], "model_id": item["model_id"],
         "path": item["path"], "sha256": item["sha256"],
         "step": item["step"], "role": item["role"]}
        for item in contract["arms"]
    ]
    if card_arms != expected_arms:
        raise CaptureError("CARD_CONTRACT", field="card.arms")

    serving = _validate_serving(card["serving"], "card.serving")
    if serving != contract["serving"]:
        raise CaptureError("CARD_CONTRACT", field="card.serving")

    _expect_obj(card["environment"], _ENVIRONMENT_KEYS, "card.environment")
    for key, value in card["environment"].items():
        _expect_str(value, f"card.environment.{key}")

    source = _expect_obj(card["source"], _SOURCE_KEYS, "card.source")
    for name, expected_path in _SOURCE_PATHS.items():
        entry = _expect_obj(source[name], _DOCUMENT_REF_KEYS,
                            f"card.source.{name}")
        if entry["path"] != expected_path:
            raise CaptureError("CARD_CONTRACT", field=f"card.source.{name}.path")
        _expect_sha(entry["sha256"], f"card.source.{name}.sha256")

    output = _expect_obj(card["output"], {"root"}, "card.output")
    if output["root"] != str(contract["output_root"]):
        raise CaptureError("CARD_CONTRACT", field="card.output.root")

    prohibitions = _expect_obj(card["prohibitions"], _PROHIBITION_KEYS,
                               "card.prohibitions")
    for key in _PROHIBITION_KEYS:
        value = _expect_bool(prohibitions[key], f"card.prohibitions.{key}")
        if value is not (key in _PROHIBITION_TRUE):
            raise CaptureError("CARD_CONTRACT", field=f"card.prohibitions.{key}")
    if contract["flags"]["scoring"] is not False or contract["flags"]["logit_capture"] is not False:
        raise CaptureError("ANCHOR_SCHEMA", field="anchor.flags")


def _validate_approvals(state: CardState, contract: dict[str, Any]) -> None:
    card = state.data
    decision_path = _resolve_document(card["approvals"]["owner_decision"]["path"],
                                      "card.approvals.owner_decision.path")
    decision_bytes = _read_regular_file(decision_path, exit_code=2)
    decision_sha = _sha256_bytes(decision_bytes)
    if decision_sha != contract["decision_sha256"]:
        raise CaptureError("APPROVAL_HASH", path=str(decision_path),
                           expected_sha256=contract["decision_sha256"],
                           actual_sha256=decision_sha)
    if decision_sha != card["approvals"]["owner_decision"]["sha256"]:
        raise CaptureError("APPROVAL_HASH", path=str(decision_path),
                           expected_sha256=card["approvals"]["owner_decision"]["sha256"],
                           actual_sha256=decision_sha)
    try:
        decision = _json_loads_strict(decision_bytes.decode("utf-8"),
                                      "owner_decision", "APPROVAL_CONTENT")
    except UnicodeDecodeError:
        raise CaptureError("APPROVAL_CONTENT", field="owner_decision") from None
    _validate_decision(decision, contract)

    policy_path = _resolve_document(card["approvals"]["policy"]["path"],
                                    "card.approvals.policy.path")
    policy_bytes = _read_regular_file(policy_path, exit_code=2)
    policy_sha = _sha256_bytes(policy_bytes)
    if policy_sha != card["approvals"]["policy"]["sha256"]:
        raise CaptureError("APPROVAL_HASH", path=str(policy_path),
                           expected_sha256=card["approvals"]["policy"]["sha256"],
                           actual_sha256=policy_sha)
    try:
        policy = _json_loads_strict(policy_bytes.decode("utf-8"),
                                    "policy", "APPROVAL_CONTENT")
    except UnicodeDecodeError:
        raise CaptureError("APPROVAL_CONTENT", field="policy") from None
    _validate_policy(policy, contract, decision_sha, contract["manifests"])


def _verify_preflight_unchanged(contract: dict[str, Any], digest: str) -> None:
    path = _preflight_path(contract)
    try:
        actual = _sha256_bytes(_read_regular_file(path))
    except CaptureError:
        raise RuntimeFailure("PREFLIGHT_MUTATED", path=str(path)) from None
    if actual != digest:
        raise RuntimeFailure("PREFLIGHT_MUTATED", path=str(path),
                             expected_sha256=digest, actual_sha256=actual)


def _verify_card_unchanged(state: CardState) -> None:
    try:
        card_bytes = _read_regular_file(state.path, exit_code=2)
        sidecar_bytes = _read_regular_file(state.sidecar_path, exit_code=2)
    except CaptureError:
        raise CaptureError("CARD_MUTATED", path=str(state.path)) from None
    if _sha256_bytes(card_bytes) != state.sha256:
        raise CaptureError("CARD_MUTATED", path=str(state.path),
                           expected_sha256=state.sha256,
                           actual_sha256=_sha256_bytes(card_bytes))
    if _sha256_bytes(sidecar_bytes) != state.sidecar_sha256:
        raise CaptureError("CARD_MUTATED", path=str(state.sidecar_path),
                           expected_sha256=state.sidecar_sha256,
                           actual_sha256=_sha256_bytes(sidecar_bytes))


def _source_and_environment(card: dict[str, Any]) -> tuple[str, str]:
    for name in _SOURCE_PATHS:
        entry = card["source"][name]
        path = _repo_relative_path(entry["path"], f"card.source.{name}.path")
        actual = _sha256_bytes(_read_regular_file(path))
        if actual != entry["sha256"]:
            raise EvidenceError("SOURCE_HASH", path=str(path),
                                expected_sha256=entry["sha256"],
                                actual_sha256=actual)
    actual_versions = _runtime_versions()
    for key, expected in card["environment"].items():
        if actual_versions.get(key) != expected:
            raise EvidenceError("ENVIRONMENT_MISMATCH", field=key,
                                expected=expected, actual=actual_versions.get(key))
    source_digest = _sha256_bytes(_canonical_json(card["source"]))
    environment_digest = _sha256_bytes(_canonical_json(card["environment"]))
    return source_digest, environment_digest


def _read_manifest(path: Path, expected_sha: str,
                   expected_keys: frozenset[str]) -> list[dict[str, Any]]:
    data = _read_regular_file(path)
    actual = _sha256_bytes(data)
    if actual != expected_sha:
        raise EvidenceError("MANIFEST_HASH", path=str(path),
                            expected_sha256=expected_sha, actual_sha256=actual)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise EvidenceError("MANIFEST_ENCODING", path=str(path)) from None
    lines = text.splitlines()
    if not lines:
        raise EvidenceError("MANIFEST_COUNT", path=str(path), actual_count=0)
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines):
        if not line.strip():
            raise EvidenceError("MANIFEST_SCHEMA", path=str(path),
                                index=line_number)
        row = _json_loads_strict(line, "manifest", "MANIFEST_SCHEMA")
        if type(row) is not dict or set(row) != expected_keys:
            raise EvidenceError("MANIFEST_SCHEMA", path=str(path),
                                index=line_number)
        rows.append(row)
    return rows


def _manifest_relative(image: Any, old_root: str) -> tuple[str, str, str]:
    if type(image) is not str or not image:
        raise EvidenceError("MANIFEST_PATH", field="image")
    prefix = old_root.rstrip("/") + "/"
    if not image.startswith(prefix):
        raise EvidenceError("SOURCE_OUTSIDE_ROOT", path=image)
    relative = image[len(prefix):]
    pure = PurePosixPath(relative)
    if "\\" in relative or pure.is_absolute() or len(pure.parts) != 2:
        raise EvidenceError("SOURCE_PATH_SHAPE", path=image)
    if any(part in {"", ".", ".."} for part in pure.parts):
        raise EvidenceError("SOURCE_PATH_SHAPE", path=image)
    book, filename = pure.parts
    if not _SAFE_NAME_RE.fullmatch(book) or not _SAFE_NAME_RE.fullmatch(filename):
        raise EvidenceError("SOURCE_PATH_SHAPE", path=image)
    if _banned_component(book) or _banned_component(filename):
        raise EvidenceError("SOURCE_LOCKED", path=image)
    return book, filename, relative


def _validate_manifests(card: dict[str, Any], contract: dict[str, Any]) -> list[dict[str, str]]:
    raw_rows: list[list[dict[str, Any]]] = []
    key_sets = (_VAL_MANIFEST_KEYS, _EVAL_MANIFEST_KEYS)
    for item, expected_keys in zip(card["manifests"], key_sets, strict=True):
        path = _repo_relative_path(item["path"], "card.manifest.path")
        raw_rows.append(_read_manifest(path, item["sha256"], expected_keys))
    val_rows, eval_rows = raw_rows
    expected_uids = contract["uids"]
    if len(val_rows) != contract["row_count"] or len(eval_rows) != contract["row_count"]:
        raise EvidenceError("MANIFEST_COUNT", expected_count=contract["row_count"],
                            actual_count=min(len(val_rows), len(eval_rows)))
    if len(val_rows) != len(eval_rows):
        raise EvidenceError("MANIFEST_ALIGNMENT", field="row_count")
    normalised: list[dict[str, str]] = []
    seen_uids: set[str] = set()
    seen_images: set[str] = set()
    book_counts: dict[str, int] = {}
    for index, (val_row, eval_row) in enumerate(zip(val_rows, eval_rows, strict=True)):
        uid = eval_row["uid"]
        if type(uid) is not str or uid != expected_uids[index]:
            raise EvidenceError("MANIFEST_UID", index=index,
                                actual=str(uid) if isinstance(uid, str) else None)
        if uid in seen_uids:
            raise EvidenceError("MANIFEST_DUPLICATE_UID", uid=uid, index=index)
        seen_uids.add(uid)
        val_image = val_row["image"]
        eval_image = eval_row["image"]
        if type(val_image) is not str or val_image != eval_image:
            raise EvidenceError("MANIFEST_ALIGNMENT", index=index, uid=uid,
                                field="image")
        if val_image in seen_images:
            raise EvidenceError("MANIFEST_DUPLICATE_IMAGE", index=index, uid=uid)
        seen_images.add(val_image)
        reference = eval_row["reference"]
        if type(reference) is not str or not reference.strip():
            raise EvidenceError("MANIFEST_EMPTY_REFERENCE", index=index, uid=uid)
        text = val_row["text"]
        if type(text) is not str or text != reference:
            raise EvidenceError("MANIFEST_REFERENCE_MISMATCH", index=index, uid=uid)
        book, _filename, relative = _manifest_relative(val_image,
                                                       contract["old_image_root"])
        book_counts[book] = book_counts.get(book, 0) + 1
        normalised.append({
            "uid": uid, "book": book, "relative_path": relative,
            "source_path": val_image,
        })
    if book_counts != contract["book_counts"]:
        raise EvidenceError("MANIFEST_BOOK", expected_count=sum(
            contract["book_counts"].values()), actual_count=len(normalised))
    return normalised


def _proposal_tree_sha256(rows: list[dict[str, Any]]) -> str:
    ordered = sorted(rows, key=lambda row: str(row.get("uid", "")))
    return _sha256_bytes(_canonical_json(ordered))


def _validate_proposal(path: Path, card: dict[str, Any],
                       contract: dict[str, Any], manifest_rows: list[dict[str, str]]
                       ) -> dict[str, dict[str, Any]]:
    data = _read_regular_file(path)
    actual = _sha256_bytes(data)
    expected = card["source_map"]["source_proposal"]["sha256"]
    if actual != expected:
        raise EvidenceError("SOURCE_PROPOSAL_HASH", path=str(path),
                            expected_sha256=expected, actual_sha256=actual)
    try:
        document = _json_loads_strict(data.decode("utf-8"), "proposal",
                                      "SOURCE_PROPOSAL_SCHEMA")
    except UnicodeDecodeError:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", path=str(path)) from None
    proposal = _expect_obj(document, _PROPOSAL_KEYS, "proposal",
                           "SOURCE_PROPOSAL_SCHEMA")
    if proposal["schema"] != "qalam-print-diagnostic-source-proposal/1":
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.schema")
    if proposal["status"] != "PROPOSED_NOT_AUTHORIZED":
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.status")
    if proposal["inference_allowed"] is not False or proposal["capture_preflight"] is not False:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.flags")
    if proposal["old_image_root"] != contract["old_image_root"] or proposal["new_image_root"] != contract["new_image_root"]:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.roots")
    if proposal["conversion_summary"] != contract["conversion"]:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.conversion")
    if proposal["row_count"] != contract["row_count"]:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.row_count")
    if proposal["book_counts"] != contract["book_counts"]:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.book_counts")
    if proposal["manifests"] != card["manifests"]:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.manifests")
    rows = proposal["rows"]
    if type(rows) is not list or len(rows) != contract["row_count"]:
        raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field="proposal.rows")
    by_uid: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        entry = _expect_obj(row, _PROPOSAL_ROW_KEYS, f"proposal.rows[{index}]",
                            "SOURCE_PROPOSAL_SCHEMA")
        uid = _expect_str(entry["uid"], "proposal.uid", "SOURCE_PROPOSAL_SCHEMA")
        if uid in by_uid:
            raise EvidenceError("SOURCE_PROPOSAL_ROW", index=index, uid=uid)
        _expect_sha(entry["raw_sha256"], "proposal.raw_sha256",
                    "SOURCE_PROPOSAL_SCHEMA")
        for key in ("width", "height"):
            if _expect_int(entry[key], f"proposal.{key}",
                           "SOURCE_PROPOSAL_SCHEMA") < 1:
                raise EvidenceError("SOURCE_PROPOSAL_SCHEMA", field=f"proposal.{key}")
        _expect_str(entry["mode"], "proposal.mode", "SOURCE_PROPOSAL_SCHEMA")
        _expect_str(entry["format"], "proposal.format", "SOURCE_PROPOSAL_SCHEMA")
        _expect_str(entry["relative_path"], "proposal.relative_path",
                    "SOURCE_PROPOSAL_SCHEMA")
        _expect_str(entry["book"], "proposal.book", "SOURCE_PROPOSAL_SCHEMA")
        by_uid[uid] = entry
    if list(by_uid) != contract["uids"]:
        raise EvidenceError("SOURCE_PROPOSAL_ROW", field="uid_order")
    tree = _proposal_tree_sha256(rows)
    if tree != contract["proposal"]["tree_sha256"]:
        raise EvidenceError("SOURCE_PROPOSAL_TREE",
                            expected_sha256=contract["proposal"]["tree_sha256"],
                            actual_sha256=tree)
    for index, row in enumerate(manifest_rows):
        entry = by_uid[row["uid"]]
        if entry["relative_path"] != row["relative_path"] or entry["book"] != row["book"]:
            raise EvidenceError("SOURCE_PROPOSAL_ROW", index=index, uid=row["uid"])
    return by_uid


def _decode_image_bytes(data: bytes, path: str, uid: str, index: int) -> tuple[int, int, str, str]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            mode, fmt = image.mode, image.format
    except (OSError, ValueError, SyntaxError):
        raise EvidenceError("IMAGE_CORRUPT", path=path, uid=uid,
                            index=index) from None
    if fmt not in {"PNG", "JPEG"}:
        raise EvidenceError("IMAGE_FORMAT", path=path, uid=uid, index=index)
    if width < 1 or height < 1:
        raise EvidenceError("IMAGE_DIMENSIONS", path=path, uid=uid, index=index)
    return width, height, mode, fmt


def _validate_images(manifest_rows: list[dict[str, str]],
                     proposal_rows: dict[str, dict[str, Any]],
                     contract: dict[str, Any]) -> list[dict[str, Any]]:
    new_root = Path(contract["new_image_root"])
    _ensure_no_symlinks(new_root, require_exists=True, code="SOURCE_ROOT_SYMLINK")
    if not new_root.is_dir():
        raise EvidenceError("SOURCE_ROOT_MISSING", path=str(new_root))
    if _banned(new_root):
        raise EvidenceError("SOURCE_LOCKED", path=str(new_root))
    images: list[dict[str, Any]] = []
    for index, row in enumerate(manifest_rows):
        path = new_root / row["relative_path"]
        try:
            if os.path.commonpath((str(new_root), str(path))) != str(new_root):
                raise EvidenceError("SOURCE_OUTSIDE_ROOT", path=str(path),
                                    uid=row["uid"], index=index)
        except ValueError:
            raise EvidenceError("SOURCE_OUTSIDE_ROOT", path=str(path),
                                uid=row["uid"], index=index) from None
        if _banned(path):
            raise EvidenceError("SOURCE_LOCKED", path=str(path), uid=row["uid"],
                                index=index)
        _ensure_no_symlinks(path, require_exists=True, code="IMAGE_SYMLINK")
        data = _read_regular_file(path)
        actual_sha = _sha256_bytes(data)
        proposal = proposal_rows[row["uid"]]
        if actual_sha != proposal["raw_sha256"]:
            raise EvidenceError("IMAGE_HASH", path=str(path), uid=row["uid"],
                                index=index,
                                expected_sha256=proposal["raw_sha256"],
                                actual_sha256=actual_sha)
        width, height, mode, fmt = _decode_image_bytes(data, str(path),
                                                       row["uid"], index)
        if (width, height, mode, fmt) != (proposal["width"], proposal["height"],
                                          proposal["mode"], proposal["format"]):
            raise EvidenceError("IMAGE_METADATA", path=str(path), uid=row["uid"],
                                index=index)
        images.append({
            "index": index,
            "uid": row["uid"],
            "book": row["book"],
            "relative_path": row["relative_path"],
            "source_path": str(path),
            "raw_sha256": actual_sha,
            "width": width,
            "height": height,
            "mode": mode,
            "format": fmt,
        })
    return images


def _inspect_checkpoint(path: Path, expected_sha: str,
                        arm_id: str) -> dict[str, Any]:
    before = _checkpoint_sha256(path)
    if before != expected_sha:
        raise EvidenceError("CHECKPOINT_HASH", path=str(path), arm_id=arm_id,
                            expected_sha256=expected_sha, actual_sha256=before)
    try:
        model, charset = load_owned_checkpoint(path, "cpu")
    except ValueError as exc:
        # load_owned_checkpoint raises ValueError only for charset/backbone guards.
        message = str(exc).lower()
        if "charset" in message:
            code = "CHECKPOINT_CHARSET"
        elif "backbone" in message:
            code = "CHECKPOINT_BACKBONE"
        else:
            code = "CHECKPOINT_LOAD"
        raise EvidenceError(code, path=str(path), arm_id=arm_id) from None
    except Exception:
        raise EvidenceError("CHECKPOINT_LOAD", path=str(path),
                            arm_id=arm_id) from None
    after = _checkpoint_sha256(path)
    if after != before:
        raise EvidenceError("CHECKPOINT_MUTATED", path=str(path), arm_id=arm_id,
                            expected_sha256=before, actual_sha256=after)
    canonical = build_charset()
    if list(charset) != canonical or len(charset) != _CLASS_COUNT:
        raise EvidenceError("CHECKPOINT_CHARSET", path=str(path), arm_id=arm_id)
    if getattr(model, "num_classes", None) != _CLASS_COUNT:
        raise EvidenceError("CHECKPOINT_HEAD", path=str(path), arm_id=arm_id)
    head = getattr(model, "head", None)
    if head is None or getattr(head, "out_features", None) != _CLASS_COUNT:
        raise EvidenceError("CHECKPOINT_HEAD", path=str(path), arm_id=arm_id)
    backbone = getattr(model, "backbone_name", None)
    if type(backbone) is not str or not backbone:
        raise EvidenceError("CHECKPOINT_BACKBONE", path=str(path), arm_id=arm_id)
    charset_sha = _sha256_bytes(_canonical_json(canonical))
    return {
        "arm_id": arm_id,
        "path": str(path),
        "sha256": before,
        "backbone": backbone,
        "class_count": len(charset),
        "charset_sha256": charset_sha,
    }


def _inspect_arms(card: dict[str, Any], contract: dict[str, Any]) -> list[dict[str, Any]]:
    inspected: list[dict[str, Any]] = []
    for index, arm in enumerate(card["arms"]):
        path = _repo_relative_path(arm["path"], f"card.arms[{index}].path")
        meta = _inspect_checkpoint(path, arm["sha256"], arm["arm_id"])
        meta.update({"model_id": arm["model_id"], "step": arm["step"],
                     "role": arm["role"]})
        inspected.append(meta)
    if len({item["charset_sha256"] for item in inspected}) != 1:
        raise EvidenceError("CHECKPOINT_CHARSET", field="cross_arm")
    if len({item["class_count"] for item in inspected}) != 1:
        raise EvidenceError("CHECKPOINT_HEAD", field="cross_arm")
    return inspected


def _shared_serving(serving: dict[str, Any], charset_sha: str) -> dict[str, Any]:
    return {
        "device": serving["device"],
        "batch": serving["batch"],
        "threads": serving["threads"],
        "interop_threads": serving["interop_threads"],
        "seed": serving["seed"],
        "image_height": serving["image_height"],
        "image_width": serving["image_width"],
        "width_multiple": serving["width_multiple"],
        "grayscale": "L",
        "horizontal_flip": True,
        "resample": "BICUBIC",
        "canvas_fill": 255,
        "content_x": 0,
        "canvas_value": serving["canvas_value"],
        "content_origin_after_flip": serving["content_origin_after_flip"],
        "intensity_scale": serving["intensity_scale"],
        "deterministic_algorithms": serving["deterministic_algorithms"],
        "dtype": serving["dtype"],
        "tensor_scale": 255.0,
        "decoder": serving["decoder"],
        "blank": serving["blank"],
        "beam": serving["beam"],
        "lm": serving["lm"],
        "normalization": serving["normalization"],
        "layout": serving["layout"],
        "charset": serving["charset"],
        "num_classes": serving["num_classes"],
        "strict_state_dict_load": serving["strict_state_dict_load"],
        "pretrained": serving["pretrained"],
        "charset_sha256": charset_sha,
    }


def _collect_evidence(card: dict[str, Any],
                      contract: dict[str, Any]) -> Evidence:
    source_digest, environment_digest = _source_and_environment(card)
    manifest_rows = _validate_manifests(card, contract)
    proposal_path = _repo_relative_path(card["source_map"]["source_proposal"]["path"],
                                        "card.source_map.source_proposal.path")
    proposal_rows = _validate_proposal(proposal_path, card, contract, manifest_rows)
    conversion_path = _repo_relative_path(
        card["source_map"]["conversion_summary"]["path"],
        "card.source_map.conversion_summary.path")
    conversion_bytes = _read_regular_file(conversion_path)
    conversion_sha = _sha256_bytes(conversion_bytes)
    if conversion_sha != contract["conversion"]["sha256"]:
        raise EvidenceError("CONVERSION_SUMMARY_HASH", path=str(conversion_path),
                            expected_sha256=contract["conversion"]["sha256"],
                            actual_sha256=conversion_sha)
    try:
        _json_loads_strict(conversion_bytes.decode("utf-8"), "conversion",
                           "CONVERSION_SUMMARY_FORMAT")
    except UnicodeDecodeError:
        raise EvidenceError("CONVERSION_SUMMARY_FORMAT",
                            path=str(conversion_path)) from None
    images = _validate_images(manifest_rows, proposal_rows, contract)
    arms = _inspect_arms(card, contract)
    charset_sha = arms[0]["charset_sha256"]
    serving_config = _shared_serving(card["serving"], charset_sha)
    serving_digest = _sha256_bytes(_canonical_json(serving_config))
    return Evidence(
        manifest_rows=manifest_rows, images=images, arms=arms,
        serving_config=serving_config, serving_config_digest=serving_digest,
        charset_sha256=charset_sha, source_digest=source_digest,
        environment_digest=environment_digest,
    )


def _validate_output_root(path: Path, contract: dict[str, Any]) -> None:
    _ensure_no_symlinks(path, require_exists=False, code="OUTPUT_ROOT_SYMLINK",
                        exit_code=2)
    if _banned(path):
        raise CaptureError("OUTPUT_ROOT_FORBIDDEN", path=str(path))
    repo = Path(os.path.abspath(_REPO_ROOT))
    for forbidden in ("data", "logs"):
        boundary = (repo / forbidden).absolute()
        try:
            if os.path.commonpath((str(boundary), str(path))) == str(boundary):
                raise CaptureError("OUTPUT_ROOT_FORBIDDEN", path=str(path))
        except ValueError:
            pass
    new_root = Path(contract["new_image_root"])
    try:
        if os.path.commonpath((str(new_root), str(path))) == str(new_root):
            raise CaptureError("OUTPUT_ROOT_FORBIDDEN", path=str(path))
    except ValueError:
        pass


def _prepare_output_root(contract: dict[str, Any], *, create: bool) -> Path:
    root = Path(contract["output_root"])
    _validate_output_root(root, contract)
    if not root.exists():
        if not create:
            raise CaptureError("PREFLIGHT_MISSING", path=str(root), exit_code=3)
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            pass
        _fsync_dir(root.parent)
    if not root.is_dir():
        raise CaptureError("OUTPUT_ROOT_FORBIDDEN", path=str(root))
    _ensure_no_symlinks(root, require_exists=True, code="OUTPUT_ROOT_SYMLINK",
                        exit_code=2)
    _fsync_dir(root)
    return root


def _output_entries(root: Path) -> list[str]:
    try:
        return sorted(entry.name for entry in root.iterdir())
    except OSError:
        raise CaptureError("OUTPUT_UNREADABLE", path=str(root)) from None


def _preflight_path(contract: dict[str, Any]) -> Path:
    return Path(contract["output_root"]) / "preflight.json"


def _journal_paths(contract: dict[str, Any], arm_id: str) -> tuple[Path, Path]:
    root = Path(contract["output_root"])
    return root / f"{arm_id}.jsonl", root / f"{arm_id}.jsonl.partial"


def _result_path(contract: dict[str, Any]) -> Path:
    return Path(contract["output_root"]) / "result.json"


def _write_preflight_go(state: CardState, contract: dict[str, Any],
                        evidence: Evidence) -> Path:
    path = _preflight_path(contract)
    arms = []
    for item in evidence.arms:
        arms.append({
            "arm_id": item["arm_id"],
            "model_id": item["model_id"],
            "path": item["path"],
            "sha256": item["sha256"],
            "step": item["step"],
            "role": item["role"],
            "backbone": item["backbone"],
            "class_count": item["class_count"],
        })
    document = {
        "schema_version": PREFLIGHT_SCHEMA,
        "status": "GO",
        "run_id": contract["run_id"],
        "card": {"path": str(state.path), "sha256": state.sha256,
                 "sidecar_path": str(state.sidecar_path),
                 "sidecar_sha256": state.sidecar_sha256},
        "trust_anchor": {"path": str(contract["anchor_path"]),
                         "sha256": contract["anchor_sha256"]},
        "approvals": {"owner_decision_sha256": contract["decision_sha256"],
                      "policy_sha256": state.data["approvals"]["policy"]["sha256"],
                      "delegation_sha256": contract["anchor_sha256"]},
        "cohort": state.data["cohort"],
        "manifests": state.data["manifests"],
        "source_map": state.data["source_map"],
        "source": state.data["source"],
        "environment": state.data["environment"],
        "source_digest": evidence.source_digest,
        "environment_digest": evidence.environment_digest,
        "serving": state.data["serving"],
        "serving_config": evidence.serving_config,
        "serving_config_digest": evidence.serving_config_digest,
        "charset": {"sha256": evidence.charset_sha256,
                    "class_count": _CLASS_COUNT},
        "arms": arms,
        "images": evidence.images,
        "row_count": len(evidence.images),
        "inference_executed": False,
        "created_at_utc": _utc_now(),
    }
    _write_json_exclusive(path, document)
    return path


def _write_preflight_blocked(state: CardState, contract: dict[str, Any],
                             reasons: list[dict[str, Any]]) -> Path:
    path = _preflight_path(contract)
    document = {
        "schema_version": PREFLIGHT_SCHEMA,
        "status": "BLOCKED_NO_INFERENCE",
        "run_id": contract["run_id"],
        "card": {"path": str(state.path), "sha256": state.sha256},
        "trust_anchor": {"path": str(contract["anchor_path"]),
                         "sha256": contract["anchor_sha256"]},
        "reasons": reasons,
        "row_count": 0,
        "inference_executed": False,
        "created_at_utc": _utc_now(),
    }
    _write_json_exclusive(path, document)
    return path


def cmd_preflight(card_argument: str | Path) -> int:
    contract = _load_anchor()
    state = _load_card(card_argument, contract)
    root = _prepare_output_root(contract, create=True)
    preflight_path = _preflight_path(contract)
    if os.path.lexists(preflight_path):
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(preflight_path))
    if _output_entries(root):
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(root))
    try:
        evidence = _collect_evidence(state.data, contract)
    except CaptureError as exc:
        blocked = _write_preflight_blocked(state, contract, [exc.reason()])
        print(json.dumps({"status": "BLOCKED_NO_INFERENCE",
                          "preflight": str(blocked),
                          "reasons": [exc.reason()]}, ensure_ascii=False))
        return 3
    except Exception:
        reason = {"code": "INTERNAL_ERROR"}
        blocked = _write_preflight_blocked(state, contract, [reason])
        print(json.dumps({"status": "BLOCKED_NO_INFERENCE",
                          "preflight": str(blocked),
                          "reasons": [reason]}, ensure_ascii=False))
        return 3
    _verify_card_unchanged(state)
    written = _write_preflight_go(state, contract, evidence)
    print(json.dumps({"status": "GO", "preflight": str(written),
                      "row_count": len(evidence.images),
                      "inference_executed": False}, ensure_ascii=False))
    return 0


def _load_preflight(contract: dict[str, Any], state: CardState) -> tuple[dict[str, Any], str]:
    path = _preflight_path(contract)
    if not os.path.lexists(path):
        raise CaptureError("PREFLIGHT_MISSING", path=str(path), exit_code=3)
    data = _read_regular_file(path)
    digest = _sha256_bytes(data)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3) from None
    try:
        document = _json_loads_strict(text, "preflight", "PREFLIGHT_MISMATCH")
    except CaptureError:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3) from None
    if type(document) is not dict or document.get("status") != "GO":
        raise CaptureError("PREFLIGHT_STATUS", path=str(path), exit_code=3)
    if document.get("schema_version") != PREFLIGHT_SCHEMA:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("run_id") != contract["run_id"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    card = document.get("card")
    if type(card) is not dict or card.get("sha256") != state.sha256:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    anchor = document.get("trust_anchor")
    if type(anchor) is not dict or anchor.get("sha256") != contract["anchor_sha256"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("inference_executed") is not False:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("approvals") != {
            "owner_decision_sha256": state.data["approvals"]["owner_decision"]["sha256"],
            "policy_sha256": state.data["approvals"]["policy"]["sha256"],
            "delegation_sha256": contract["anchor_sha256"]}:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("cohort") != state.data["cohort"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("source_map") != state.data["source_map"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("source") != state.data["source"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("environment") != state.data["environment"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    if document.get("serving") != state.data["serving"]:
        raise CaptureError("PREFLIGHT_MISMATCH", path=str(path), exit_code=3)
    return document, digest


def _compare_evidence_to_preflight(evidence: Evidence, preflight: dict[str, Any],
                                   contract: dict[str, Any],
                                   state: CardState) -> None:
    if preflight.get("row_count") != len(evidence.images):
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="row_count",
                             expected_count=preflight.get("row_count"),
                             actual_count=len(evidence.images))
    expected_images = preflight.get("images")
    if type(expected_images) is not list or len(expected_images) != len(evidence.images):
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="images")
    for expected, actual in zip(expected_images, evidence.images, strict=True):
        if type(expected) is not dict:
            raise RuntimeFailure("PREFLIGHT_MISMATCH", field="images")
        for key in ("index", "uid", "book", "relative_path", "source_path",
                    "raw_sha256", "width", "height", "mode", "format"):
            if expected.get(key) != actual[key]:
                raise RuntimeFailure("IMAGE_DRIFT", uid=actual["uid"],
                                     index=actual["index"],
                                     path=actual["source_path"], field=key)
    if preflight.get("manifests") != state.data["manifests"]:
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="manifests")
    if preflight.get("approvals") != {
            "owner_decision_sha256": state.data["approvals"]["owner_decision"]["sha256"],
            "policy_sha256": state.data["approvals"]["policy"]["sha256"],
            "delegation_sha256": contract["anchor_sha256"]}:
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="approvals")
    for key in ("cohort", "source_map", "source", "environment", "serving"):
        if preflight.get(key) != state.data[key]:
            raise RuntimeFailure("PREFLIGHT_MISMATCH", field=key)
    if preflight.get("serving_config_digest") != evidence.serving_config_digest:
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="serving_config_digest",
                             expected=preflight.get("serving_config_digest"),
                             actual=evidence.serving_config_digest)
    if preflight.get("source_digest") != evidence.source_digest:
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="source_digest")
    if preflight.get("environment_digest") != evidence.environment_digest:
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="environment_digest")
    if preflight.get("charset") != {"sha256": evidence.charset_sha256,
                                    "class_count": _CLASS_COUNT}:
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="charset")
    expected_arms = preflight.get("arms")
    if type(expected_arms) is not list or len(expected_arms) != len(evidence.arms):
        raise RuntimeFailure("PREFLIGHT_MISMATCH", field="arms")
    for expected, actual in zip(expected_arms, evidence.arms, strict=True):
        for key in ("arm_id", "model_id", "path", "sha256", "step", "role",
                    "backbone", "class_count"):
            if expected.get(key) != actual[key]:
                raise RuntimeFailure("PREFLIGHT_MISMATCH", field=f"arms.{key}",
                                     arm_id=actual["arm_id"])


def _configure_runtime(serving: dict[str, Any]) -> None:
    if torch.get_num_threads() != serving["threads"]:
        torch.set_num_threads(serving["threads"])
    if torch.get_num_interop_threads() != serving["interop_threads"]:
        try:
            torch.set_num_interop_threads(serving["interop_threads"])
        except RuntimeError:
            raise RuntimeFailure("RUNTIME_CONFIG", field="interop_threads") from None
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeFailure("RUNTIME_CONFIG", field="threads")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _row_hash(row: dict[str, Any]) -> str:
    return _sha256_bytes(_canonical_json({key: row[key] for key in _ROW_HASH_KEYS}))


def _row_chain(previous: str, row_sha: str) -> str:
    return _sha256_bytes((previous + "\n" + row_sha).encode("ascii"))


def _json_line(record: dict[str, Any]) -> bytes:
    return (_canonical_json(record) + b"\n")


def _fsync_file(handle: Any) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _append_record(handle: Any, record: dict[str, Any]) -> None:
    try:
        handle.write(_json_line(record))
        _fsync_file(handle)
    except OSError:
        raise RuntimeFailure("JOURNAL_WRITE", path=str(getattr(handle, "name", ""))) from None


def _promote_journal(partial: Path, final: Path) -> None:
    if os.path.lexists(final):
        raise OutputConflictError("JOURNAL_EXISTS", path=str(final))
    try:
        os.link(partial, final)
    except FileExistsError:
        raise OutputConflictError("JOURNAL_EXISTS", path=str(final)) from None
    except OSError:
        raise RuntimeFailure("JOURNAL_PROMOTION", path=str(final)) from None
    try:
        partial.unlink()
    except OSError:
        raise RuntimeFailure("JOURNAL_PROMOTION", path=str(partial)) from None
    _fsync_dir(final.parent)


def _runtime_checkpoint_sha(path: Path) -> str:
    try:
        return _checkpoint_sha256(path)
    except CaptureError as exc:
        raise RuntimeFailure(exc.code, **exc.details) from None


def _load_image_for_observation(path: Path, expected: dict[str, Any]) -> Image.Image:
    try:
        data = _read_regular_file(path)
    except CaptureError as exc:
        raise RuntimeFailure(exc.code, uid=expected["uid"],
                             index=expected["index"], path=str(path)) from None
    actual_sha = _sha256_bytes(data)
    if actual_sha != expected["raw_sha256"]:
        raise RuntimeFailure("IMAGE_DRIFT", uid=expected["uid"],
                             index=expected["index"], path=str(path),
                             expected_sha256=expected["raw_sha256"],
                             actual_sha256=actual_sha)
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        width, height = image.size
        if (width, height, image.mode, image.format) != (
                expected["width"], expected["height"], expected["mode"],
                expected["format"]):
            raise RuntimeFailure("IMAGE_DRIFT", uid=expected["uid"],
                                 index=expected["index"], path=str(path),
                                 field="metadata")
        return image.copy()
    except (OSError, ValueError, SyntaxError):
        raise RuntimeFailure("IMAGE_DECODE", uid=expected["uid"],
                             index=expected["index"], path=str(path)) from None


def _capture_row(model: torch.nn.Module, charset: list[str],
                 image_binding: dict[str, Any], preflight_image: dict[str, Any],
                 serving: dict[str, Any],
                 inference: InferenceState) -> dict[str, Any]:
    started = time.perf_counter()
    path = Path(image_binding["source_path"])
    image = _load_image_for_observation(path, preflight_image)
    try:
        tensor = preprocess_line(image, serving["image_width"])
    except (OSError, ValueError):
        raise RuntimeFailure("IMAGE_PREPROCESS", uid=image_binding["uid"],
                             index=image_binding["index"], path=str(path)) from None
    finally:
        image.close()
    if tuple(tensor.shape) != (1, serving["image_height"], serving["image_width"]):
        raise RuntimeFailure("TENSOR_SHAPE", uid=image_binding["uid"],
                             index=image_binding["index"])
    if tensor.dtype != torch.float32:
        raise RuntimeFailure("TENSOR_DTYPE", uid=image_binding["uid"],
                             index=image_binding["index"])
    tensor_sha = _tensor_sha256(tensor)
    batch = tensor.unsqueeze(0)
    try:
        with torch.no_grad():
            inference.note_forward()
            logits = model(batch)
    except Exception:
        raise RuntimeFailure("INFERENCE_FAILURE", uid=image_binding["uid"],
                             index=image_binding["index"]) from None
    if type(logits) is not torch.Tensor:
        raise RuntimeFailure("LOGITS_SHAPE", uid=image_binding["uid"],
                             index=image_binding["index"])
    if logits.dim() != 3 or logits.shape[0] != 1 or logits.shape[1] < 1 or logits.shape[2] != _CLASS_COUNT:
        raise RuntimeFailure("LOGITS_SHAPE", uid=image_binding["uid"],
                             index=image_binding["index"])
    if not logits.dtype.is_floating_point:
        raise RuntimeFailure("LOGITS_DTYPE", uid=image_binding["uid"],
                             index=image_binding["index"])
    try:
        finite = bool(torch.isfinite(logits).all().item())
    except RuntimeError:
        raise RuntimeFailure("LOGITS_NONFINITE", uid=image_binding["uid"],
                             index=image_binding["index"]) from None
    if not finite:
        raise RuntimeFailure("LOGITS_NONFINITE", uid=image_binding["uid"],
                             index=image_binding["index"])
    try:
        decoded = decode_greedy(logits, charset)
    except Exception:
        raise RuntimeFailure("DECODE_FAILURE", uid=image_binding["uid"],
                             index=image_binding["index"]) from None
    if type(decoded) is not list or len(decoded) != 1 or type(decoded[0]) is not str:
        raise RuntimeFailure("DECODE_FAILURE", uid=image_binding["uid"],
                             index=image_binding["index"])
    prediction = decoded[0]
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    row = {
        "record_type": "row",
        "index": image_binding["index"],
        "uid": image_binding["uid"],
        "book": image_binding["book"],
        "source_path": image_binding["source_path"],
        "image_sha256": image_binding["raw_sha256"],
        "image_width": image_binding["width"],
        "image_height": image_binding["height"],
        "image_mode": image_binding["mode"],
        "image_format": image_binding["format"],
        "tensor_sha256": tensor_sha,
        "tensor_shape": list(tensor.shape),
        "tensor_dtype": str(tensor.dtype),
        "logits_shape": list(logits.shape),
        "logits_dtype": str(logits.dtype),
        "logits_finite": True,
        "prediction": prediction,
        "prediction_sha256": _sha256_bytes(prediction.encode("utf-8")),
        "prediction_codepoints": len(prediction),
        "elapsed_ms": elapsed_ms,
    }
    row["row_sha256"] = _row_hash(row)
    return row


def _capture_arm(contract: dict[str, Any], state: CardState,
                 evidence: Evidence, arm_index: int,
                 inference: InferenceState) -> JournalInfo:
    arm = state.data["arms"][arm_index]
    arm_id = arm["arm_id"]
    final_path, partial_path = _journal_paths(contract, arm_id)
    if os.path.lexists(final_path) or os.path.lexists(partial_path):
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(final_path))
    arm_meta = evidence.arms[arm_index]
    checkpoint_path = _repo_relative_path(arm["path"], "card.arm.path")
    before = _runtime_checkpoint_sha(checkpoint_path)
    if before != arm["sha256"]:
        raise RuntimeFailure("CHECKPOINT_HASH", path=str(checkpoint_path),
                             arm_id=arm_id, expected_sha256=arm["sha256"],
                             actual_sha256=before)
    torch.manual_seed(contract["serving"]["seed"])
    try:
        model, charset = load_owned_checkpoint(checkpoint_path, "cpu")
    except Exception:
        raise RuntimeFailure("CHECKPOINT_LOAD", path=str(checkpoint_path),
                             arm_id=arm_id) from None
    after_load = _runtime_checkpoint_sha(checkpoint_path)
    if after_load != before:
        raise RuntimeFailure("CHECKPOINT_MUTATED", path=str(checkpoint_path),
                             arm_id=arm_id, expected_sha256=before,
                             actual_sha256=after_load)
    charset_list = list(charset)
    if charset_list != build_charset() or len(charset_list) != _CLASS_COUNT:
        raise RuntimeFailure("CHECKPOINT_CHARSET", path=str(checkpoint_path),
                             arm_id=arm_id)
    head = getattr(model, "head", None)
    if getattr(model, "num_classes", None) != _CLASS_COUNT or head is None or getattr(head, "out_features", None) != _CLASS_COUNT:
        raise RuntimeFailure("CHECKPOINT_HEAD", path=str(checkpoint_path),
                             arm_id=arm_id)
    model.eval()
    header = {
        "record_type": "header",
        "schema_version": JOURNAL_SCHEMA,
        "run_id": contract["run_id"],
        "card_path": str(state.path),
        "card_sha256": state.sha256,
        "trust_anchor_path": str(contract["anchor_path"]),
        "trust_anchor_sha256": contract["anchor_sha256"],
        "arm": {
            "arm_id": arm["arm_id"], "model_id": arm["model_id"],
            "path": arm["path"], "sha256": arm["sha256"],
            "step": arm["step"], "role": arm["role"],
        },
        "checkpoint_sha256": arm["sha256"],
        "cohort": state.data["cohort"],
        "manifests": [{"name": item["name"], "sha256": item["sha256"]}
                      for item in state.data["manifests"]],
        "conversion_summary_sha256": contract["conversion"]["sha256"],
        "source_proposal_sha256": contract["proposal"]["sha256"],
        "source_tree_sha256": contract["proposal"]["tree_sha256"],
        "charset": {"sha256": evidence.charset_sha256,
                    "class_count": _CLASS_COUNT},
        "backbone": arm_meta["backbone"],
        "source_digest": evidence.source_digest,
        "environment_digest": evidence.environment_digest,
        "serving_config_digest": evidence.serving_config_digest,
        "prohibitions": state.data["prohibitions"],
        "created_at_utc": _utc_now(),
    }
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(partial_path, flags, 0o644)
    except FileExistsError:
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(partial_path)) from None
    handle = os.fdopen(fd, "wb")
    try:
        _fsync_dir(partial_path.parent)
        _append_record(handle, header)
        chain = "0" * 64
        empty_count = 0
        for index, binding in enumerate(evidence.images):
            row = _capture_row(model, charset_list, binding,
                               evidence.images[index], contract["serving"],
                               inference)
            chain = _row_chain(chain, row["row_sha256"])
            if row["prediction"] == "":
                empty_count += 1
            _append_record(handle, row)
        trailer = {
            "record_type": "trailer",
            "row_count": len(evidence.images),
            "empty_prediction_count": empty_count,
            "row_hash_chain": chain,
            "completed_at_utc": _utc_now(),
        }
        _append_record(handle, trailer)
        _fsync_file(handle)
    except Exception:
        handle.close()
        raise
    handle.close()
    after_run = _runtime_checkpoint_sha(checkpoint_path)
    if after_run != before:
        raise RuntimeFailure("CHECKPOINT_MUTATED", path=str(checkpoint_path),
                             arm_id=arm_id, expected_sha256=before,
                             actual_sha256=after_run)
    _promote_journal(partial_path, final_path)
    final_bytes = _read_regular_file(final_path)
    return JournalInfo(
        arm_id=arm_id, path=final_path, sha256=_sha256_bytes(final_bytes),
        row_count=len(evidence.images), empty_prediction_count=empty_count,
        row_hash_chain=chain, header=header, rows=[],
    )


def _read_journal(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    try:
        return _read_journal_checked(path)
    except RuntimeFailure:
        raise
    except CaptureError:
        raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path)) from None


def _read_journal_checked(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    data = _read_regular_file(path)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path)) from None
    lines = text.splitlines()
    if len(lines) < 2:
        raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path))
    records: list[dict[str, Any]] = []
    for line in lines:
        record = _json_loads_strict(line, "journal", "JOURNAL_SCHEMA")
        if type(record) is not dict:
            raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path))
        records.append(record)
    header = records[0]
    trailer = records[-1]
    rows = records[1:-1]
    _expect_obj(header, _HEADER_KEYS, "journal.header", "JOURNAL_SCHEMA")
    _expect_obj(trailer, _TRAILER_KEYS, "journal.trailer", "JOURNAL_SCHEMA")
    if header["record_type"] != "header" or trailer["record_type"] != "trailer":
        raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path))
    chain = "0" * 64
    empty_count = 0
    for index, row in enumerate(rows):
        _expect_obj(row, _ROW_KEYS, "journal.row", "JOURNAL_SCHEMA")
        if row["record_type"] != "row":
            raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path))
        if row["index"] != index:
            raise RuntimeFailure("JOURNAL_SCHEMA", path=str(path), index=index)
        expected_row_sha = _row_hash(row)
        if row["row_sha256"] != expected_row_sha:
            raise RuntimeFailure("JOURNAL_ROW_HASH", path=str(path), index=index,
                                 uid=row["uid"])
        chain = _row_chain(chain, row["row_sha256"])
        if row["prediction"] == "":
            empty_count += 1
        if row["prediction_sha256"] != _sha256_bytes(row["prediction"].encode("utf-8")):
            raise RuntimeFailure("JOURNAL_ROW_HASH", path=str(path), index=index,
                                 uid=row["uid"])
        if row["prediction_codepoints"] != len(row["prediction"]):
            raise RuntimeFailure("JOURNAL_ROW_HASH", path=str(path), index=index,
                                 uid=row["uid"])
    if trailer["row_count"] != len(rows) or trailer["empty_prediction_count"] != empty_count:
        raise RuntimeFailure("JOURNAL_TRAILER", path=str(path))
    if trailer["row_hash_chain"] != chain:
        raise RuntimeFailure("JOURNAL_TRAILER", path=str(path))
    return header, rows, trailer


def _validate_cross_arm(first: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]],
                        second: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]],
                        ) -> dict[str, bool]:
    header_a, rows_a, _trailer_a = first
    header_b, rows_b, _trailer_b = second
    if header_a["serving_config_digest"] != header_b["serving_config_digest"]:
        raise RuntimeFailure("CROSS_ARM_CONFIG", field="serving_config_digest")
    for key in ("source_digest", "environment_digest", "conversion_summary_sha256",
                "source_proposal_sha256", "source_tree_sha256"):
        if header_a[key] != header_b[key]:
            raise RuntimeFailure("CROSS_ARM_CONFIG", field=key)
    if header_a["charset"] != header_b["charset"]:
        raise RuntimeFailure("CROSS_ARM_CONFIG", field="charset")
    if len(rows_a) != len(rows_b):
        raise RuntimeFailure("CROSS_ARM_ROW_COUNT",
                             expected_count=len(rows_a), actual_count=len(rows_b))
    for left, right in zip(rows_a, rows_b, strict=True):
        if left["uid"] != right["uid"]:
            raise RuntimeFailure("CROSS_ARM_UID", index=left["index"],
                                 uid=left["uid"])
        if left["image_sha256"] != right["image_sha256"]:
            raise RuntimeFailure("CROSS_ARM_IMAGE", index=left["index"],
                                 uid=left["uid"])
        if left["tensor_sha256"] != right["tensor_sha256"]:
            raise RuntimeFailure("CROSS_ARM_TENSOR", index=left["index"],
                                 uid=left["uid"])
    return {"uids_match": True, "images_match": True, "tensors_match": True,
            "config_digest_match": True}


def _write_result(contract: dict[str, Any], document: dict[str, Any]) -> Path:
    path = _result_path(contract)
    document = dict(document)
    document.setdefault("schema_version", RESULT_SCHEMA)
    document.setdefault("run_id", contract["run_id"])
    _write_json_exclusive(path, document)
    return path


def _invalid_result_document(contract: dict[str, Any], state: CardState,
                             preflight_sha: str | None,
                             reasons: list[dict[str, Any]],
                             completed: list[JournalInfo],
                             inference_executed: bool) -> dict[str, Any]:
    arms = []
    for item in completed:
        arms.append({"arm_id": item.arm_id, "journal_path": str(item.path),
                     "journal_sha256": item.sha256,
                     "row_count": item.row_count,
                     "empty_prediction_count": item.empty_prediction_count,
                     "row_hash_chain": item.row_hash_chain})
    return {
        "schema_version": RESULT_SCHEMA,
        "status": "INVALID",
        "run_id": contract["run_id"],
        "card_path": str(state.path),
        "card_sha256": state.sha256,
        "preflight_path": str(_preflight_path(contract)),
        "preflight_sha256": preflight_sha,
        "reasons": reasons,
        "completed_arms": arms,
        "inference_executed": inference_executed,
        "prohibitions": state.data["prohibitions"],
        "created_at_utc": _utc_now(),
    }


def _write_invalid_result(contract: dict[str, Any], state: CardState,
                          preflight_sha: str | None,
                          reasons: list[dict[str, Any]],
                          completed: list[JournalInfo],
                          inference_executed: bool) -> Path | None:
    try:
        return _write_result(contract, _invalid_result_document(
            contract, state, preflight_sha, reasons, completed,
            inference_executed))
    except OutputConflictError:
        return None


def cmd_run(card_argument: str | Path) -> int:
    contract = _load_anchor()
    state = _load_card(card_argument, contract)
    root = _prepare_output_root(contract, create=False)
    entries = _output_entries(root)
    allowed = {"preflight.json"}
    if any(entry not in allowed for entry in entries):
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(root))
    if _result_path(contract).exists():
        raise OutputConflictError("OUTPUT_CONFLICT", path=str(_result_path(contract)))
    for arm in state.data["arms"]:
        final_path, partial_path = _journal_paths(contract, arm["arm_id"])
        if os.path.lexists(final_path) or os.path.lexists(partial_path):
            raise OutputConflictError("OUTPUT_CONFLICT", path=str(final_path))
    preflight, preflight_sha = _load_preflight(contract, state)
    inference = InferenceState()
    try:
        evidence = _collect_evidence(state.data, contract)
        _compare_evidence_to_preflight(evidence, preflight, contract, state)
        _configure_runtime(state.data["serving"])
    except CaptureError as exc:
        _write_invalid_result(contract, state, preflight_sha, [exc.reason()],
                              [], inference.executed)
        print(json.dumps({"status": "INVALID", "error": exc.reason()},
                         ensure_ascii=False))
        return 5
    except Exception:
        reason = {"code": "INTERNAL_ERROR"}
        _write_invalid_result(contract, state, preflight_sha, [reason], [],
                              inference.executed)
        print(json.dumps({"status": "INVALID", "error": reason},
                         ensure_ascii=False))
        return 5
    completed: list[JournalInfo] = []
    try:
        for arm_index in range(len(contract["arms"])):
            torch.manual_seed(contract["serving"]["seed"])
            completed.append(_capture_arm(contract, state, evidence, arm_index,
                                          inference))
        first = _read_journal(completed[0].path)
        second = _read_journal(completed[1].path)
        cross = _validate_cross_arm(first, second)
    except OutputConflictError as exc:
        _write_invalid_result(contract, state, preflight_sha, [exc.reason()],
                              completed, inference.executed)
        print(json.dumps({"status": "INVALID", "error": exc.reason()},
                         ensure_ascii=False))
        return 4
    except CaptureError as exc:
        _write_invalid_result(contract, state, preflight_sha, [exc.reason()],
                              completed, inference.executed)
        print(json.dumps({"status": "INVALID", "error": exc.reason()},
                         ensure_ascii=False))
        return exc.exit_code
    except Exception:
        reason = {"code": "INTERNAL_ERROR"}
        _write_invalid_result(contract, state, preflight_sha, [reason],
                              completed, inference.executed)
        print(json.dumps({"status": "INVALID", "error": reason},
                         ensure_ascii=False))
        return 5
    try:
        _verify_preflight_unchanged(contract, preflight_sha)
        _verify_card_unchanged(state)
    except CaptureError as exc:
        _write_invalid_result(contract, state, preflight_sha, [exc.reason()],
                              completed, inference.executed)
        print(json.dumps({"status": "INVALID", "error": exc.reason()},
                         ensure_ascii=False))
        return 5
    arms_result = []
    for item in completed:
        arms_result.append({
            "arm_id": item.arm_id,
            "checkpoint_sha256": contract["arms"][len(arms_result)]["sha256"],
            "journal_path": str(item.path),
            "journal_sha256": item.sha256,
            "row_count": item.row_count,
            "empty_prediction_count": item.empty_prediction_count,
            "row_hash_chain": item.row_hash_chain,
        })
    document = {
        "schema_version": RESULT_SCHEMA,
        "status": "CAPTURED_NON_CERTIFYING",
        "run_id": contract["run_id"],
        "card_path": str(state.path),
        "card_sha256": state.sha256,
        "preflight_path": str(_preflight_path(contract)),
        "preflight_sha256": preflight_sha,
        "trust_anchor": {"path": str(contract["anchor_path"]),
                         "sha256": contract["anchor_sha256"]},
        "cohort": state.data["cohort"],
        "serving_config_digest": evidence.serving_config_digest,
        "arms": arms_result,
        "cross_arm": cross,
        "row_count": len(evidence.images),
        "inference_executed": inference.executed,
        "prohibitions": state.data["prohibitions"],
        "completed_at_utc": _utc_now(),
    }
    written = _write_result(contract, document)
    print(json.dumps({"status": "CAPTURED_NON_CERTIFYING",
                      "result": str(written),
                      "row_count": len(evidence.images)}, ensure_ascii=False))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qalam_print_diagnostic_capture.py",
        description="CAP-004 non-certifying print diagnostic capture",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        subparser = subparsers.add_parser(name, allow_abbrev=False)
        subparser.add_argument("--card", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "preflight":
            return cmd_preflight(args.card)
        return cmd_run(args.card)
    except CaptureError as exc:
        print(json.dumps({"status": "ERROR", "error": exc.reason()},
                         ensure_ascii=False), file=sys.stderr)
        return exc.exit_code
    except Exception:
        print(json.dumps({"status": "ERROR",
                          "error": {"code": "INTERNAL_ERROR"}},
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
