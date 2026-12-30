#!/usr/bin/env python3
"""EV-002 zero-training diagnostics: Z1, Z4, Z0, Z2, Z3, Z5.

One read-only runner serves the six pre-registered tests. Every invocation
regenerates its answer from the retained inputs into a *new* result file: no
training, no model inference, no conversion, no network, and never an
overwritten result.

  python scripts/pro_zero_training_diagnostics.py z1 --run-card CARD --output Z1
  python scripts/pro_zero_training_diagnostics.py z4 --run-card CARD --output Z4
  python scripts/pro_zero_training_diagnostics.py z0 --run-card CARD --output Z0 \
      --regenerated-root CROPS --conversion-summary SUMMARY --z4-result Z4
  python scripts/pro_zero_training_diagnostics.py z2 --run-card CARD --output Z2 \
      --z0-result Z0
  python scripts/pro_zero_training_diagnostics.py z3 --run-card CARD --output Z3 \
      --z0-result Z0
  python scripts/pro_zero_training_diagnostics.py z5 --run-card CARD --output Z5 \
      --z0-result Z0 --z4-result Z4

There is one canonical run card for all six tests. Prior-result paths are fixed
in advance, so later tests read them at runtime, hash them, and require the
prior result's embedded run-card hash to equal the current card hash (Z4 needs
Z1; Z0 needs Z4; Z2 and Z3 need Z0; Z5 needs Z0 and Z4).

Exit codes: 0 result written, 2 unusable run card or invocation, 3 missing or
drifted declared input, 4 output path already exists, 5 prior chain violation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import shlex
import statistics
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from types import ModuleType
from typing import Any

from qalam_ocr.normalization import _ARABIC_TO_URDU

sys.dont_write_bytecode = True

SCHEMA_VERSION = "ev-002/z0-z5-diagnostics/2"
TEST_ORDER = ("z1", "z4", "z0", "z2", "z3", "z5")
HEADER_KEYS = ("schema_version", "run_id", "created_utc", "global_invariants",
               "source_files", "tests")
ENTRY_KEYS = ("test_id", "preregistered", "comparison", "kill_rules", "inputs",
              "output", "command", "fresh_inference")
PRIOR_PATHS = {
    "z1": {"z1": "z1.json"},
    "z4": {"z1": "z1.json"},
    "z0": {"z4": "z4.json"},
    "z2": {"z0": "z0.json"},
    "z3": {"z0": "z0.json"},
    "z5": {"z0": "z0.json", "z4": "z4.json"},
}
RESULT_STATUSES = frozenset({"pass", "kill", "blocked", "partial"})
HEX_DIGITS = frozenset("0123456789abcdef")
HEX_LENGTH = 64
HASH_CHUNK = 1 << 20
EXACT_TOLERANCE = 1e-10
SHARE_OVER_50 = 50.0
SIZE_FLOOR = 0.5
SIZE_CEILING = 1.5
MAX_WORST_UIDS = 50
EVAL_MEAN_DELTA_TOLERANCE = 0.01
CONVERSION_SETTINGS = {"max_books": 9, "max_pages_per_book": 120}
CONVERSION_SUMMARY = {"books": 3, "pages": 173}
VALID_UIDS = 3709
BLANK_SENTINEL = "<blank>"
UNKNOWN_SENTINELS = frozenset({"<unk>", "<unknown>", "[UNK]"})
TRAIN_BOOKS = (
    "amrul_lughat_1891",
    "azad_naseehat_1917",
    "darbar_e_akbari_1922",
    "fasana_ajaib_1864",
)
MISSING_TRAIN_BOOKS = ("hikayat_i_hind_1875", "khatun_1906_3_4")
TRAIN_COVERAGE = {
    "books": 4,
    "rows": 1064,
    "expected_books": 6,
    "expected_rows": 5196,
    "partial": True,
    "missing_books": list(MISSING_TRAIN_BOOKS),
}
PRO_MICRO_FIELDS = ("micro_cer", "micro_wer", "median_line_cer", "share_over_50")
PRO_BOOK_FIELDS = ("base_micro_cer", "pro_micro_cer")
OWNED_EVAL_FIELDS = (("macro_cer", 2), ("macro_wer", 2), ("len_ratio", 3))
PAIRED_DELTA_FIELDS = (("mean_delta_points", 4),)
VQAIT_BOOK = "vqait_e_hind_1864"
COMPARATOR_ROOTS = {"default": "data/alto-ref", VQAIT_BOOK: "data/alto-ref-vqait"}
DISPOSITIONS = ("pixel_equal", "pixel_different", "missing_regenerated",
                "missing_comparator", "text_mismatch", "ambiguous")
FIXTURE_HEIGHT = 32
SERVING_WIDTH = 800
PAD_MULTIPLE = 32
GEOMETRY_SKIP = "skip"
GEOMETRY_TENSOR = "tensor"
DEFAULT_GLOBAL_INVARIANTS = {
    "no_training": True,
    "no_inference": True,
    "no_locked_test": True,
    "no_kaggle": True,
    "no_network": True,
    "no_external_upload": True,
    "no_fresh_inference": True,
    "never_overwrite_results": True,
    "never_modify_retained_inputs": True,
}
DEFAULT_INTERPRETATION_NOTES = [
    "val-select audit only: it is not evidence that untested character classes are safe",
    "Print Pro stays quarantined/uncertified; UTRSet/UTRNet stays CC BY-NC-SA 4.0",
    "fresh inference is outside EV-002 and needs separate owner authorization",
]


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Streamed SHA256 of one named file's bytes."""
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == HEX_LENGTH
            and set(value) <= HEX_DIGITS)


def codepoint(char: str) -> str:
    return f"U+{ord(char):04X}"


def codepoint_label(char: str) -> dict[str, str]:
    return {"char": char, "codepoint": codepoint(char),
            "name": unicodedata.name(char, "UNASSIGNED")}


def json_safe(value: Any, where: str = "$") -> Any:
    """Python value -> JSON value; a non-finite float or stray object is an error."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {where}")
        return value
    if isinstance(value, Mapping):
        return {str(key): json_safe(item, f"{where}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item, f"{where}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"not JSON-serialisable at {where}: {type(value).__name__}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """UTF-8 JSONL objects: blank lines skipped, input order kept, bad rows fail."""
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: row must be a JSON object")
        rows.append(row)
    return rows


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc


def atomic_write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    """Write to a path that must not exist: fsynced temporary file, then hard link.

    The link fails atomically when the output exists, so a result is never
    overwritten; only the temporary file is ever unlinked.
    """
    data = (json.dumps(json_safe(dict(payload)), ensure_ascii=False, sort_keys=True,
                       indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)



# --------------------------------------------------------------------------
# Run card: one canonical pre-registration for all six tests
# --------------------------------------------------------------------------

class RunCardError(Exception):
    """The run card or the invocation violates the contract (exit 2)."""


class InputHashError(RunCardError):
    """A declared input is missing or its SHA256 drifted (exit 3)."""


class PriorChainError(Exception):
    """A required prior result is absent or not from this card (exit 5)."""


@dataclass(frozen=True)
class TestEntry:
    test_id: str
    comparison: str
    kill_rules: tuple[str, ...]
    inputs: tuple[dict[str, str], ...]
    output: str
    command: str
    fresh_inference: bool


@dataclass(frozen=True)
class RunCard:
    path: Path
    sha256: str
    document: dict[str, Any]
    entry: TestEntry
    sources: tuple[dict[str, str], ...] = ()

    @property
    def root(self) -> Path:
        return self.path.parent

    @property
    def run_id(self) -> str:
        return str(self.document["run_id"])

    @property
    def invariants(self) -> dict[str, Any]:
        raw = self.document.get("global_invariants")
        return dict(raw) if isinstance(raw, Mapping) else {}

    def resolve(self, value: str) -> Path:
        """Card paths are relative to the run card unless absolute."""
        candidate = Path(value).expanduser()
        if candidate.is_absolute():
            return candidate.resolve()
        return (self.root / candidate).resolve()

    def output_path(self) -> Path:
        return self.resolve(self.entry.output)



def _require_sha(value: object, where: str) -> str:
    if not is_sha256(value):
        raise RunCardError(f"{where}: expected 64 lowercase hex characters")
    return str(value)


def _parse_entry(raw: object, index: int) -> TestEntry:
    if not isinstance(raw, Mapping):
        raise RunCardError(f"tests[{index}] must be an object")
    missing = [key for key in ENTRY_KEYS if key not in raw]
    if missing:
        raise RunCardError(f"tests[{index}] lacks {missing}")
    test_id = raw["test_id"]
    if test_id not in TEST_ORDER:
        raise RunCardError(f"tests[{index}].test_id must be one of {sorted(TEST_ORDER)}")
    if raw["preregistered"] is not True:
        raise RunCardError(f"test {test_id}: preregistered must be true")
    if not isinstance(raw["comparison"], str) or not raw["comparison"].strip():
        raise RunCardError(f"test {test_id}: comparison must be a non-empty string")
    rules = raw["kill_rules"]
    if (not isinstance(rules, list) or not rules
            or not all(isinstance(rule, str) and rule.strip() for rule in rules)):
        raise RunCardError(f"test {test_id}: kill_rules must be a non-empty string list")
    inputs = raw["inputs"]
    if not isinstance(inputs, list) or not inputs:
        raise RunCardError(f"test {test_id}: inputs must be a non-empty list")
    parsed: list[dict[str, str]] = []
    for number, item in enumerate(inputs):
        where = f"test {test_id}: inputs[{number}]"
        if not isinstance(item, Mapping) or not isinstance(item.get("path"), str):
            raise RunCardError(f"{where} must be an object with a string path")
        parsed.append({"path": item["path"], "sha256": _require_sha(item.get("sha256"), where),
                       "role": str(item.get("role", ""))})
    for key in ("output", "command"):
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise RunCardError(f"test {test_id}: {key} must be a non-empty string")
    if not isinstance(raw["fresh_inference"], bool):
        raise RunCardError(f"test {test_id}: fresh_inference must be a boolean")
    return TestEntry(str(test_id), raw["comparison"], tuple(rules), tuple(parsed),
                     raw["output"], raw["command"], raw["fresh_inference"])


def load_run_card(path: Path, test_id: str) -> RunCard:
    """Parse and validate the single canonical card and select *test_id*."""
    document = read_json(path)
    if not isinstance(document, Mapping):
        raise RunCardError(f"{path}: run card must be a JSON object")
    missing = [key for key in HEADER_KEYS if key not in document]
    if missing:
        raise RunCardError(f"{path}: run card lacks {missing}")
    if not isinstance(document["schema_version"], str) or not document["schema_version"]:
        raise RunCardError(f"{path}: schema_version must be a non-empty string")
    if not isinstance(document["run_id"], str) or not document["run_id"].strip():
        raise RunCardError(f"{path}: run_id must be a non-empty string")
    if not isinstance(document["global_invariants"], Mapping):
        raise RunCardError(f"{path}: global_invariants must be an object")
    if not isinstance(document["source_files"], Mapping):
        raise RunCardError(f"{path}: source_files must be an object")
    tests = document["tests"]
    if not isinstance(tests, list):
        raise RunCardError(f"{path}: tests must be a list")
    entries = [_parse_entry(raw, number) for number, raw in enumerate(tests)]
    ids = [entry.test_id for entry in entries]
    if len(ids) != len(set(ids)):
        raise RunCardError(f"{path}: duplicate test_id entries")
    if ids != list(TEST_ORDER):
        raise RunCardError(f"{path}: tests must list exactly {list(TEST_ORDER)}; got {ids}. "
                           "A partial run card cannot execute any test")
    matches = [entry for entry in entries if entry.test_id == test_id]
    if not matches:
        raise RunCardError(f"{path}: no test entry for {test_id!r}")
    sources = verify_source_files(path.parent, document["source_files"])
    return RunCard(path=path, sha256=sha256_file(path), document=dict(document),
                   entry=matches[0], sources=sources)


def verify_source_files(root: Path, raw: object) -> tuple[dict[str, str], ...]:
    """Top-level source_files is a path -> SHA256 record; every record is verified."""
    if not isinstance(raw, Mapping) or not raw:
        raise RunCardError("source_files must be a non-empty path -> SHA256 object")
    records: list[dict[str, str]] = []
    faults: list[str] = []
    for declared, digest in raw.items():
        if not isinstance(declared, str) or not declared.strip():
            raise RunCardError("source_files keys must be non-empty paths")
        _require_sha(digest, f"source_files[{declared!r}]")
        candidate = Path(declared).expanduser()
        path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        try:
            actual = sha256_file(path)
        except FileNotFoundError:
            faults.append(f"{path}: declared source file is missing")
            continue
        if actual != digest:
            faults.append(f"{path}: source SHA256 mismatch (declared {digest!r}, found {actual})")
            continue
        records.append({"path": str(path), "sha256": actual})
    if faults:
        raise InputHashError("; ".join(faults))
    return tuple(records)


def invariant_kills(invariants: Mapping[str, Any]) -> list[str]:
    """Universal kill: every pinned invariant must be asserted true."""
    return [f"global invariant not asserted: {key}" for key in sorted(DEFAULT_GLOBAL_INVARIANTS)
            if invariants.get(key) is not True]


def expected_rows(card: RunCard) -> int:
    """Production val rows (3,709) unless a synthetic card pins a smaller fixture."""
    value = card.document.get("valid_uids", VALID_UIDS)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RunCardError(f"{card.path}: valid_uids must be a positive integer")
    return value


def verify_inputs(card: RunCard) -> list[dict[str, str]]:
    """Re-hash every declared input; all faults are collected before raising (exit 3)."""
    records: dict[str, dict[str, str]] = {}
    faults: list[str] = []
    for entry in card.entry.inputs:
        path = card.resolve(entry["path"])
        known = records.get(str(path))
        if known is not None:
            if known["sha256"] != entry["sha256"]:
                faults.append(f"{path}: declared twice with different SHA256")
            continue
        try:
            actual = sha256_file(path)
        except FileNotFoundError:
            faults.append(f"{path}: missing declared input")
            continue
        if actual != entry["sha256"]:
            faults.append(f"{path}: SHA256 mismatch (declared {entry['sha256']!r}, "
                          f"found {actual})")
        records[str(path)] = {"path": str(path), "sha256": actual, "role": entry["role"]}
    if faults:
        raise InputHashError("; ".join(faults))
    return list(records.values())


def _same_path(left: str, right: Path) -> bool:
    return Path(left).expanduser().resolve() == right.expanduser().resolve()


def command_faults(card: RunCard, args: argparse.Namespace) -> list[str]:
    """The recorded command must be this exact diagnostic invocation, shlex-parsed.

    Only an optional leading ``PYTHONPATH=src`` is accepted; the program must be
    ``../.venv/bin/python scripts/pro_zero_training_diagnostics.py`` (a bare
    python/python3 is also accepted for programmatic tests). Every supplied flag,
    path and the test id must equal the invocation actually being executed.
    """
    faults: list[str] = []
    try:
        parts = shlex.split(card.entry.command)
    except ValueError as exc:
        return [f"recorded command is not shell-parseable: {exc}"]
    if any(any(mark in part for mark in (";", "&&", "||", "|", ">", "<", "`", "$("))
           for part in parts):
        faults.append("recorded command contains a shell operator or redirection")
    if parts and "=" in parts[0]:
        if parts[0] != "PYTHONPATH=src":
            faults.append(f"recorded command sets an unpermitted environment: {parts[0]}")
        parts = parts[1:]
    if len(parts) < 3:
        return faults + ["recorded command is not a full runner invocation"]
    executable, script, recorded_test, *rest = parts
    if not (Path(executable).name in {"python", "python3"} or executable.endswith("/python")):
        faults.append(f"recorded command executable {executable!r} is not the project python")
    if script != "scripts/pro_zero_training_diagnostics.py":
        faults.append(f"recorded command runs {script!r}, not the diagnostics runner")
    if recorded_test != args.test or recorded_test != card.entry.test_id:
        faults.append(f"recorded command runs {recorded_test!r}, not {args.test!r}")
    expected: dict[str, Path] = {"--run-card": args.run_card, "--output": args.output}
    for operand in ("regenerated_root", "conversion_summary", "z0_result", "z4_result"):
        value = getattr(args, operand)
        if value is not None:
            expected["--" + operand.replace("_", "-")] = value
    recorded: dict[str, str] = {}
    position = 0
    while position < len(rest):
        flag = rest[position]
        if not flag.startswith("--"):
            faults.append(f"recorded command has an unexpected argument {flag!r}")
            position += 1
            continue
        if "=" in flag:
            flag, value = flag.split("=", 1)
            position += 1
        elif position + 1 < len(rest):
            value = rest[position + 1]
            position += 2
        else:
            faults.append(f"recorded command flag {flag} has no value")
            break
        if flag in recorded:
            faults.append(f"recorded command repeats {flag}")
        recorded[flag] = value
    for flag, value in expected.items():
        if flag not in recorded:
            faults.append(f"recorded command omits {flag} supplied to this invocation")
        elif not _same_path(recorded[flag], value):
            faults.append(f"recorded command {flag} {recorded[flag]!r} differs from "
                          f"this invocation {value}")
    for flag in sorted(set(recorded) - set(expected)):
        faults.append(f"recorded command carries unrequested flag {flag}")
    if card.entry.fresh_inference:
        faults.append("a fresh-inference entry is outside EV-002 and cannot run here")
    return faults


def check_output(card: RunCard, output: Path) -> Path:
    """The CLI output must be the pre-registered path and must not exist yet (exit 4)."""
    actual = output.expanduser().resolve()
    declared = card.output_path()
    if actual != declared:
        raise RunCardError(f"output {actual} is not the pre-registered output {declared}")
    if declared.exists():
        raise FileExistsError(f"refusing to overwrite an existing result: {declared}")
    return declared


PRIOR_NAMES = ("z1", "z4", "z0")


def card_field(card: RunCard, key: str) -> Path:
    """A card-level path setting (canonical_dir, regenerated_root, ...) from the card."""
    value = card.document.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RunCardError(f"{card.path}: run card lacks the path setting '{key}'")
    return card.resolve(value)


def prior_path(card: RunCard, prior_id: str) -> Path:
    """Fixed prior-result path: the canonical result directory plus <id>.json."""
    return card_field(card, "canonical_dir") / f"{prior_id}.json"


def prior_records(card: RunCard, paths: Mapping[str, Path]) -> dict[str, Any]:
    """Hash each fixed prior result and require its embedded card hash to match."""
    records: dict[str, Any] = {"run_card_sha256": card.sha256}
    for prior_id, path in paths.items():
        if not path.is_file():
            raise PriorChainError(f"{card.entry.test_id} requires the fixed {prior_id} result at "
                                  f"{path}, which does not exist")
        document = read_json(path)
        embedded = document.get("run_card_sha256") if isinstance(document, Mapping) else None
        records[prior_id] = {"test_id": prior_id, "path": str(path.resolve()),
                             "sha256": sha256_file(path), "run_card_sha256": embedded}
        if embedded != card.sha256:
            raise PriorChainError(f"{prior_id} at {path} was produced under run card "
                                  f"{embedded!r}, not the current {card.sha256}")
    return records


def prior_signals(document: Mapping[str, Any], test_id: str) -> list[dict[str, str]]:
    """Kills and blockers a prior result hands on, with their reach."""
    out: list[dict[str, str]] = []
    for kind in ("kill_rules_fired", "blockers"):
        raw = document.get(kind)
        for detail in raw if isinstance(raw, list) else []:
            text = str(detail)
            mechanical = test_id == "z4" and ("target" in text or "charset" in text)
            out.append({"test": test_id, "kind": kind,
                        "scope": "mechanical" if mechanical else "blocking",
                        "detail": text})
    return out


def blocking(signals: Sequence[Mapping[str, str]]) -> list[str]:
    return [f"{signal['test']} {signal['kind']}: {signal['detail']}"
            for signal in signals if signal["scope"] == "blocking"]


def result_envelope(card: RunCard, status: str, *,
                    comparison_executed: bool, ignore_invariants: Sequence[str] = (),
                    kill_rules_fired: Sequence[str] = (),
                    blockers: Sequence[str] = (), interpretation_allowed: bool = True,
                    inputs: Sequence[Mapping[str, str]] = (),
                    priors: Mapping[str, Any] | None = None,
                    data: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The common result envelope; an entry with no comparison must explain itself."""
    from qalam_ocr import metrics, normalization

    if status not in RESULT_STATUSES:
        raise ValueError(f"status {status!r} is not one of {sorted(RESULT_STATUSES)}")
    if not comparison_executed and not kill_rules_fired and not blockers:
        raise ValueError("a result that ran no comparison must name a kill or a blocker")
    notes = list(DEFAULT_INTERPRETATION_NOTES)
    if ignore_invariants:
        notes.append("run card does not assert " + ", ".join(ignore_invariants)
                     + "; this entry is provenance only and the run relied on the invoking "
                     "task authorization")
    return {
        "schema_version": SCHEMA_VERSION,
        "test_id": card.entry.test_id,
        "run_id": card.run_id,
        "status": status,
        "comparison_executed": bool(comparison_executed),
        "kill_rules_fired": sorted(set(kill_rules_fired)),
        "blockers": list(blockers),
        "interpretation_allowed": bool(interpretation_allowed),
        "interpretation_notes": notes,
        "run_card_sha256": card.sha256,
        "run_card_path": str(card.path.resolve()),
        "run_card_comparison": card.entry.comparison,
        "run_card_kill_rules": list(card.entry.kill_rules),
        "inputs": [dict(record) for record in inputs],
        "source_files": [dict(record) for record in card.sources],
        "prior_results": dict(priors) if priors is not None else {"run_card_sha256": card.sha256},
        "command": card.entry.command,
        "created_utc": utc_now(),
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "scorer_sha256": sha256_file(Path(metrics.__file__)),
            "normalizer_sha256": sha256_file(Path(normalization.__file__)),
        },
        "data": dict(data or {}),
    }


# --------------------------------------------------------------------------
# Repository modules, imported unchanged
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Repo:
    """The repository root this runner lives in (src/ and kaggle/ are siblings)."""
    root: Path

    def load(self, name: str, relative: str) -> ModuleType:
        cached = sys.modules.get(name)
        if cached is not None:
            return cached
        spec = importlib.util.spec_from_file_location(name, self.root / relative)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {relative}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def protocol(self) -> ModuleType:
        return self.load("qalam_z0z5_protocol", "kaggle/protocol.py")

    def owned_pretrain(self) -> ModuleType:
        return self.load("owned_pretrain", "kaggle/owned_pretrain.py")

    def owned_finetune(self) -> ModuleType:
        return self.load("owned_finetune", "kaggle/owned_finetune.py")

    def owned_eval(self) -> ModuleType:
        return self.load("owned_eval", "kaggle/owned_eval.py")

    def predict(self) -> ModuleType:
        return self.load("qalam_z0z5_predict", "src/qalam_ocr/predict.py")


def default_repo() -> Repo:
    return Repo(Path(__file__).resolve().parents[1])


@dataclass(frozen=True)
class Case:
    """One val line: its reference and the two arms' hypotheses."""
    uid: str
    image: str
    reference: str
    base: str
    pro: str
    book: str


def book_of(image: str) -> str:
    """Book slug of an original line path (.../<book>/<stem>.png)."""
    parts = [part for part in image.replace(chr(92), "/").split("/") if part]
    return parts[-2] if len(parts) >= 2 else ""


def load_cases(val_path: Path, eval_path: Path, journals: Mapping[str, Path],
               expected_rows: int | None = None) -> list[Case]:
    """Read val, val-eval and one journal per arm; any integrity defect raises."""
    raw, evaluated = read_jsonl(val_path), read_jsonl(eval_path)
    if expected_rows is not None and (len(raw) != expected_rows or len(evaluated) != expected_rows):
        raise ValueError(f"expected {expected_rows} rows, read {len(raw)} and {len(evaluated)}")
    if len(raw) != len(evaluated):
        raise ValueError(f"val rows {len(raw)} != val-eval rows {len(evaluated)}")
    uids = [f"r{index:05d}" for index in range(len(evaluated))]
    recorded = [row.get("uid") for row in evaluated]
    if recorded != uids:
        raise ValueError("val UIDs are not unique and ordered r00000..rNNNNN")
    hypothesise: dict[str, dict[str, str]] = {}
    for arm, path in journals.items():
        rows = read_jsonl(path)
        if [row.get("uid") for row in rows] != uids:
            raise ValueError(f"journal {arm} UID/denominator sequence differs from val-eval")
        hypothesise[arm] = {str(row["uid"]): str(row.get("text", "")) for row in rows}
    cases: list[Case] = []
    for index, (row, base) in enumerate(zip(raw, evaluated, strict=True)):
        uid = uids[index]
        if row.get("image") != base.get("image"):
            raise ValueError(f"{uid}: val image != val-eval image")
        if row.get("text") != base.get("reference"):
            raise ValueError(f"{uid}: val text != val-eval reference")
        cases.append(Case(uid=uid, image=str(base.get("image", "")),
                          reference=str(base.get("reference", "")),
                          base=hypothesise["base"][uid], pro=hypothesise["pro"][uid],
                          book=book_of(str(base.get("image", "")))))
    return cases


def arms(cases: Sequence[Case], arm: str) -> list[str]:
    return [getattr(case, arm) for case in cases]


def references(cases: Sequence[Case]) -> list[str]:
    return [case.reference for case in cases]



# --------------------------------------------------------------------------
# Scoring helpers: unchanged primitives under a chosen transform
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PairScore:
    """The estimands of kaggle.protocol.score for one hypothesis set."""
    n: int
    micro_cer: float
    micro_wer: float
    median_line_cer: float
    mean_line_cer: float
    share_over_50: float


def score_with_transform(refs: Sequence[str], hyps: Sequence[str],
                         transform: Callable[[str], str]) -> PairScore:
    """protocol.score's estimands over *transform*-normalized text, same rules."""
    from qalam_ocr.metrics import edit_distance

    if len(refs) != len(hyps):
        raise ValueError(f"references ({len(refs)}) and hypotheses ({len(hyps)}) differ")
    refs_n, hyps_n = [transform(ref) for ref in refs], [transform(hyp) for hyp in hyps]
    total_chars = sum(len(ref) for ref in refs_n)
    errors = sum(edit_distance(ref, hyp) for ref, hyp in zip(refs_n, hyps_n, strict=True))
    total_words = sum(len(ref.split()) for ref in refs_n)
    word_errors = sum(edit_distance(ref.split(), hyp.split())
                      for ref, hyp in zip(refs_n, hyps_n, strict=True))
    line_cers = [100.0 * edit_distance(ref, hyp) / len(ref)
                 for ref, hyp in zip(refs_n, hyps_n, strict=True) if ref]
    return PairScore(
        n=len(refs_n),
        micro_cer=(100.0 * errors / total_chars) if total_chars else 0.0,
        micro_wer=(100.0 * word_errors / total_words) if total_words else 0.0,
        median_line_cer=float(statistics.median(line_cers)) if line_cers else 0.0,
        mean_line_cer=(sum(line_cers) / len(line_cers)) if line_cers else 0.0,
        share_over_50=(100.0 * sum(1 for cer in line_cers if cer > SHARE_OVER_50)
                       / len(line_cers)) if line_cers else 0.0)


@dataclass(frozen=True)
class BlockScore:
    """The owned-eval block estimands reproduced from the unchanged primitives."""
    cer: float
    wer: float
    len_ratio: float
    chars_ref: int
    chars_hyp: int


def historical_block_scores(refs: Sequence[str], hyps: Sequence[str]) -> BlockScore:
    """owned_eval.score_block without importing the model runner.

    Each line is one block: 100*mean(block_cer(ref, [hyp])["cer"]) under
    JIWER_COMPAT, 100*mean(word_error_rate(ref, hyp, JIWER_COMPAT)) and
    mean(block_cer(...)["len_ratio"]).
    """
    from qalam_ocr.bench.stitch import block_cer
    from qalam_ocr.metrics import word_error_rate
    from qalam_ocr.normalization import JIWER_COMPAT

    cers: list[float] = []
    wers: list[float] = []
    ratios: list[float] = []
    chars_ref = chars_hyp = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        block = block_cer(ref, [hyp])
        cers.append(float(block["cer"]))
        wers.append(float(word_error_rate(ref, hyp, JIWER_COMPAT)))
        ratios.append(finite_ratio(float(block["len_ratio"])))
        chars_ref += int(block["chars_ref"])
        chars_hyp += int(block["chars_hyp"])
    count = len(cers)
    return BlockScore(cer=(sum(cers) / count) if count else 0.0,
                      wer=(sum(wers) / count) if count else 0.0,
                      len_ratio=(sum(ratios) / count) if count else 0.0,
                      chars_ref=chars_ref, chars_hyp=chars_hyp)


def finite_ratio(value: float) -> float:
    """An empty reference with output is an unbounded ratio; cap it for JSON."""
    return value if math.isfinite(value) else 3.0


def sign(value: float, tolerance: float = 1e-9) -> str:
    if not math.isfinite(value):
        return "nonfinite"
    if abs(value) <= tolerance:
        return "zero"
    return "higher" if value > 0 else "lower"



# --------------------------------------------------------------------------
# Z1 - Unicode normalization audit
# --------------------------------------------------------------------------

BIDI_FORMAT = {
    "\u061c": "ALM", "\u200e": "LRM", "\u200f": "RLM",
    "\u202a": "LRE", "\u202b": "RLE", "\u202c": "PDF", "\u202d": "LRO", "\u202e": "RLO",
    "\u2066": "LRI", "\u2067": "RLI", "\u2068": "FSI", "\u2069": "PDI",
}
JOINER_CHARS = ("\u200c", "\u200d", "\u0640")
DIGIT_STYLES = {
    "urdu": [chr(0x06F0 + index) for index in range(10)],
    "arabic_indic": [chr(0x0660 + index) for index in range(10)],
    "ascii": list("0123456789"),
}
# The exact Arabic-variant fold map EVAL documents and applies on its own: the live
# normalizer table, copied so Z1 classification can never drift from pinned code.
EVAL_FOLDS: dict[str, str] = dict(_ARABIC_TO_URDU)
CODEPOINT_CLASSES: tuple[tuple[str, str], ...] = (
    ("arabic_comma", "\u060c"), ("arabic_semicolon", "\u061b"),
    ("arabic_question_mark", "\u061f"), ("urdu_full_stop", "\u06d4"),
    ("hamza", "\u0621"), ("alef_madda", "\u0622"), ("alef_hamza_above", "\u0623"),
    ("waw_hamza", "\u0624"), ("alef_hamza_below", "\u0625"), ("yeh_hamza", "\u0626"),
    ("alef", "\u0627"), ("teh_marbuta", "\u0629"), ("alef_wasla", "\u0671"),
    ("do_chashmi_heh", "\u06be"), ("arabic_heh", "\u0647"), ("urdu_heh_goal", "\u06c1"),
    ("teh_marbuta_goal", "\u06c3"), ("arabic_kaf", "\u0643"), ("urdu_keheh", "\u06a9"),
    ("arabic_yeh", "\u064a"), ("urdu_yeh", "\u06cc"), ("tatweel", "\u0640"),
    ("zwnj", "\u200c"), ("zwj", "\u200d"), ("bom", "\ufeff"),
)


def is_control(char: str) -> bool:
    return unicodedata.category(char) in {"Cc", "Cf", "Cs", "Co", "Zl", "Zp"}


def normalize_identity(text: str) -> str:
    """Identity arm: the untouched input string (the RAW preset still normalizes)."""
    return text


def normalize_nfc(text: str) -> str:
    """The diagnostic NFC-only arm: the pinned standard-library transform."""
    return unicodedata.normalize("NFC", text)


def normalize_eval(text: str) -> str:
    """The unchanged EVAL preset."""
    from qalam_ocr.normalization import EVAL, normalize

    return normalize(text, EVAL)


def named_stages() -> list[tuple[str, Callable[[str], str]]]:
    """EVAL replayed one named stage at a time, in normalize()'s own order."""
    from qalam_ocr.normalization import _FORMAT_CHARS, BOM, EVAL, ZWJ, ZWNJ, _clean_whitespace

    drop = (set(_FORMAT_CHARS) - {ZWNJ, ZWJ}) if EVAL.drop_format_chars else set()
    if EVAL.drop_zero_width:
        drop = drop | {ZWNJ, ZWJ}

    def whitespace(text: str) -> str:
        return _clean_whitespace(text, strip_lines=EVAL.strip_lines,
                                 collapse_lines=EVAL.collapse_lines)

    return [
        ("bom_removal", lambda text: text.lstrip(BOM)),
        ("format_removal", lambda text: "".join(char for char in text if char not in drop)),
        ("nfkc_unfold", lambda text: unicodedata.normalize("NFKC", text)),
        ("nfc", lambda text: unicodedata.normalize("NFC", text)),
        ("arabic_variant_folds",
         lambda text: "".join(EVAL_FOLDS.get(char, char) for char in text)),
        ("tatweel_removal", lambda text: text.replace("\u0640", "")),
        ("whitespace_repair", whitespace),
        ("final_nfc", lambda text: unicodedata.normalize("NFC", text)),
    ]


def stage_attribution(texts: Sequence[str]) -> dict[str, Any]:
    """EVAL replayed stage-by-stage, each stage applied to the previous output.

    The final replayed string must equal normalize_eval(text) for every input;
    otherwise the named stages are not a faithful decomposition of EVAL.
    """
    stages = named_stages()
    stage_report = {name: {"changed_lines": 0, "codepoint_edits": 0}
                    for name, _ in stages}
    mismatched: list[str] = []
    for index, text in enumerate(texts):
        current = text
        for name, stage in stages:
            out = stage(current)
            if out != current:
                stage_report[name]["changed_lines"] += 1
                stage_report[name]["codepoint_edits"] += len(codepoint_inventory(current, out))
            current = out
        if current != normalize_eval(text):
            mismatched.append(f"line[{index}] final replay differs from EVAL")
    return {"stages": stage_report, "rows": len(texts),
            "final_replay_equals_eval": not mismatched,
            "mismatched_lines": len(mismatched),
            "mismatches": mismatched[:10]}


def replay_divergence(texts: Sequence[str], transform: Callable[[str], str]) -> list[str]:
    """Final sequential replay versus *transform*; meaningful for EVAL only."""
    stages = named_stages()
    for text in texts:
        current = text
        for _, stage in stages:
            current = stage(current)
        if current != transform(text):
            return ["final_replay"]
    return []


def classify_opcode(removed: str, added: str, kind: str) -> str:
    """Explain one opcode as canonical composition, a documented fold, or whitespace."""
    if kind == "delete":
        return "deletion"
    if kind == "insert":
        return "insertion"
    if unicodedata.normalize("NFC", removed) == unicodedata.normalize("NFC", added):
        return "nfc_canonical_composition"
    if unicodedata.normalize("NFKC", removed) == unicodedata.normalize("NFKC", added):
        return "nfkc_compatibility_composition"
    if len(removed) == len(added) and all(
            EVAL_FOLDS.get(left, left) == right for left, right in zip(removed, added, strict=True)):
        return "documented_eval_fold"
    chained = "".join(EVAL_FOLDS.get(char, char)
                      for char in unicodedata.normalize("NFKC", removed))
    if removed and chained == added:
        return "documented_eval_fold"
    if removed + added and all(char.isspace() for char in removed + added):
        return "whitespace_repair"
    return "unclassified"


def codepoint_inventory(raw: str, transformed: str) -> list[dict[str, Any]]:
    """Deterministic SequenceMatcher(autojunk=False) opcode inventory, sorted by key.

    A same-length rewrite over differing characters is one replacement per position;
    every other opcode keeps its exact removed/added spans. Alignment is codepoint
    evidence, never a linguistic claim.
    """
    found: dict[str, dict[str, Any]] = {}
    matcher = SequenceMatcher(None, raw, transformed, autojunk=False)
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            continue
        pairs = list(zip(raw[a0:a1], transformed[b0:b1], strict=False))
        if tag == "replace" and (a1 - a0) == (b1 - b0) and all(a != b for a, b in pairs):
            for left, right in pairs:
                bucket = found.setdefault(f"replace:{left}->{right}", {
                    "kind": "replace", "before": left, "after": right, "occurrences": 0})
                bucket["occurrences"] += 1
            continue
        removed = raw[a0:a1] if tag != "insert" else ""
        added = transformed[b0:b1] if tag != "delete" else ""
        bucket = found.setdefault(f"{tag}:{removed}->{added}", {
            "kind": tag, "before": removed, "after": added, "occurrences": 0})
        bucket["occurrences"] += 1
    rows: list[dict[str, Any]] = []
    for key in sorted(found):
        change = found[key]
        before = [codepoint_label(char) for char in change["before"]]
        after = [codepoint_label(char) for char in change["after"]]
        rows.append({
            **change,
            "key": key,
            "before_codepoints": [item["codepoint"] for item in before],
            "after_codepoints": [item["codepoint"] for item in after],
            "before_names": [item["name"] for item in before],
            "after_names": [item["name"] for item in after],
            "classification": classify_opcode(change["before"], change["after"],
                                              change["kind"]),
        })
    return rows


def visible_signature(text: str) -> list[tuple[str, str]]:
    """Semantic codepoints with pre-registered tatweel and whitespace repair applied.

    Tatweel is orthographic elongation and whitespace runs are collapsed exactly as
    EVAL's pinned whitespace repair does; neither may fire the deletion kill. Every
    other non-control codepoint is retained, so letters, digits and punctuation stay
    fail-closed. A compatibility presentation form carries its NFKC+fold basis so the
    pre-registered NFKC stage is not misreported as a semantic deletion.
    """
    def basis(char: str) -> str:
        compatible = unicodedata.normalize("NFKC", char)
        if len(compatible) == 1:
            compatible = EVAL_FOLDS.get(compatible, compatible)
        return unicodedata.normalize("NFC", compatible)

    out: list[tuple[str, str]] = []
    pending_space = False
    for char in unicodedata.normalize("NFD", text):
        if is_control(char) or char == "ـ":
            continue
        if char.isspace():
            pending_space = bool(out)
            continue
        if pending_space:
            out.append((" ", " "))
            pending_space = False
        out.append((char, basis(char)))
    return out


def unexplained_removals(seq_in: Sequence[tuple[str, str]],
                         seq_out: Sequence[tuple[str, str]]) -> list[str]:
    """Non-control input codepoints the output cannot explain, in input order."""
    kept: Counter[str] = Counter()
    for char, basis in seq_out:
        kept[basis] += 1
        kept[char] += 1
    out: list[str] = []
    for char, basis in seq_in:
        if char != basis:
            continue
        if kept[char] > 0:
            kept[char] -= 1
            continue
        folded = EVAL_FOLDS.get(char)
        if folded is not None and kept[folded] > 0:
            kept[folded] -= 1
            continue
        out.append(char)
    return out


def kill_semantic_deletion(raw: str, transformed: str, label: str) -> list[str]:
    """Conservative fail-closed check of one line under one transform."""
    faults = [f"{label}: transform deleted {codepoint(char)}; semantic neutrality cannot "
              "be established mechanically (fail closed)"
              for char in unexplained_removals(visible_signature(raw),
                                                visible_signature(transformed))]
    before = Counter(char for char in raw if char in BIDI_FORMAT or char in JOINER_CHARS)
    after = Counter(char for char in transformed
                    if char in BIDI_FORMAT or char in JOINER_CHARS)
    for char in sorted(before):
        lost = before[char] - after.get(char, 0)
        if lost > 0 and char != "\u0640":
            faults.append(f"{label}: transform removed bidi/joiner {codepoint(char)} x{lost}")
    return faults


def scan_transform(cases: Sequence[Case], arm: str, transform: Callable[[str], str],
                   ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Changed UIDs, semantic-deletion faults and the codepoint inventory of one arm."""
    faults: list[str] = []
    changed: set[str] = set()
    merged: dict[str, dict[str, Any]] = {}
    for side, texts in (("reference", references(cases)), (arm, arms(cases, arm))):
        for case, text in zip(cases, texts, strict=True):
            out = transform(text)
            if out != text:
                changed.add(case.uid)
            faults.extend(kill_semantic_deletion(text, out, f"{side}/{case.uid}"))
            for change in codepoint_inventory(text, out):
                bucket = merged.setdefault(change["key"], {
                    **{key: value for key, value in change.items() if key != "occurrences"},
                    "occurrences": 0, "uids": [], "sides": set()})
                bucket["occurrences"] += change["occurrences"]
                bucket["uids"].append(case.uid)
                bucket["sides"].add(side)
    rows = [{**merged[key], "sides": sorted(merged[key]["sides"]),
             "uids": sorted(set(merged[key]["uids"]))} for key in sorted(merged)]
    return faults, sorted(changed), rows


def character_inventory(texts: Sequence[str], uids: Sequence[str],
                        transform: Callable[[str], str]) -> dict[str, Any]:
    """Raw and transformed occurrences, plus raw UIDs, for every audited class."""
    after_all = [transform(text) for text in texts]
    classes: list[dict[str, Any]] = []
    for label, char in CODEPOINT_CLASSES:
        raw_ids = sorted({uid for uid, text in zip(uids, texts, strict=True) if char in text})
        out_ids = sorted({uid for uid, text in zip(uids, after_all, strict=True) if char in text})
        classes.append({"label": label, **codepoint_label(char),
                        "raw_occurrences": sum(text.count(char) for text in texts),
                        "transformed_occurrences": sum(text.count(char) for text in after_all),
                        "raw_uids": raw_ids, "transformed_uids": out_ids})
    for style, digits in DIGIT_STYLES.items():
        classes.append({
            "label": f"digit_style_{style}",
            "codepoints": [codepoint(digit) for digit in digits],
            "raw_occurrences": sum(text.count(digit) for text in texts for digit in digits),
            "transformed_occurrences": sum(text.count(digit) for text in after_all
                                           for digit in digits),
            "raw_uids": sorted({uid for uid, text in zip(uids, texts, strict=True)
                                if any(digit in text for digit in digits)}),
        })
    criteria = (("whitespace", str.isspace),
                 ("diacritic", lambda char: unicodedata.category(char) == "Mn"))
    counts = {label: {"raw": Counter(), "transformed": Counter()} for label, _ in criteria}
    for raw, out in zip(texts, after_all, strict=True):
        for label, criterion in criteria:
            counts[label]["raw"].update(char for char in raw if criterion(char))
            counts[label]["transformed"].update(char for char in out if criterion(char))
    rows = [{"char": char, "codepoint": codepoint(char), "raw": counts[label]["raw"][char],
             "transformed": counts[label]["transformed"][char]}
            for label in counts for char in sorted(set(counts[label]["raw"])
                                                   | set(counts[label]["transformed"]))]
    bidi = [{**codepoint_label(char), "bidi_class": name,
             "raw": sum(text.count(char) for text in texts),
             "transformed": sum(text.count(char) for text in after_all)}
            for char, name in sorted(BIDI_FORMAT.items())]
    return {"classes": classes, "whitespace_and_diacritics": rows, "bidi_controls": bidi}




def audit_transforms() -> list[tuple[str, Callable[[str], str]]]:
    """Map a transform onto the named EVAL stage it reproduces, for attribution."""
    return [("identity", normalize_identity), ("nfc", normalize_nfc), ("eval", normalize_eval)]


def pair_to_dict(score: PairScore) -> dict[str, Any]:
    return {"n": score.n, "micro_cer": score.micro_cer, "micro_wer": score.micro_wer,
            "median_line_cer": score.median_line_cer, "mean_line_cer": score.mean_line_cer,
            "share_over_50": score.share_over_50}


def stage_for(name: str) -> str:
    """Identity is untouched text; NFC-only and EVAL are pinned named stages."""
    return {"identity": "identity_untouched", "nfc": "nfc_only", "eval": "eval_replay"}[name]


def run_z1(card: RunCard) -> dict[str, Any]:
    """Val-select audit of the reference and both prediction arms."""
    inputs = verify_inputs(card)
    priors = prior_records(card, {})
    try:
        cases = load_cases(card_field(card, "val_jsonl"), card_field(card, "val_eval_jsonl"),
                           {"base": card_field(card, "journal_base_jsonl"),
                            "pro": card_field(card, "journal_pro_jsonl")}, expected_rows(card))
    except (OSError, ValueError) as exc:
        return result_envelope(card, "kill", comparison_executed=False, kill_rules_fired=[
            f"z1_kill:val_reference_or_journal_integrity: {exc}"],
            interpretation_allowed=False, inputs=inputs, priors=priors, data={"rows": 0})
    faults: list[str] = []
    report: dict[str, Any] = {"rows": len(cases), "arm_reports": {}}
    for arm in ("base", "pro"):
        per_transform: dict[str, Any] = {}
        texts = [case.reference for case in cases] + arms(cases, arm)
        uids = [case.uid for case in cases] * 2
        eval_stages = stage_attribution(texts)
        if not eval_stages["final_replay_equals_eval"]:
            faults.append("sequential EVAL stage replay does not reproduce normalize_eval: "
                          + "; ".join(eval_stages["mismatches"]))
        for name, transform in audit_transforms():
            found, changed, rows = scan_transform(cases, arm, transform)
            faults.extend(found)
            per_transform[name] = {
                "stage": stage_for(name),
                "changed_uid_count": len(changed), "changed_uids": changed,
                "inventory": rows,
                "stage_replay": eval_stages if name == "eval" else None,
                "replay_divergence": (replay_divergence(texts, transform)
                                      if name == "eval" else []),
                "characters": character_inventory(texts, uids, transform),
            }
        report["arm_reports"][arm] = per_transform
    refs = references(cases)
    scores: dict[str, dict[str, Any]] = {}
    for arm in ("base", "pro"):
        hyps = arms(cases, arm)
        scores[arm] = {name: pair_to_dict(score_with_transform(refs, hyps, transform))
                       for name, transform in audit_transforms()}
        block = historical_block_scores(refs, hyps)
        scores[arm]["owned_eval_block"] = {"block_macro_cer": 100.0 * block.cer,
                                           "block_macro_wer": 100.0 * block.wer,
                                           "block_len_ratio": block.len_ratio}
    report["scores"] = scores
    deltas = {name: scores["pro"][name]["micro_cer"] - scores["base"][name]["micro_cer"]
              for name in ("identity", "nfc", "eval")}
    report["pro_minus_base_micro_cer"] = deltas
    report["pro_minus_base_signs"] = {name: sign(value) for name, value in deltas.items()}
    report["zero_coverage_classes"] = {
        name: sorted({label for label, _ in CODEPOINT_CLASSES} - {
            row["label"] for row in report["arm_reports"]["base"][name][
                "characters"]["classes"] if row["raw_occurrences"]})
        for name in ("identity", "nfc", "eval")}
    unclassified = sorted({row["key"] for arm in report["arm_reports"]
                           for name in ("identity", "nfc", "eval")
                           for row in report["arm_reports"][arm][name]["inventory"]
                           if row["classification"] == "unclassified"})
    faults.extend(f"unclassified transformation {key}: not NFC/NFKC composition, a documented "
                  "EVAL fold, tatweel removal or whitespace repair" for key in unclassified)
    signs = report["pro_minus_base_signs"]
    if signs["eval"] == "lower" and signs["identity"] != "lower":
        faults.append("EVAL shows Pro improvement while identity does not agree in sign")
    killed = bool(faults)
    return result_envelope(card, "kill" if killed else "pass", comparison_executed=True,
                            kill_rules_fired=[f"z1_kill: {fault}" for fault in faults],
                            interpretation_allowed=not killed, inputs=inputs, priors=priors,
                            data=report)


# --------------------------------------------------------------------------
# Z4 - charset/OOV and target integrity (the exact preserved filter)
# --------------------------------------------------------------------------

def model_target(ref: str, index: Mapping[str, int]) -> list[int]:
    """The preserved Kaggle mapping: `ref = str(text).strip()`, then `if ch in index`."""
    stripped = ref.strip()
    return [index[char] for char in stripped if char in index]


def charset_index(charset: Sequence[str]) -> dict[str, int]:
    """One-to-one non-blank character -> class index; raises on any inconsistency."""
    index: dict[str, int] = {}
    for position, char in enumerate(charset):
        if position == 0:
            continue
        if char in index:
            raise ValueError(f"charset maps {codepoint(char)} to two classes")
        index[char] = position
    return index


def build_charset_list() -> list[str]:
    from qalam_ocr.engine.hrnet_ctc import build_charset

    return list(build_charset())


def audit_charset(charset: Sequence[str]) -> tuple[list[str], dict[str, Any]]:
    """Assert the 260-class contract of the pinned recogniser before trusting targets."""
    report = {
        "classes": len(charset),
        "unique": len(set(charset)),
        "blank_at_zero": bool(charset) and charset[0] == BLANK_SENTINEL,
        "blank_count": list(charset).count(BLANK_SENTINEL),
        "space_index": list(charset).index(" ") if " " in charset else None,
        "unknown_sentinels": sorted(UNKNOWN_SENTINELS.intersection(charset)),
        "one_to_one_nonblank": len(charset_index(charset)) == max(0, len(charset) - 1),
        "sha256": sha256_text(json.dumps(list(charset))),
    }
    faults: list[str] = []
    if report["classes"] != 260:
        faults.append(f"build_charset has {report['classes']} entries, expected 260")
    if report["unique"] != report["classes"]:
        faults.append("build_charset has duplicate entries")
    if not report["blank_at_zero"] or report["blank_count"] != 1:
        faults.append("blank sentinel is not a unique entry at index 0")
    if report["unknown_sentinels"]:
        faults.append(f"unexpected unknown sentinel(s) {report['unknown_sentinels']}")
    if not report["one_to_one_nonblank"]:
        faults.append("charset is not one-to-one on non-blank characters")
    return faults, report


def classify_removal(char: str) -> str:
    """Why a character the model cannot emit disappeared, mechanically."""
    if char in " \t\r\n":
        return "whitespace_or_strip"
    category = unicodedata.category(char)
    if category in {"Mn", "Me"}:
        return "diacritic_mark"
    if category in {"Cc", "Cf", "Cs", "Co", "Zl", "Zp"}:
        return "control_or_format"
    return "letter_or_punctuation"


def audit_target(item: str, raw: str, index: Mapping[str, int]) -> dict[str, Any]:
    """Raw, stripped, EVAL and model-target lengths plus per-codepoint OOV counts."""
    stripped = raw.strip()
    target = model_target(raw, index)
    removed = Counter(char for char in stripped if char not in index)
    return {
        "id": item,
        "raw_length": len(raw),
        "stripped_length": len(stripped),
        "eval_length": len(normalize_eval(raw)),
        "model_target_length": len(target),
        "strip_removed": len(raw) - len(stripped),
        "filter_removed": len(stripped) - len(target),
        "oov": {codepoint(char): count for char, count in sorted(removed.items())},
        "oov_reasons": dict(sorted(Counter(classify_removal(char)
                                           for char in removed.elements()).items())),
    }


def aggregate(lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts and sorted affected IDs for one group of targets."""
    oov: Counter[str] = Counter()
    oov_ids: dict[str, list[str]] = {}
    for line in lines:
        for char, count in line["oov"].items():
            oov[char] += count
            oov_ids.setdefault(char, []).append(line["id"])
    total_stripped = sum(line["stripped_length"] for line in lines)
    total_filtered = sum(line["filter_removed"] for line in lines)
    lengths = (("raw", "raw_length"), ("stripped", "stripped_length"),
               ("eval", "eval_length"), ("model_target", "model_target_length"))
    return {
        "rows": len(lines),
        "raw_chars": sum(line["raw_length"] for line in lines),
        "stripped_chars": total_stripped,
        "eval_chars": sum(line["eval_length"] for line in lines),
        "model_target_chars": sum(line["model_target_length"] for line in lines),
        "strip_removed_chars": sum(line["strip_removed"] for line in lines),
        "strip_removed_ids": [line["id"] for line in lines if line["strip_removed"]],
        "filter_removed_chars": total_filtered,
        "filter_removed_ids": sorted(line["id"] for line in lines if line["filter_removed"]),
        "filter_removed_share": (100.0 * total_filtered / total_stripped) if total_stripped else 0.0,
        "oov": {char: {"count": oov[char], "ids": sorted(oov_ids[char])}
                for char in sorted(oov)},
        "oov_total": sum(oov.values()),
        "empty_ids": {key: [line["id"] for line in lines if not line[length]]
                      for key, length in lengths},
        "nonempty_to_empty": sum(
            1 for line in lines
            if line["stripped_length"] and not line["model_target_length"]
        ) > 0,
    }


def train_rows(book_dir: Path, book: str) -> list[tuple[str, str]]:
    """Traceable direct-train pairs of one book: <book>/<txt-filename> -> raw text."""
    if not book_dir.is_dir():
        return []
    return [(f"{book}/{txt.name}", txt.read_text(encoding="utf-8"))
            for txt in sorted(book_dir.glob("*.txt"))]


def train_roots(card: RunCard) -> dict[str, Path]:
    """Book -> root mapping; the three jugaad books and fasana live in different roots."""
    raw = card.document.get("train_roots")
    if not isinstance(raw, Mapping):
        raise RunCardError(f"{card.path}: train_roots must map each train book to its root")
    missing = [book for book in TRAIN_BOOKS if not isinstance(raw.get(book), str)
               or not str(raw.get(book)).strip()]
    if missing:
        raise RunCardError(f"{card.path}: train_roots lacks {missing}")
    extra = sorted(set(raw) - set(TRAIN_BOOKS))
    if extra:
        raise RunCardError(f"{card.path}: train_roots has unknown books {extra}")
    return {book: card.resolve(str(raw[book])) for book in TRAIN_BOOKS}


def run_z4(card: RunCard) -> dict[str, Any]:
    """Raw-target audit under the exact strip-then-filter contract."""
    inputs = verify_inputs(card)
    z1_path = prior_path(card, "z1")
    priors = prior_records(card, {"z1": z1_path})
    z1 = read_json(z1_path)
    charset = build_charset_list()
    faults, charset_report = audit_charset(charset)
    index = charset_index(charset)
    cases = load_cases(card_field(card, "val_jsonl"), card_field(card, "val_eval_jsonl"),
                       {"base": card_field(card, "journal_base_jsonl"),
                        "pro": card_field(card, "journal_pro_jsonl")}, expected_rows(card))
    val_report = aggregate([audit_target(case.uid, case.reference, index) for case in cases])
    roots = train_roots(card)
    books: dict[str, Any] = {}
    for book in TRAIN_BOOKS:
        rows = train_rows(roots[book] / book, book)
        books[book] = {**aggregate([audit_target(item, text, index) for item, text in rows]),
                       "root": str(roots[book]), "root_found": (roots[book] / book).is_dir()}
    coverage = dict(TRAIN_COVERAGE)
    coverage["complete"] = (all(books[book]["root_found"] for book in TRAIN_BOOKS)
                            and sum(books[book]["rows"] for book in TRAIN_BOOKS)
                            == TRAIN_COVERAGE["rows"])
    scopes: dict[str, Mapping[str, Any]] = {"val": val_report, **books}
    for scope, report in scopes.items():
        faults.extend(f"{scope}/{item}: target becomes empty after .strip()"
                      for item in report["empty_ids"]["stripped"])
        faults.extend(f"{scope}/{item}: nonempty stripped target becomes empty after "
                      "the vocabulary filter" for item in report["empty_ids"]["model_target"])
        faults.extend(f"{scope}/{item}: vocabulary filter silently removed one or more "
                      "codepoints from a nonempty stripped target"
                      for item in report["filter_removed_ids"])
    z1_kills = [str(rule) for rule in z1.get("kill_rules_fired") or []]
    killed = bool(faults) or bool(z1_kills)
    reasons: Counter[str] = Counter()
    for report in scopes.values():
        for char, payload in report["oov"].items():
            reasons[classify_removal(chr(int(char.removeprefix("U+"), 16)))] += payload["count"]
    return result_envelope(
        card, "kill" if killed else "pass", comparison_executed=True,
        kill_rules_fired=[*(f"z4_kill: {fault}" for fault in faults), *z1_kills],
        blockers=[], interpretation_allowed=not killed and not z1_kills,
        inputs=inputs, priors=priors,
        data={
            "charset": charset_report,
            "val": val_report,
            "train": books,
            "train_coverage": coverage,
            "removal_reasons": dict(sorted(reasons.items())),
            "filter_contract": "ref = str(text).strip(); target = [index[ch] for ch in ref "
                               "if ch in index]",
            "eval_lengths_are_secondary": True,
            "z1_status": z1.get("status"),
            "recognizer_error_interpretation_allowed": not killed and not z1_kills,
        })

# --------------------------------------------------------------------------
# Z0 - offline reproduction, decoded-pixel salvage, fresh-inference gate
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Reproduction:
    """One arm recomputed offline: pooled EVAL scores, per-book split, block macros."""
    pooled: PairScore
    by_book: dict[str, PairScore]
    block: BlockScore


def reproduction(cases: Sequence[Case], arm: str) -> Reproduction:
    grouped: dict[str, list[Case]] = {}
    for case in cases:
        grouped.setdefault(case.book, []).append(case)
    refs, hyps = references(cases), arms(cases, arm)
    return Reproduction(pooled=score_with_transform(refs, hyps, normalize_eval),
                         by_book={book: score_with_transform(references(rows), arms(rows, arm),
                                                             normalize_eval)
                                  for book, rows in sorted(grouped.items())},
                         block=historical_block_scores(refs, hyps))


def tolerance_for(decimals: int) -> float:
    """Rounded-tier tolerance for a value its producer rounded."""
    return 0.5 * 10.0 ** -decimals + 1e-12


def exact_faults(actual: float, stored: float, label: str,
                  tolerance: float = EXACT_TOLERANCE) -> list[str]:
    if abs(actual - stored) <= tolerance:
        return []
    return [f"{label}: computed {actual!r} != full-precision retained {stored!r}"]


def rounded_faults(actual: float, stored: float, decimals: int, label: str) -> list[str]:
    tolerance = tolerance_for(decimals)
    if abs(actual - stored) <= tolerance:
        return []
    return [f"{label}: computed {actual!r} vs rounded retained {stored!r} (tolerance "
            f"{tolerance!r})"]


def retained_value(container: Any, key: str) -> float | None:
    """A retained numeric field, or None when it was not retained at all."""
    value = container.get(key) if isinstance(container, Mapping) else None
    return None if value is None else float(value)


def reproduction_faults(reproductions: Mapping[str, Reproduction], pro_report: Mapping[str, Any],
                         per_book: Mapping[str, Any], base_owned: Mapping[str, Any],
                         pro_owned: Mapping[str, Any],
                         paired: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(kills, not_retained): exact tier, rounded owned-eval tier and protocol mean delta.

    Historical nesting is fixed: pro-print.json holds base/pro exact micro fields,
    eval.base/eval.pro owned-eval summaries and paired_bootstrap; base.json is the
    base arm's owned summary. There is no top-level mean_delta_points or owned base/pro.
    """
    kills: list[str] = []
    absent: list[str] = []
    owned_by_arm = {"base": base_owned, "pro": pro_owned}
    report = pro_report if isinstance(pro_report, Mapping) else {}
    for arm, rebuilt in reproductions.items():
        exact_arm = report.get(arm)
        for name in PRO_MICRO_FIELDS:
            value = retained_value(exact_arm, name)
            if value is None:
                absent.append(f"pro-print.json:{arm}.{name}")
                continue
            kills.extend(exact_faults(getattr(rebuilt.pooled, name), value, f"{arm}.{name}"))
        for book, score in rebuilt.by_book.items():
            entry = per_book.get(book) if isinstance(per_book, Mapping) else None
            value = retained_value(entry, f"{arm}_micro_cer")
            if value is None:
                absent.append(f"per-book-validation.json:{book}.{arm}_micro_cer")
                continue
            kills.extend(exact_faults(score.micro_cer, value,
                                      f"local_regeneration:{arm}.{book}.micro_cer"))
        estimates = {"macro_cer": 100.0 * rebuilt.block.cer,
                      "macro_wer": 100.0 * rebuilt.block.wer,
                      "len_ratio": rebuilt.block.len_ratio}
        arm_owned = owned_by_arm[arm]
        for name, decimals in OWNED_EVAL_FIELDS:
            value = retained_value(arm_owned, name)
            if value is None:
                absent.append(f"owned-eval:{arm}.{name}")
                continue
            kills.extend(rounded_faults(estimates[name], value, decimals,
                                        f"owned_eval:{arm}.{name}"))
    delta = (reproductions["pro"].pooled.mean_line_cer
             - reproductions["base"].pooled.mean_line_cer)
    for name, decimals in PAIRED_DELTA_FIELDS:
        value = retained_value(paired, name)
        if value is None:
            absent.append(f"paired_bootstrap:{name}")
            continue
        kills.extend(rounded_faults(delta, value, decimals, f"protocol_mean_line_delta:{name}"))
    return kills, absent


def split_relpath(image: str) -> str:
    """Map /tmp/qalam-alto/<book>/<stem>.png -> <book>/<stem>.png."""
    parts = [part for part in image.replace(chr(92), "/").split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"cannot locate {image!r} below its book folder")
    return f"{parts[-2]}/{parts[-1]}"


def comparator_root(anchor: Path, book: str) -> Path:
    """Exactly one comparator root per book (book 'vqait_e_hind_1864' -> alto-ref-vqait)."""
    name = "alto-ref-vqait" if book == VQAIT_BOOK else "alto-ref"
    return anchor / "data" / name


def comparator_path(anchor: Path, relative: str) -> Path:
    """The single book-determined retained comparator of a relative line path."""
    parts = Path(relative).parts
    return comparator_root(anchor, parts[0] if parts else "") / relative


def decoded_pixels(path: Path) -> tuple[tuple[int, int], Any]:
    """Grayscale decode; PNG encoding bytes never decide reproduction."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as handle:
        grey = handle.convert("L")
        size = (grey.width, grey.height)
        pixels = np.asarray(grey).copy()
    return size, pixels


def compare_raster(regenerated: Path, retained: Path) -> tuple[str, str]:
    """Per-UID disposition: shape plus numpy.array_equal over decoded grayscale pixels."""
    if not regenerated.is_file():
        return "missing_regenerated", "no regenerated ALTO raster at its mapped path"
    if not retained.is_file():
        return "missing_comparator", f"absent below {retained.parent.parent.name}"
    try:
        source_size, source_pixels = decoded_pixels(regenerated)
        kept_size, kept_pixels = decoded_pixels(retained)
    except OSError as exc:
        return "ambiguous", f"undecodable raster: {exc}"
    if source_size != kept_size or source_pixels.shape != kept_pixels.shape:
        return "pixel_different", f"shape {source_size} != {kept_size}"
    import numpy as np

    if not np.array_equal(source_pixels, kept_pixels):
        differing = int(np.count_nonzero(source_pixels != kept_pixels))
        return "pixel_different", f"{differing} differing pixels"
    return "pixel_equal", "identical decoded grayscale array and shape"


def conversion_settings(card: RunCard) -> dict[str, Any]:
    """The pinned alto_lines.py config; the runner never executes the converter."""
    raw = card.document.get("conversion")
    if not isinstance(raw, Mapping):
        raise RunCardError(f"{card.path}: conversion must pin repo_root/out and the two limits")
    settings: dict[str, Any] = {}
    for key in ("repo_root", "out"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise RunCardError(f"{card.path}: conversion.{key} must be a non-empty path")
        settings[key] = card.resolve(value)
    for key, expected in CONVERSION_SETTINGS.items():
        value = raw.get(key)
        if isinstance(value, bool) or value != expected:
            raise RunCardError(f"{card.path}: conversion.{key}={value!r}, expected {expected}")
        settings[key] = value
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        raise RunCardError(f"{card.path}: conversion.command must be a present non-empty "
                           "string")
    settings["command"] = command
    return settings


def conversion_faults(settings: Mapping[str, Any], summary: Mapping[str, Any],
                      regenerated_root: Path) -> list[str]:
    """Validate the pinned config and the raw converter's real summary counters."""
    faults: list[str] = []
    if settings["out"].resolve() != regenerated_root.expanduser().resolve():
        faults.append(f"conversion.out={settings['out']} differs from the regenerated root "
                      f"{regenerated_root}")
    for key, expected in CONVERSION_SUMMARY.items():
        if summary.get(key) != expected:
            faults.append(f"summary {key}={summary.get(key)!r}, expected {expected}")
    written = summary.get("lines_written")
    if isinstance(written, bool) or not isinstance(written, int) or written <= 0:
        faults.append(f"summary lines_written={written!r}, expected a positive integer")
    return faults


def eval_length_tails(cases: Sequence[Case], arm: str) -> dict[str, int]:
    """Per-line EVAL length-ratio tails, distinct from the JIWER block len_ratio."""
    from qalam_ocr.metrics import length_ratio
    from qalam_ocr.normalization import EVAL

    counts = {"under_0_5": 0, "over_1_5": 0}
    for case in cases:
        ratio = length_ratio(case.reference, getattr(case, arm), EVAL)
        if ratio < SIZE_FLOOR:
            counts["under_0_5"] += 1
        elif ratio > SIZE_CEILING:
            counts["over_1_5"] += 1
    return counts


def arm_summary(rebuilt: Reproduction, cases: Sequence[Case], arm: str) -> dict[str, Any]:
    """Corpus micro CER/WER, equal-book macro, size bands and empty-output rate."""
    hyps = arms(cases, arm)
    return {"micro_cer": rebuilt.pooled.micro_cer, "micro_wer": rebuilt.pooled.micro_wer,
            "mean_line_cer": rebuilt.pooled.mean_line_cer,
            "equal_book_macro_micro_cer": (sum(score.micro_cer for score in rebuilt.by_book.
                                               values()) / len(rebuilt.by_book))
            if rebuilt.by_book else 0.0,
            "block_macro_cer": 100.0 * rebuilt.block.cer,
            "block_macro_wer": 100.0 * rebuilt.block.wer,
            "block_len_ratio": rebuilt.block.len_ratio,
            "eval_length_ratio_tails": eval_length_tails(cases, arm),
            "length_ratio_note": "per-line metrics.length_ratio(..., EVAL); not the JIWER "
                                 "block len_ratio",
            "empty_output_rate": (100.0 * sum(1 for hyp in hyps if not hyp) / len(hyps))
            if hyps else 0.0}

def raster_audit(cases: Sequence[Case], regenerated_root: Path, anchor: Path,
                 ) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Per-UID disposition of each val line against its one retained comparator."""
    dispositions: dict[str, dict[str, str]] = {key: {} for key in DISPOSITIONS}
    errors: list[str] = []
    for case in cases:
        try:
            relative = split_relpath(case.image)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        regenerated = regenerated_root / relative
        retained = comparator_path(anchor, relative)
        disposition, detail = compare_raster(regenerated, retained)
        transcribed = regenerated.with_suffix(".txt")
        if (disposition == "pixel_equal" and transcribed.is_file()
                and transcribed.read_text(encoding="utf-8").strip() != case.reference.strip()):
            disposition = "text_mismatch"
            detail = "decoded pixels match but the regenerated ALTO text differs"
        dispositions[disposition][case.uid] = f"{relative}: {detail}"
    return dispositions, errors


def run_z0(card: RunCard, regenerated_root: Path, conversion_summary: Path) -> dict[str, Any]:
    """Offline journal reproduction plus the pixel salvage audit; conversion stays external."""
    inputs = verify_inputs(card)
    z4_path = prior_path(card, "z4")
    priors = prior_records(card, {"z4": z4_path})
    z4 = read_json(z4_path)
    settings = conversion_settings(card)
    conversion_data: dict[str, Any] = {
        "summary_path": str(conversion_summary.resolve()),
        "runner_executes_conversion": False,
        "settings": {key: (str(value) if isinstance(value, Path) else value)
                     for key, value in settings.items()}}
    data: dict[str, Any] = {}
    try:
        conversion = read_json(conversion_summary)
        if not isinstance(conversion, Mapping):
            raise ValueError(f"{conversion_summary}: conversion summary must be a JSON object")
        digest = sha256_file(conversion_summary)
    except (OSError, ValueError) as exc:
        blocker = f"conversion summary unusable: {exc}"
        data["conversion"] = {**conversion_data, "summary": None,
                              "summary_sha256": None, "error": blocker}
        data["offline_integrity"] = {
            "status": "not_executed",
            "journal_integrity": "not_evaluated",
            "kill_rules_fired": [],
            "reason": blocker}
        return result_envelope(card, "blocked", comparison_executed=False,
                               blockers=[blocker], interpretation_allowed=False,
                               inputs=inputs, priors=priors, data=data)
    data["conversion"] = {**conversion_data, "summary": dict(conversion),
                          "summary_sha256": digest}
    faults = ["conversion: " + fault for fault in
              conversion_faults(settings, conversion, regenerated_root)]
    offline_faults: list[str] = []
    try:
        cases = load_cases(card_field(card, "val_jsonl"), card_field(card, "val_eval_jsonl"),
                           {"base": card_field(card, "journal_base_jsonl"),
                            "pro": card_field(card, "journal_pro_jsonl")}, expected_rows(card))
    except (OSError, ValueError) as exc:
        offline_faults.append(f"journal integrity: {exc}")
        data["offline_integrity"] = {"status": "kill",
                                     "kill_rules_fired": [f"z0_kill: {offline_faults[0]}"]}
        return result_envelope(card, "kill", comparison_executed=False,
                                kill_rules_fired=[f"z0_kill: {offline_faults[0]}", *faults],
                                interpretation_allowed=False, inputs=inputs, priors=priors,
                                data=data)
    pro_report = read_json(card_field(card, "pro_print_json"))
    per_book = read_json(card_field(card, "per_book_validation_json"))
    base_owned = read_json(card_field(card, "owned_eval_json"))
    if not isinstance(pro_report, Mapping):
        raise ValueError(f"{card_field(card, 'pro_print_json')}: must be a JSON object")
    eval_report = pro_report.get("eval")
    pro_owned = eval_report.get("pro") if isinstance(eval_report, Mapping) else None
    paired = pro_report.get("paired_bootstrap")
    built = {arm: reproduction(cases, arm) for arm in ("base", "pro")}
    kills, absent = reproduction_faults(built, pro_report, per_book, base_owned, pro_owned,
                                        paired if isinstance(paired, Mapping) else None)
    offline_faults.extend(kills)
    faults.extend(kills)
    data["offline_reproduction"] = {
        "historical_nesting": {
            "base_owned": "base.json (owned_eval_json)",
            "pro_owned": "pro-print.json.eval.pro",
            "paired": "pro-print.json.paired_bootstrap",
            "exact_arms": "pro-print.json.base and .pro"},
        "tiers": {"exact": {"tolerance": EXACT_TOLERANCE,
                            "fields": [f"pro-print.json:{arm}.{name}" for arm in ("base", "pro")
                                       for name in PRO_MICRO_FIELDS]
                            + ["per-book-validation.json:*_micro_cer (local_regeneration)"]},
                  "rounded": {"fields": [f"owned-eval:{arm}.{name}@{decimals}" for arm in
                                         ("base", "pro") for name, decimals in OWNED_EVAL_FIELDS]
                              + [f"paired_bootstrap:{name}@{decimals}"
                                 for name, decimals in PAIRED_DELTA_FIELDS]}},
        "not_retained": absent,
        "arms": {arm: {"summary": arm_summary(built[arm], cases, arm),
                       "by_book": {book: pair_to_dict(score)
                                   for book, score in built[arm].by_book.items()}}
                 for arm in ("base", "pro")},
        "protocol_mean_line_delta": (built["pro"].pooled.mean_line_cer
                                     - built["base"].pooled.mean_line_cer),
        "estimand_note": "the protocol per-line mean is not the owned-eval JIWER block macro",
    }
    anchor = default_repo().root
    dispositions, errors = raster_audit(cases, regenerated_root, anchor)
    counts = {key: len(value) for key, value in dispositions.items()}
    total = len(cases)
    faults.extend(f"{uid}: {dispositions['pixel_different'][uid]}"
                  for uid in sorted(dispositions["pixel_different"]))
    faults.extend(f"{uid}: {dispositions['text_mismatch'][uid]}"
                  for uid in sorted(dispositions["text_mismatch"]))
    faults.extend(f"unmapped val path: {error}" for error in errors)
    covered = counts["pixel_equal"] == total and total > 0
    blockers: list[str] = []
    if not covered:
        non_equal = total - counts["pixel_equal"]
        blockers.append(f"coverage incomplete: {non_equal} of {total} lines are not "
                        f"pixel_equal ({counts['missing_regenerated']} regenerated, "
                        f"{counts['missing_comparator']} comparator, "
                        f"{counts['text_mismatch']} text, {counts['ambiguous']} ambiguous)")
    blockers.append("original device/batch/code/config cannot be frozen; the driver batch "
                    "default is unproven, and any fresh inference is outside EV-002")
    z4_kills = [str(rule) for rule in z4.get("kill_rules_fired") or []]
    blockers.extend(f"Z4 fired {rule}" for rule in z4_kills)
    data["offline_integrity"] = {
        "status": "kill" if offline_faults else "pass",
        "kill_rules_fired": [f"z0_kill: {fault}" for fault in offline_faults]}
    data["pixels"] = {
        "counts": counts,
        "dispositions_are_disjoint": sum(counts.values()) == total,
        "per_uid": {key: sorted(value) for key, value in dispositions.items()},
        "details": {uid: detail for key in DISPOSITIONS
                    for uid, detail in sorted(dispositions[key].items())},
        "comparator_roots": dict(COMPARATOR_ROOTS),
        "regenerated_root": str(regenerated_root.resolve()),
        "mapping": "/tmp/qalam-alto/<book>/<stem>.png -> <regenerated-root>/<book>/<stem>.png",
    }
    data["fresh_inference_gate"] = {
        "status": "pass" if covered else "blocked", "executed": False,
        "regenerated_lines": total - counts["missing_regenerated"],
        "comparator_lines": total - counts["missing_comparator"],
        "equal_pixel_lines": counts["pixel_equal"],
        "different_pixel_lines": counts["pixel_different"],
        "text_mismatch_lines": counts["text_mismatch"],
        "ambiguous_lines": counts["ambiguous"],
        "authorization": "any fresh inference is outside EV-002 and needs separate explicit "
                         "owner authorization plus a new pre-registered run card",
    }
    data["z4"] = {"status": z4.get("status"), "kill_rules_fired": z4_kills}
    status = "kill" if faults else ("blocked" if blockers else "pass")
    return result_envelope(card, status, comparison_executed=True,
                            kill_rules_fired=[f"z0_kill: {fault}" for fault in faults],
                            blockers=blockers, interpretation_allowed=not faults,
                            inputs=inputs, priors=priors, data=data)


# --------------------------------------------------------------------------
# Z2 - greedy / beam-1 token parity on 182-class old arrays, early stop
# --------------------------------------------------------------------------

LOGIT_SUFFIX = "logits_"
# The pre-registered contract compared here; a mismatch is an implementation kill,
# never a CER, tuning or wider-beam result.
Z2_PARITY_CONTRACT = ("raw decode_greedy argmax versus beam-1 candidate/prefix "
                      "implementation contract")


def collapse_greedy(path: Sequence[int]) -> list[int]:
    """decode_greedy's rule: collapse repeats, then drop blank (class 0)."""
    out: list[int] = []
    previous = -1
    for token in path:
        if int(token) != previous and int(token) != 0:
            out.append(int(token))
        previous = int(token)
    return out


def greedy_token_ids(array: Any) -> list[int]:
    """Token IDs decode_greedy returns; the charset is irrelevant to ID identity."""
    import torch

    from qalam_ocr.engine.hrnet_ctc import build_charset, decode_greedy

    labels = [f"{index}," if index else "" for index in range(len(build_charset()))]
    logits = torch.tensor(array, dtype=torch.float32).unsqueeze(0)
    text = decode_greedy(logits, labels)[0]
    return [int(part) for part in text.split(",") if part]


def beam_token_ids(array: Any) -> list[int]:
    """prefix_beam_search(blank=0, lm=None, beam=1) returns token IDs, not text."""
    from qalam_ocr.ctc_beam import prefix_beam_search

    prefix, _ = prefix_beam_search(array, blank=0, lm=None, beam=1, chars=None)
    return [int(token) for token in prefix]


def parity_probe(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """Compare each array, halting at the first token-ID mismatch (early stop)."""
    def number(key: str) -> int:
        tail = key.rsplit("_", 1)[-1]
        return int(tail) if tail.isdigit() else 0

    processed = 0
    mismatches: list[dict[str, Any]] = []
    for key in sorted(arrays, key=number):
        beam_ids, greedy_ids = beam_token_ids(arrays[key]), greedy_token_ids(arrays[key])
        if beam_ids != greedy_ids:
            first = next((position for position, (left, right) in enumerate(
                          zip(beam_ids, greedy_ids, strict=False)) if left != right),
                         min(len(beam_ids), len(greedy_ids)))
            mismatches.append({"index": processed, "key": key, "beam_ids": beam_ids,
                               "greedy_ids": greedy_ids, "first_difference": first})
            break
        processed += 1
    return {"rule": "halt on the first token-ID mismatch", "rows_available": len(arrays),
            "processed": processed, "mismatches": mismatches, "halted_early": bool(mismatches)}


def logit_schema(npz_path: Path, index_path: Path, primary: Path,
                 ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Validate the old mechanism-only arrays; they are never a CER source."""
    import numpy as np

    problems: list[str] = []
    for path in (npz_path, index_path):
        try:
            path.resolve().relative_to(primary.resolve())
        except ValueError:
            continue
        problems.append(f"{path.name} lives in the val-select corpus; these arrays are neither "
                        "Print Pro logits nor a non-val-select repeat, so no claim follows")
    meta = read_json(index_path)
    if not isinstance(meta, list):
        problems.append("index.json is not a list")
        meta = []
    for position, row in enumerate(meta):
        if not isinstance(row, Mapping):
            problems.append(f"index[{position}] is not an object")
            continue
        if row.get("i") != position:
            problems.append(f"index[{position}].i is not the unique integer {position}")
        for key in ("split", "text", "greedy"):
            if not isinstance(row.get(key), str):
                problems.append(f"index[{position}].{key} is not a string")
    with np.load(npz_path, allow_pickle=False) as payload:
        keys = sorted(payload.files)
        arrays = {key: payload[key] for key in keys}
    shapes: dict[str, Any] = {}
    for key, array in arrays.items():
        shapes[key] = {"key": key, "dtype": str(array.dtype), "shape": list(array.shape),
                       "finite": bool(np.isfinite(array).all()), "ndim": int(array.ndim)}
        if array.ndim != 2:
            problems.append(f"{key}: array is not 2-D")
        if not np.isfinite(array).all():
            problems.append(f"{key}: array holds non-finite values")
    classes = {int(array.shape[-1]) for array in arrays.values() if array.ndim == 2}
    if len(classes) > 1:
        problems.append(f"inconsistent class counts {sorted(classes)}")
    logit_keys = [key for key in keys if key.startswith(LOGIT_SUFFIX)]
    numeric: list[tuple[int, str]] = []
    for key in logit_keys:
        suffix = key.removeprefix(LOGIT_SUFFIX)
        if not suffix.isdigit():
            problems.append(f"{key}: logit key suffix is not an integer")
            continue
        numeric.append((int(suffix), key))
    selected = [key for _, key in sorted(numeric)]
    expected = [f"{LOGIT_SUFFIX}{position}" for position in range(len(meta))]
    if selected != expected:
        problems.append("logits_<i> keys do not correspond one-to-one with the index rows")
    report = {"keys": keys, "selected": selected, "arrays": shapes,
              "index_rows": len(meta), "class_count": sorted(classes),
              "array_ids": [number for number, _ in sorted(numeric)],
              "selection_order": "numeric logits_<i> suffix, never lexicographic",
              "charset_binding": "unknown: the old arrays are 182-class, not the pinned 260",
              "old_array_classes": 182, "charset_classes": 260,
              "is_print_pro_logits": False, "is_val_select": False}
    return arrays, report, problems


def z0_offline_integrity_kills(z0: Mapping[str, Any]) -> list[str]:
    """Z0 kills that must stop Z2/Z5; fresh-pixel/config blockers do not.

    A result without the structured offline-integrity field is treated conservatively:
    any Z0 kill stops journal/decode work. Pixel-only kills explicitly recorded with an
    empty offline list do not.
    """
    data = z0.get("data")
    offline = data.get("offline_integrity") if isinstance(data, Mapping) else None
    if isinstance(offline, Mapping):
        return [str(rule) for rule in offline.get("kill_rules_fired") or []]
    if z0.get("status") == "kill":
        return [str(rule) for rule in z0.get("kill_rules_fired") or []]
    return []


def run_z2(card: RunCard) -> dict[str, Any]:
    """Beam-1/greedy token-ID parity, or a blocker where no eligible array exists."""
    inputs = verify_inputs(card)
    z0_path = prior_path(card, "z0")
    priors = prior_records(card, {"z0": z0_path})
    z0 = read_json(z0_path)
    offline = z0_offline_integrity_kills(z0)
    data: dict[str, Any] = {
        "decoders": "greedy = decode_greedy ID collapse; beam-1 = prefix_beam_search"
                     "(blank=0, lm=None, beam=1, chars=None) prefix",
        "parity_contract": Z2_PARITY_CONTRACT,
        "non_parity_label": "a mismatch is the pre-registered raw decode_greedy argmax "
                            "versus beam-1 candidate/prefix implementation kill; it is "
                            "not a CER, tuning or wider-beam finding",
        "chars_argument": "never passed the 260-class build_charset to 182-class arrays",
        "wider_beam_or_lm_executed": False, "cer_or_tuning": False,
        "z0": {"status": z0.get("status"), "offline_integrity_kills": offline},
        "print_pro_z2": "blocked: the old arrays are not Print Pro logits and not val-select",
    }
    if offline:
        return result_envelope(card, "blocked", comparison_executed=False,
                                blockers=[f"Z0 offline integrity: {rule}" for rule in offline],
                                inputs=inputs, priors=priors, data=data)
    npz, index = card_field(card, "logits_npz"), card_field(card, "logits_index_json")
    arrays, report, problems = logit_schema(npz, index, primary_root(card))
    data["logits"] = report
    if problems:
        return result_envelope(card, "blocked", comparison_executed=False,
                                blockers=[f"old logit schema invalid: {problem}"
                                          for problem in problems],
                                inputs=inputs, priors=priors, data=data)
    data["early_stop"] = parity_probe({key: arrays[key] for key in report["selected"]})
    kills = (["z2_kill: beam-1 and greedy token IDs differ on the old arrays"]
             if data["early_stop"]["mismatches"] else [])
    return result_envelope(
        card, "kill" if kills else "blocked", comparison_executed=True,
        kill_rules_fired=kills, interpretation_allowed=not kills,
        blockers=["Print Pro greedy/beam parity needs a declared Print Pro logit capture; "
                  "no wider-beam, LM or CER claim is made here"],
        inputs=inputs, priors=priors, data=data)


# --------------------------------------------------------------------------
# Z3 - geometry and serving parity on deterministic synthetic fixtures
# --------------------------------------------------------------------------

def checkered(width: int, height: int, block: int = 5) -> Any:
    """Asymmetric corner/edge pattern: a flip or a pad move changes its layout."""
    from PIL import Image

    image = Image.new("L", (width, height), 255)
    pixels = image.load()
    if pixels is None:
        raise ValueError("cannot draw the fixture")
    for y in range(height):
        for x in range(width):
            corner = (x < block or x >= width - block) and (y < block or y >= height - block)
            band = (y // block) % 2 == 0 and x % (block * 2) < block
            pixels[x, y] = 0 if corner or band else 255
    return image


def directional_edge(width: int, height: int) -> Any:
    """Left half black, right half white: horizontal flip and pad are unambiguous."""
    from PIL import Image

    image = Image.new("L", (width, height), 255)
    pixels = image.load()
    if pixels is None:
        raise ValueError("cannot draw the fixture")
    for y in range(height):
        for x in range(width // 2):
            pixels[x, y] = 0
    return image


def fixtures() -> list[tuple[str, Any]]:
    return [("narrow", checkered(120, 24)), ("under_32_height", checkered(90, 17)),
            ("asymmetric_corners", checkered(200, 40)), ("wide", checkered(2600, 20)),
            ("directional", directional_edge(300, 32))]


def tensor_report(tensor: Any) -> dict[str, Any]:
    width = int(tensor.shape[-1])
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "sha256": sha256_bytes(tensor.numpy().tobytes()),
        "temporal_width_ceil_div_4": -(-width // 4),
    }


def vertical_band(tensor: Any) -> list[int]:
    """Rows of white above and below the content."""
    height = int(tensor.shape[1])
    rows = tensor[0].min(dim=-1).values
    content = [index for index in range(height) if float(rows[index]) < 1.0]
    return [int(content[0]), int(height - 1 - content[-1])] if content else [height, 0]


def dark_fraction(pixels: Any) -> float:
    import numpy as np

    values = np.asarray(pixels, dtype=np.float64)
    return float((values < 0.5).mean()) if values.size else 0.0


def flip_evidence(image: Any, content: Any) -> dict[str, Any]:
    """Is the content the mirrored line? The corner fixture is exactly flip-symmetric."""
    import numpy as np
    from PIL import Image

    values = content[0].numpy()
    grey = image.convert("L")
    width = int(values.shape[-1])
    resized = np.asarray(grey.resize((width, FIXTURE_HEIGHT)), dtype=np.float64) / 255.0
    mirrored = np.asarray(grey.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize(
        (width, FIXTURE_HEIGHT)), dtype=np.float64) / 255.0
    evidence: dict[str, Any] = {
        "tensor_mean_dark": dark_fraction(values),
        "original_mean_dark": dark_fraction(resized),
        "mirrored_mean_dark": dark_fraction(mirrored),
        "symmetric_fixture": dark_fraction(resized) == dark_fraction(mirrored),
    }
    evidence["flipped"] = abs(evidence["tensor_mean_dark"]
                              - evidence["mirrored_mean_dark"]) < 0.02
    return evidence


def geometry_paths(repo: Repo | None = None) -> dict[str, Callable[..., Any]]:
    """The four unchanged preprocessing entry points under test."""
    repo = repo or default_repo()
    return {"owned_pretrain.preprocess": repo.owned_pretrain().preprocess,
            "owned_finetune.fit_preprocess": repo.owned_finetune().fit_preprocess,
            "owned_eval.fit_line": repo.owned_eval().fit_line,
            "predict.prepare_line": repo.predict().prepare_line}


def geometry_report(image: Any, repo: Repo | None = None,
                    paths: Mapping[str, Callable[..., Any]] | None = None,
                    ) -> tuple[dict[str, Any], list[str]]:
    """One fixture through the train, fit, historical-eval and serving paths."""
    repo = repo or default_repo()
    calls = paths or geometry_paths(repo)
    input_width, input_height = image.size
    true_width = max(1, round(FIXTURE_HEIGHT * input_width / input_height))
    wide = true_width > SERVING_WIDTH
    content_width = true_width
    expected_shape = [1, FIXTURE_HEIGHT, SERVING_WIDTH]
    tensors: dict[str, Any] = {
        "owned_pretrain.preprocess": calls["owned_pretrain.preprocess"](image, SERVING_WIDTH),
    }
    tensors["owned_finetune.fit_preprocess"], fitted = calls["owned_finetune.fit_preprocess"](
        image, SERVING_WIDTH)
    tensors["owned_eval.fit_line"] = calls["owned_eval.fit_line"](image, SERVING_WIDTH)
    tensors["predict.prepare_line"] = calls["predict.prepare_line"](image, SERVING_WIDTH)
    report: dict[str, Any] = {
        "fixture": [input_width, input_height], "wide": wide,
        "true_width_at_32": true_width,
        "wide_line_fitted": bool(fitted),
        "expected_model_input_shape": expected_shape,
        "serving": {"requested_width": SERVING_WIDTH,
                    "resolved_width": repo.predict().round_up_width(SERVING_WIDTH),
                    "is_multiple_of_32": SERVING_WIDTH % PAD_MULTIPLE == 0,
                    "temporal_width_ceil_div_4": -(-SERVING_WIDTH // 4)},
        "paths": {},
    }
    for name, tensor in tensors.items():
        if tensor is None:
            report["paths"][name] = {"disposition": GEOMETRY_SKIP, "reason": "wider than 800"}
            continue
        tensor_width = int(tensor.shape[-1])
        report["paths"][name] = {
            "disposition": GEOMETRY_TENSOR,
            "leading_pad": 0,
            "trailing_pad": max(0, tensor_width - content_width),
            "vertical_band": vertical_band(tensor),
            **tensor_report(tensor),
        }
    content = tensors["predict.prepare_line"]
    if content is not None:
        visible = min(int(content.shape[-1]), content_width)
        content = content[:, :, :visible]
    report["flip"] = (flip_evidence(image, content) if content is not None else
                      {"flipped": False, "reason": "serving path dropped the line"})
    report["content_shape"] = list(content.shape) if content is not None else None
    label = f"{input_width}x{input_height}"
    return report, geometry_faults(tensors, report, label)


def geometry_faults(tensors: Mapping[str, Any], report: Mapping[str, Any],
                    label: str) -> list[str]:
    """Turn the recordings into kill reasons (never a reason to change geometry)."""
    faults: list[str] = []
    paths = report["paths"]
    if report["wide"]:
        if paths["owned_pretrain.preprocess"]["disposition"] != GEOMETRY_SKIP:
            faults.append(f"{label}: wide line is not skipped by owned_pretrain.preprocess")
        for name in ("owned_finetune.fit_preprocess", "owned_eval.fit_line",
                     "predict.prepare_line"):
            if paths[name]["disposition"] != GEOMETRY_TENSOR:
                faults.append(f"{label}: {name} silently excluded a wide line")
        if paths["owned_finetune.fit_preprocess"]["vertical_band"] != paths[
                "predict.prepare_line"]["vertical_band"]:
            faults.append(f"{label}: wide train-versus-serving vertical padding differs "
                          f"({paths['owned_finetune.fit_preprocess']['vertical_band']} vs "
                          f"{paths['predict.prepare_line']['vertical_band']})")
    else:
        names = ("owned_pretrain.preprocess", "owned_finetune.fit_preprocess",
                 "owned_eval.fit_line", "predict.prepare_line")
        if len({paths[name]["sha256"] for name in names}) > 1:
            faults.append(f"{label}: narrow train/eval/serving tensors differ")
        if paths["predict.prepare_line"]["trailing_pad"] <= 0:
            faults.append(f"{label}: serving left no trailing white padding")
    if not report["flip"]["flipped"]:
        faults.append(f"{label}: tensors are not the horizontally mirrored line")
    expected = report["expected_model_input_shape"]
    for name, entry in paths.items():
        if entry["disposition"] != GEOMETRY_TENSOR:
            continue
        if entry["shape"] != expected:
            faults.append(f"{label}: {name} tensor shape {entry['shape']} != {expected}")
        if entry["shape"][-1] % PAD_MULTIPLE:
            faults.append(f"{label}: {name} width {entry['shape'][-1]} is not a multiple of 32")
    return faults


def run_z3(card: RunCard) -> dict[str, Any]:
    """Synthetic geometry/serving parity; never a retained or quarantined image."""
    inputs = verify_inputs(card)
    z0_path = prior_path(card, "z0")
    priors = prior_records(card, {"z0": z0_path})
    upstream = blocking(prior_signals(read_json(z0_path), "z0"))
    reports: dict[str, Any] = {}
    faults: list[str] = []
    for name, image in fixtures():
        reports[name], found = geometry_report(image)
        faults.extend(found)
    kills = [f"z3_kill: {fault}" for fault in faults]
    blockers = [f"full val-select geometry stays blocked while Z0 reports: {signal}"
                for signal in upstream] + ["no geometry adoption or CER claim follows from "
                                           "this run"]
    return result_envelope(card, "kill" if kills else "blocked", comparison_executed=True,
                            kill_rules_fired=kills, blockers=blockers,
                            interpretation_allowed=not kills, inputs=inputs, priors=priors,
                            data={"fixtures": "deterministic synthetic PIL only",
                                  "cases": reports, "z0_blockers": upstream})



# --------------------------------------------------------------------------
# Z5 - deterministic Levenshtein S/D/I decomposition and the oracle gate
# --------------------------------------------------------------------------

def edit_operations(reference: str, hypothesis: str) -> dict[str, int]:
    """Full Levenshtein DP with a deterministic backtrace and its three invariants.

    At i == 0 only insertion is possible and at j == 0 only deletion; otherwise a
    diagonal cell (match or substitution) is taken first, then the cell above
    (deletion), then the cell to the left (insertion).
    """
    import numpy as np

    from qalam_ocr.metrics import edit_distance

    ref, hyp = list(reference), list(hypothesis)
    rows, cols = len(ref), len(hyp)
    matrix = np.zeros((rows + 1, cols + 1), dtype=np.int64)
    matrix[:, 0] = np.arange(rows + 1)
    matrix[0, :] = np.arange(cols + 1)
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            matrix[i, j] = min(int(matrix[i - 1, j]) + 1, int(matrix[i, j - 1]) + 1,
                               int(matrix[i - 1, j - 1]) + cost)
    i, j = rows, cols
    counts = {"matches": 0, "substitutions": 0, "deletions": 0, "insertions": 0}
    while i > 0 or j > 0:
        if i == 0:
            counts["insertions"] += 1
            j -= 1
        elif j == 0:
            counts["deletions"] += 1
            i -= 1
        elif matrix[i, j] == matrix[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            counts["matches" if ref[i - 1] == hyp[j - 1] else "substitutions"] += 1
            i, j = i - 1, j - 1
        elif matrix[i, j] == matrix[i - 1, j] + 1:
            counts["deletions"] += 1
            i -= 1
        else:
            counts["insertions"] += 1
            j -= 1
    counts["distance"] = int(matrix[rows, cols])
    if counts["distance"] != edit_distance(reference, hypothesis):
        raise ValueError("backtrace distance differs from metrics.edit_distance")
    if counts["matches"] + counts["substitutions"] + counts["deletions"] != len(ref):
        raise ValueError("M+S+D != len(reference)")
    if counts["matches"] + counts["substitutions"] + counts["insertions"] != len(hyp):
        raise ValueError("M+S+I != len(hypothesis)")
    return counts


def size_band(length: int, reference_length: int) -> str:
    ratio = length / reference_length if reference_length else math.inf
    return "under" if ratio < SIZE_FLOOR else "over" if ratio > SIZE_CEILING else "inside"


def line_cer(reference: str, hypothesis: str) -> float:
    """100 x edit distance / |reference|, with protocol.score's empty rule."""
    if not reference:
        return 0.0 if not hypothesis else 100.0
    return 100.0 * edit_operations(reference, hypothesis)["distance"] / len(reference)


def decompose(cases: Sequence[Case], arm: str) -> dict[str, Any]:
    """Counts, bands and the worst UIDs for one arm on EVAL-normalized text."""
    totals: Counter[str] = Counter()
    bands: Counter[str] = Counter({"under": 0, "inside": 0, "over": 0})
    by_book: dict[str, Counter[str]] = {}
    worst: list[tuple[float, str]] = []
    chars_hyp = empty = 0
    for case in cases:
        reference, hypothesis = normalize_eval(case.reference), normalize_eval(getattr(case, arm))
        operations = edit_operations(reference, hypothesis)
        book = by_book.setdefault(case.book, Counter())
        for name in ("matches", "substitutions", "deletions", "insertions", "distance"):
            totals[name] += operations[name]
            book[name] += operations[name]
        totals["reference_chars"] += len(reference)
        book["reference_chars"] += len(reference)
        chars_hyp += len(hypothesis)
        bands[size_band(len(hypothesis), len(reference))] += 1
        empty += not hypothesis
        worst.append((line_cer(reference, hypothesis), case.uid))
    rows = len(cases)
    return {
        "rows": rows,
        "operations": {name: totals[name] for name in ("substitutions", "deletions",
                                                       "insertions", "matches", "distance")},
        "reference_chars": totals["reference_chars"], "hypothesis_chars": chars_hyp,
        "corpus_length_ratio": (chars_hyp / totals["reference_chars"])
        if totals["reference_chars"] else 0.0,
        "empty_output_rate": (100.0 * empty / rows) if rows else 0.0,
        "size_bands": {"under_0_5": bands["under"], "over_1_5": bands["over"],
                       "inside": bands["inside"]},
        "by_book": {book: {"distance": counts["distance"], "reference_chars": counts[
            "reference_chars"],
            "micro_cer": (100.0 * counts["distance"] / counts["reference_chars"])
            if counts["reference_chars"] else 0.0, "substitutions": counts["substitutions"],
            "deletions": counts["deletions"], "insertions": counts["insertions"]}
            for book, counts in sorted(by_book.items())},
        "worst_uids": [{"uid": uid, "line_cer": cer} for cer, uid in
                       sorted(worst, key=lambda pair: (-pair[0], pair[1]))[:MAX_WORST_UIDS]],
    }


def run_z5(card: RunCard) -> dict[str, Any]:
    """Mechanical S/D/I counts per arm; the human-oracle gate stays blocked."""
    inputs = verify_inputs(card)
    paths = {"z0": prior_path(card, "z0"), "z4": prior_path(card, "z4")}
    priors = prior_records(card, paths)
    z0, z4 = read_json(paths["z0"]), read_json(paths["z4"])
    offline = z0_offline_integrity_kills(z0)
    data: dict[str, Any] = {"segmentation": "journals are single-line outputs, so no "
                            "page-versus-oracle segmentation control exists",
                            "transcripts": "counts and UIDs only",
                            "z0": {"status": z0.get("status"),
                                   "offline_integrity_kills": offline}}
    if offline:
        return result_envelope(card, "blocked", comparison_executed=False,
                                blockers=[f"Z0 offline integrity: {rule}" for rule in offline],
                                inputs=inputs, priors=priors, data=data)
    cases = load_cases(card_field(card, "val_jsonl"), card_field(card, "val_eval_jsonl"),
                       {"base": card_field(card, "journal_base_jsonl"),
                        "pro": card_field(card, "journal_pro_jsonl")}, expected_rows(card))
    for arm in ("base", "pro"):
        data[arm] = decompose(cases, arm)
    z4_kills = [str(rule) for rule in z4.get("kill_rules_fired") or []]
    data["human_oracle"] = {"status": "blocked",
                            "reason": "no genuine human page-line boxes and gold were supplied; "
                                      "ALTO/model boxes are not a human oracle"}
    data["z4"] = {"status": z4.get("status"), "kill_rules_fired": z4_kills}
    return result_envelope(card, "partial", comparison_executed=True,
                            blockers=["human-oracle comparison is blocked, so no recognizer "
                                      "bottleneck or segmentation conclusion is drawn",
                                      *z4_kills],
                            interpretation_allowed=not z4_kills, inputs=inputs, priors=priors,
                            data=data)



def primary_root(card: RunCard) -> Path:
    """The retained primary directory that holds val.jsonl and both journals."""
    return card_field(card, "val_jsonl").parent


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

OPERAND_PRIORS = (("z0_result", "z0"), ("z4_result", "z4"))
OPERAND_FIELDS = (("regenerated_root", "regenerated_root"),
                  ("conversion_summary", "conversion_summary"))
OPERANDS = {"z1": (), "z4": (),
            "z0": ("regenerated_root", "conversion_summary"),
            "z2": ("z0_result",), "z3": ("z0_result",),
            "z5": ("z0_result", "z4_result")}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EV-002 zero-training diagnostics")
    parser.add_argument("test", choices=TEST_ORDER)
    parser.add_argument("--run-card", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regenerated-root", type=Path, default=None)
    parser.add_argument("--conversion-summary", type=Path, default=None)
    parser.add_argument("--z0-result", type=Path, default=None)
    parser.add_argument("--z4-result", type=Path, default=None)
    args = parser.parse_args(argv)
    missing = ["--" + name.replace("_", "-") for name in OPERANDS[args.test]
               if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.test} requires " + ", ".join(missing))
    return args


def check_operands(card: RunCard, args: argparse.Namespace) -> None:
    """Supplied operands must equal the fixed paths the card pre-registers."""
    for operand, prior_id in OPERAND_PRIORS:
        supplied = getattr(args, operand)
        if supplied is not None and supplied.expanduser().resolve() != prior_path(card, prior_id):
            raise RunCardError(f"--{operand.replace('_', '-')} must be the pre-registered "
                               f"prior path {prior_path(card, prior_id)}")
    for operand, key in OPERAND_FIELDS:
        supplied = getattr(args, operand)
        if supplied is not None and supplied.expanduser().resolve() != card_field(card, key):
            raise RunCardError(f"--{operand.replace('_', '-')} differs from the run card "
                               f"setting {key}")


def execute(args: argparse.Namespace) -> dict[str, Any]:
    card = load_run_card(args.run_card.expanduser(), args.test)
    check_operands(card, args)
    check_output(card, args.output)
    faults = command_faults(card, args)
    invariants = invariant_kills(card.invariants)
    handlers: dict[str, Callable[[], dict[str, Any]]] = {
        "z1": lambda: run_z1(card),
        "z4": lambda: run_z4(card),
        "z0": lambda: run_z0(card, args.regenerated_root.expanduser(),
                             args.conversion_summary.expanduser()),
        "z2": lambda: run_z2(card), "z3": lambda: run_z3(card), "z5": lambda: run_z5(card),
    }
    if faults or invariants:
        for fault in faults + invariants:
            print(f"pro_zero_training_diagnostics: run card violation: {fault}",
                  file=sys.stderr)
        raise RunCardError("run card violations: " + "; ".join(faults + invariants))
    payload = handlers[args.test]()
    payload["global_invariants"] = dict(card.invariants)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = execute(args)
        atomic_write_json_new(args.output.expanduser(), payload)
    except PriorChainError as exc:
        print(f"pro_zero_training_diagnostics: prior chain: {exc}", file=sys.stderr)
        return 5
    except InputHashError as exc:
        print(f"pro_zero_training_diagnostics: input hash failure: {exc}", file=sys.stderr)
        return 3
    except FileExistsError as exc:
        print(f"pro_zero_training_diagnostics: {exc}", file=sys.stderr)
        return 4
    except (RunCardError, FileNotFoundError, ValueError, IndexError) as exc:
        print(f"pro_zero_training_diagnostics: {exc}", file=sys.stderr)
        return 2
    print(f"{args.test}: {payload['status']} -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
