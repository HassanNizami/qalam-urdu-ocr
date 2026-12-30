"""Synthetic tests for the CAP-004 print diagnostic capture runner.

Every fixture lives under a temporary directory. Checkpoints are tiny-seeded, full
``hrnet_w32`` 260-class state dictionaries with ``pretrained=False``; no real
checkpoint, cohort, image, ``data/``, or ``logs/`` path is touched.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "qalam_print_diagnostic_capture.py"


def _load_runner():
    specification = importlib.util.spec_from_file_location(
        "qalam_print_diagnostic_capture", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


runner = _load_runner()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha256(path.read_bytes())


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _make_image(path: Path, width: int, height: int, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(width, dtype=np.uint16)
    y = np.arange(height, dtype=np.uint16)[:, None]
    base = ((x[None, :] * 7 + y * 11) % 251).astype(np.uint8)
    if mode == "RGB":
        array = np.stack([base, np.roll(base, 13, axis=1),
                          np.roll(base, 29, axis=1)], axis=-1)
    else:
        array = base
    Image.fromarray(array, mode=mode).save(path)


@pytest.fixture(scope="session")
def checkpoint_templates(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cap004-checkpoints")
    charset = build_charset()
    paths = {}
    for name, seed in (("base", 0), ("pro", 1)):
        torch.manual_seed(seed)
        model = HrnetCtcRecogniser(len(charset), pretrained=False,
                                   backbone="hrnet_w32")
        payload = {"model": model.state_dict(), "charset": charset,
                   "backbone": "hrnet_w32"}
        path = directory / f"{name}.pt"
        torch.save(payload, path)
        paths[name] = path
        del model
    return paths


class Fixture:
    def __init__(self, tmp_path: Path, checkpoints: dict[str, Path],
                 *, new_root_parts: tuple[str, ...] = ("new", "images")):
        self.tmp = tmp_path
        self.repo = tmp_path / "repo"
        self.repo.mkdir()
        for relative in runner._SOURCE_PATHS.values():
            target = self.repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        self.base_path = self.repo / "data/models/qalam-1-print-v5-replay-70m.pt"
        self.pro_path = (self.repo / "data/models/pro-print-corpus-wide-"
                         "680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a"
                         "/print_pro.pt")
        self.base_path.parent.mkdir(parents=True, exist_ok=True)
        self.pro_path.parent.mkdir(parents=True, exist_ok=True)
        os.link(checkpoints["base"], self.base_path)
        os.link(checkpoints["pro"], self.pro_path)

        self.research = self.repo / "research/urdu-pro-evidence-and-sources"
        self.research.mkdir(parents=True)
        self.old_root = tmp_path / "absent-old-root"
        self.new_root = tmp_path.joinpath(*new_root_parts)
        self.new_root.mkdir(parents=True)
        self.output_root = tmp_path / "output" / "capture"
        self.anchor_path = self.research / "owner-delegation-2026-12-08-r1.json"
        self.decision_path = self.research / "owner-decision-2026-12-08-r1.json"
        self.policy_path = self.research / "owner-operating-policy-2026-12-07.json"
        self.proposal_path = (self.research
                              / "print-diagnostic-source-proposal-2026-12-08-r1.json")
        self.card_path = (self.research
                          / "print-diagnostic-capture-card-2026-12-08-r1.json")
        self.conversion_path = self.repo / "logs/z0z5-synthetic/conversion-summary.json"

        self.row_specs = [
            {"uid": "r00000", "book": "book_alpha", "filename": "a_001.png",
             "width": 480, "height": 60, "mode": "L", "text": "الف"},
            {"uid": "r00001", "book": "book_alpha", "filename": "a_002.png",
             "width": 2000, "height": 40, "mode": "L", "text": "ب"},
            {"uid": "r00002", "book": "book_beta", "filename": "b_001.png",
             "width": 320, "height": 80, "mode": "RGB", "text": "ج"},
        ]
        self.val_rows: list[dict] = []
        self.eval_rows: list[dict] = []
        self.refresh_manifest_rows()

        self.prohibitions = {
            "diagnostic_only": True,
            "certifying": False,
            "interpretation_allowed": False,
            "training_allowed": False,
            "official_validation_allowed": False,
            "model_selection_allowed": False,
            "certification_allowed": False,
            "locked_test_read_allowed": False,
            "logit_capture": False,
            "scoring_allowed": False,
            "historical_reproduction": False,
        }
        self.serving = {
            "device": "cpu", "batch": 1, "threads": 1, "interop_threads": 1,
            "seed": 0, "image_height": 32, "image_width": 800,
            "width_multiple": 32, "decoder": "greedy", "blank": 0,
            "beam": None, "lm": None, "normalization": "none",
            "dtype": "float32", "layout": None,
            "grayscale": True, "horizontal_flip": True,
            "resample": "bicubic", "canvas_value": 255,
            "content_origin_after_flip": "x=0,y=0",
            "intensity_scale": "divide_by_255",
            "deterministic_algorithms": True, "charset": "build_charset()",
            "num_classes": 260, "strict_state_dict_load": True,
            "pretrained": False,
        }

        self._make_images()
        self._write_manifests()
        self.card = self._initial_card()
        self.anchor = self._initial_anchor()
        self.anchor_sha = ""
        self._write_decision()
        self._write_policy()
        self._write_proposal()
        self.refresh()

    def refresh_manifest_rows(self) -> None:
        self.val_rows = []
        self.eval_rows = []
        for spec in self.row_specs:
            relative = spec["book"] + "/" + spec["filename"]
            image = str(self.old_root / relative)
            self.val_rows.append({"image": image, "text": spec["text"]})
            self.eval_rows.append({"uid": spec["uid"], "image": image,
                                   "reference": spec["text"]})

    def _make_images(self) -> None:
        for spec in self.row_specs:
            path = self.new_root / spec["book"] / spec["filename"]
            _make_image(path, spec["width"], spec["height"], spec["mode"])

    def image_path(self, index: int) -> Path:
        spec = self.row_specs[index]
        return self.new_root / spec["book"] / spec["filename"]

    def _write_manifests(self) -> None:
        self.val_path = self.repo / "data/models/val.jsonl"
        self.eval_path = self.repo / "data/models/val-eval.jsonl"
        _write_jsonl(self.val_path, self.val_rows)
        _write_jsonl(self.eval_path, self.eval_rows)

    def _proposal_rows(self) -> list[dict]:
        rows = []
        for spec in self.row_specs:
            path = self.new_root / spec["book"] / spec["filename"]
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                mode, fmt = image.mode, image.format
            relative = spec["book"] + "/" + spec["filename"]
            rows.append({"uid": spec["uid"], "relative_path": relative,
                         "book": spec["book"], "raw_sha256": _file_sha(path),
                         "width": width, "height": height,
                         "mode": mode, "format": fmt})
        return rows

    def _manifests(self) -> list[dict]:
        return [
            {"name": "val", "path": str(self.val_path.relative_to(self.repo)),
             "sha256": _file_sha(self.val_path)},
            {"name": "val_eval",
             "path": str(self.eval_path.relative_to(self.repo)),
             "sha256": _file_sha(self.eval_path)},
        ]

    def _arms(self) -> list[dict]:
        return [
            {"arm_id": "base_print_v5_22000", "model_id": "BASE-PRINT-V5-22000",
             "path": str(self.base_path.relative_to(self.repo)),
             "sha256": _file_sha(self.base_path), "step": 22000,
             "role": "restricted_baseline_comparator"},
            {"arm_id": "print_pro", "model_id": "PRINT-PRO-QUARANTINED",
             "path": str(self.pro_path.relative_to(self.repo)),
             "sha256": _file_sha(self.pro_path), "step": 16500,
             "role": "quarantined_diagnostic_arm"},
        ]

    def _book_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for spec in self.row_specs:
            counts[spec["book"]] = counts.get(spec["book"], 0) + 1
        return counts

    def _source(self) -> dict:
        return {name: {"path": relative,
                       "sha256": _file_sha(self.repo / relative)}
                for name, relative in runner._SOURCE_PATHS.items()}

    def _initial_card(self) -> dict:
        return {
            "schema_version": runner.SCHEMA_VERSION,
            "run_id": "cap004-synthetic-run",
            "approvals": {
                "owner_decision": {
                    "path": str(self.decision_path.relative_to(self.repo)),
                    "sha256": "0" * 64},
                "policy": {
                    "path": str(self.policy_path.relative_to(self.repo)),
                    "sha256": "0" * 64},
                "delegation": {"path": str(self.anchor_path),
                               "sha256": "0" * 64},
            },
            "cohort": {
                "cohort_id": "synthetic-print-3",
                "cohort_role": "diagnostic_dev",
                "row_count": 3,
                "uid_sequence": "r00000..r00002",
                "book_counts": self._book_counts(),
            },
            "manifests": self._manifests(),
            "source_map": {
                "old_image_root": str(self.old_root),
                "new_image_root": str(self.new_root),
                "conversion_summary": {
                    "path": str(self.conversion_path.relative_to(self.repo)),
                    "sha256": "0" * 64,
                },
                "source_proposal": {
                    "path": str(self.proposal_path.relative_to(self.repo)),
                    "sha256": "0" * 64,
                    "tree_sha256": "0" * 64,
                    "row_count": 3,
                },
                "scope": "diagnostic_capture_only/non_reproduction",
                "historical_reproduction": False,
            },
            "arms": self._arms(),
            "serving": dict(self.serving),
            "environment": runner._runtime_versions(),
            "source": self._source(),
            "output": {"root": str(self.output_root)},
            "prohibitions": dict(self.prohibitions),
        }

    def _initial_anchor(self) -> dict:
        return {
            "schema": runner.ANCHOR_SCHEMA_VERSION,
            "decision_id": "owner-delegation-synthetic-r1",
            "decision_channel": "synthetic_test",
            "thread_id": "synthetic-thread",
            "owner_decision_ref": {
                "decision_id": "owner-decision-synthetic-r1",
                "sha256": "0" * 64,
            },
            "decided_at": "2026-12-08T10:12:50Z",
            "decided_by": "owner_in_current_deepai_thread",
            "delegated_to": "Kimi_K3.1_Pro_current_thread",
            "owner_instruction": "synthetic fixture",
            "plain_language_decision": "synthetic fixture",
            "best_results_meaning": runner.BEST_RESULTS_MEANING,
            "model_selected_by_results": False,
            "arms_fixed_before_capture": True,
            "choices": {
                "source_map_and_tree": {
                    "value": "approve",
                    "selected_by": "Kimi_under_explicit_owner_delegation",
                    "allowed_use": "diagnostic_capture_only_non_reproduction",
                    "rationale": "synthetic fixture",
                    "old_image_root": str(self.old_root),
                    "new_image_root": str(self.new_root),
                    "conversion_summary": {
                        "path": str(self.conversion_path.relative_to(self.repo)),
                        "sha256": "0" * 64,
                    },
                    "source_proposal": {
                        "path": str(self.proposal_path.relative_to(self.repo)),
                        "sha256": "0" * 64,
                        "tree_sha256": "0" * 64,
                        "row_count": 3,
                    },
                },
                "print_pro_artifact": {
                    "value": "approve",
                    "selected_by": "Kimi_under_explicit_owner_delegation",
                    "artifact_id": "PRINT-PRO-QUARANTINED",
                    "path": self.card["arms"][1]["path"],
                    "sha256": self.card["arms"][1]["sha256"],
                    "allowed_use": "diagnostic_capture_only",
                    "rationale": "synthetic fixture",
                    "scoring_authorized_by_this_choice": False,
                    "training_authorized": False,
                    "model_selection_authorized": False,
                    "certification_authorized": False,
                    "logit_capture_authorized": False,
                },
            },
            "capture_contract": {
                "schema": runner.SCHEMA_VERSION,
                "run_id": self.card["run_id"],
                "card_path": str(self.card_path),
                "output_root": str(self.output_root),
                "cohort_id": self.card["cohort"]["cohort_id"],
                "cohort_role": self.card["cohort"]["cohort_role"],
                "row_count": self.card["cohort"]["row_count"],
                "uid_sequence": self.card["cohort"]["uid_sequence"],
                "book_counts": dict(self.card["cohort"]["book_counts"]),
                "manifests": [{"name": item["name"], "path": item["path"],
                               "sha256": item["sha256"]}
                              for item in self.card["manifests"]],
                "arms": [{"arm_id": item["arm_id"],
                          "model_id": item["model_id"],
                          "path": item["path"], "sha256": item["sha256"],
                          "step": item["step"], "role": item["role"],
                          "allowed_use": ("black_box_scoring_only"
                                          if index == 0
                                          else "diagnostic_capture_only")}
                         for index, item in enumerate(self.card["arms"])],
                "serving": dict(self.card["serving"]),
                "logit_capture": False, "scoring": False,
                "historical_reproduction": False,
                "interpretation_allowed": False,
                "training_allowed": False,
                "official_validation_allowed": False,
                "model_selection_allowed": False,
                "certification_allowed": False,
                "locked_test_read_allowed": False,
            },
            "automation_escalation": {
                "ask_owner_once_in_plain_language": True,
                "include_recommendation": True,
                "if_unanswered_ask_boss_once": True,
                "boss_request_scope": "single_issue_no_search_inline_evidence",
                "if_boss_unavailable": (
                    "record_unavailability_and_Kimi_chooses_best_conservative_"
                    "authorized_option"),
                "boss_unavailable_trigger": list(runner.BOSS_UNAVAILABLE_TRIGGER),
                "max_boss_requests_per_question": 1,
                "never_bypass_explicit_prohibitions": True,
            },
            "unchanged_prohibitions": ["training", "locked_test_read"],
        }

    def _write_decision(self) -> None:
        decision = {
            "schema_version": "qalam-owner-decision/1",
            "decision_id": "owner-decision-synthetic-r1",
            "answers": {
                "A_baselines": {
                    "value": "approve",
                    "artifacts": ["BASE-PRINT-V5-22000"],
                    "scope": "ocr_performance_comparison_only",
                    "allowed_use": "black_box_scoring_only",
                    "training_or_fine_tuning_authorized": False,
                },
                "B_print_val_select_3709_capture": {
                    "value": "approve",
                    "cohort_id": self.card["cohort"]["cohort_id"],
                    "scope": "troubleshooting_and_diagnostic_analysis_only",
                    "cohort_role": "diagnostic_dev",
                    "training_authorized": False,
                    "official_validation_authorized": False,
                    "model_selection_authorized": False,
                    "certification_authorized": False,
                    "locked_test_read_authorized": False,
                },
            },
        }
        _write_json(self.decision_path, decision)

    def _write_policy(self) -> None:
        policy = {
            "schema_version": "qalam-owner-operating-policy/1",
            "revision": 3,
            "decision_ref": {
                "decision_id": "owner-decision-synthetic-r1",
                "sha256": _file_sha(self.decision_path),
            },
            "delegation_ref": {
                "decision_id": "owner-delegation-synthetic-r1",
                "sha256": self.anchor_sha or "0" * 64,
            },
            "dev_val_candidate": {
                "cohort_id": self.card["cohort"]["cohort_id"],
                "val_sha256": _file_sha(self.val_path),
                "val_eval_sha256": _file_sha(self.eval_path),
                "source_map_approval": {
                    "old_image_root": str(self.old_root),
                    "new_image_root": str(self.new_root),
                    "conversion_summary_sha256": "0" * 64,
                    "source_proposal_sha256": "0" * 64,
                    "source_tree_sha256": "0" * 64,
                    "row_count": 3,
                    "training_authorized": False,
                    "historical_reproduction_allowed": False,
                },
            },
            "diagnostic_artifact_registry": {
                "records": [{
                    "artifact_id": "PRINT-PRO-QUARANTINED",
                    "path": self.card["arms"][1]["path"],
                    "model_sha256": self.card["arms"][1]["sha256"],
                    "allowed_use": "diagnostic_capture_only",
                    "scoring_authorized": False,
                    "training_authorized": False,
                    "model_selection_authorized": False,
                    "certification_eligible": False,
                    "logit_capture_authorized": False,
                }],
            },
            "baseline_registry": {
                "records": [{
                    "baseline_id": "BASE-PRINT-V5-22000",
                    "path": self.card["arms"][0]["path"],
                    "model_sha256": self.card["arms"][0]["sha256"],
                    "allowed_use": "black_box_scoring_only",
                    "training_authorized": False,
                    "certification_eligible": False,
                }],
            },
        }
        _write_json(self.policy_path, policy)

    def _write_proposal(self) -> None:
        proposal = {
            "schema": "qalam-print-diagnostic-source-proposal/1",
            "proposal_id": "synthetic-proposal",
            "status": "PROPOSED_NOT_AUTHORIZED",
            "approval_status": "PENDING_OWNER_MAP_AND_TREE_APPROVAL",
            "scope": "diagnostic_capture_only/non_reproduction",
            "inference_allowed": False,
            "capture_preflight": False,
            "owner_decision_sha256": _file_sha(self.decision_path),
            "parent_repo": str(self.repo),
            "old_image_root": str(self.old_root),
            "new_image_root": str(self.new_root),
            "conversion_summary": {
                "path": str(self.conversion_path.relative_to(self.repo)),
                "sha256": "0" * 64,
            },
            "manifests": self._manifests(),
            "row_count": 3,
            "book_counts": self._book_counts(),
            "tree_sha256": "0" * 64,
            "rows": self._proposal_rows(),
        }
        _write_json(self.proposal_path, proposal)

    def save_card(self) -> None:
        _write_json(self.card_path, self.card)
        Path(str(self.card_path) + ".sha256").write_text(
            _file_sha(self.card_path) + "\n", encoding="ascii")

    def save_anchor(self) -> None:
        _write_json(self.anchor_path, self.anchor)
        self.anchor_sha = _file_sha(self.anchor_path)
        if hasattr(self, "monkeypatch"):
            self.monkeypatch.setattr(runner, "TRUST_ANCHOR_SHA256",
                                     self.anchor_sha)

    def save_policy(self) -> None:
        _write_json(self.policy_path, self.policy)
        self.card["approvals"]["policy"]["sha256"] = _file_sha(self.policy_path)

    def _sync_anchor(self) -> None:
        contract = self.anchor["capture_contract"]
        contract["run_id"] = self.card["run_id"]
        contract["card_path"] = str(self.card_path)
        contract["output_root"] = self.card["output"]["root"]
        contract["cohort_id"] = self.card["cohort"]["cohort_id"]
        contract["cohort_role"] = self.card["cohort"]["cohort_role"]
        contract["row_count"] = self.card["cohort"]["row_count"]
        contract["uid_sequence"] = self.card["cohort"]["uid_sequence"]
        contract["book_counts"] = dict(self.card["cohort"]["book_counts"])
        contract["manifests"] = [{"name": item["name"], "path": item["path"],
                                  "sha256": item["sha256"]}
                                 for item in self.card["manifests"]]
        contract["arms"] = [{"arm_id": item["arm_id"],
                             "model_id": item["model_id"],
                             "path": item["path"], "sha256": item["sha256"],
                             "step": item["step"], "role": item["role"],
                             "allowed_use": ("black_box_scoring_only"
                                             if index == 0
                                             else "diagnostic_capture_only")}
                            for index, item in enumerate(self.card["arms"])]
        contract["serving"] = dict(self.card["serving"])
        self.anchor["owner_decision_ref"] = {
            "decision_id": "owner-decision-synthetic-r1",
            "sha256": self.card["approvals"]["owner_decision"]["sha256"],
        }
        source_choice = self.anchor["choices"]["source_map_and_tree"]
        source_choice["old_image_root"] = self.card["source_map"]["old_image_root"]
        source_choice["new_image_root"] = self.card["source_map"]["new_image_root"]
        source_choice["conversion_summary"] = dict(
            self.card["source_map"]["conversion_summary"])
        source_choice["source_proposal"] = dict(
            self.card["source_map"]["source_proposal"])
        print_pro = self.anchor["choices"]["print_pro_artifact"]
        print_pro["path"] = self.card["arms"][1]["path"]
        print_pro["sha256"] = self.card["arms"][1]["sha256"]

    def refresh(self) -> None:
        """Recompute every document hash after fixture edits."""
        for key, relative in runner._SOURCE_PATHS.items():
            self.card["source"][key]["sha256"] = _file_sha(self.repo / relative)
        self.card["approvals"]["owner_decision"]["sha256"] = _file_sha(
            self.decision_path)
        self._write_manifests()
        self.card["manifests"] = self._manifests()
        self.conversion_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.conversion_path.exists():
            _write_json(self.conversion_path, {"rows": 3})
        self.card["source_map"]["conversion_summary"]["sha256"] = _file_sha(
            self.conversion_path)
        proposal = self._read_proposal()
        proposal["old_image_root"] = self.card["source_map"]["old_image_root"]
        proposal["new_image_root"] = self.card["source_map"]["new_image_root"]
        proposal["conversion_summary"] = dict(
            self.card["source_map"]["conversion_summary"])
        proposal["manifests"] = [{"name": item["name"], "path": item["path"],
                                  "sha256": item["sha256"]}
                                 for item in self.card["manifests"]]
        proposal["row_count"] = self.card["cohort"]["row_count"]
        proposal["book_counts"] = dict(self.card["cohort"]["book_counts"])
        proposal["rows"] = sorted(proposal["rows"], key=lambda row: row["uid"])
        proposal["tree_sha256"] = _sha256(_canonical(proposal["rows"]))
        _write_json(self.proposal_path, proposal)
        self.card["source_map"]["source_proposal"]["sha256"] = _file_sha(
            self.proposal_path)
        self.card["source_map"]["source_proposal"]["tree_sha256"] = (
            proposal["tree_sha256"])
        self.card["source_map"]["source_proposal"]["row_count"] = (
            proposal["row_count"])
        self.policy = self._read_policy()
        self.policy["decision_ref"]["sha256"] = _file_sha(self.decision_path)
        candidate = self.policy["dev_val_candidate"]
        candidate["cohort_id"] = self.card["cohort"]["cohort_id"]
        candidate["val_sha256"] = self.card["manifests"][0]["sha256"]
        candidate["val_eval_sha256"] = self.card["manifests"][1]["sha256"]
        source_map = candidate["source_map_approval"]
        source_map.update({
            "old_image_root": self.card["source_map"]["old_image_root"],
            "new_image_root": self.card["source_map"]["new_image_root"],
            "conversion_summary_sha256": (
                self.card["source_map"]["conversion_summary"]["sha256"]),
            "source_proposal_sha256": (
                self.card["source_map"]["source_proposal"]["sha256"]),
            "source_tree_sha256": (
                self.card["source_map"]["source_proposal"]["tree_sha256"]),
            "row_count": self.card["cohort"]["row_count"],
            "training_authorized": False,
            "historical_reproduction_allowed": False,
        })
        self.policy["diagnostic_artifact_registry"]["records"][0]["path"] = (
            self.card["arms"][1]["path"])
        self.policy["diagnostic_artifact_registry"]["records"][0][
            "model_sha256"] = self.card["arms"][1]["sha256"]
        self.policy["baseline_registry"]["records"][0]["path"] = (
            self.card["arms"][0]["path"])
        self.policy["baseline_registry"]["records"][0]["model_sha256"] = (
            self.card["arms"][0]["sha256"])
        self.save_policy()
        self._sync_anchor()
        self.save_anchor()
        self.policy["delegation_ref"]["sha256"] = self.anchor_sha
        self.save_policy()
        self.card["approvals"]["delegation"]["sha256"] = self.anchor_sha
        self.save_card()

    def _read_policy(self) -> dict:
        return _read_json(self.policy_path)

    def _read_proposal(self) -> dict:
        return _read_json(self.proposal_path)

    def install(self, monkeypatch) -> None:
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(runner, "_REPO_ROOT", self.repo)
        monkeypatch.setattr(runner, "TRUST_ANCHOR_PATH", self.anchor_path)
        monkeypatch.setattr(runner, "TRUST_ANCHOR_SHA256", self.anchor_sha)
        monkeypatch.setattr(runner, "OWNER_DECISION_ID",
                            "owner-decision-synthetic-r1")
        monkeypatch.setattr(runner, "OWNER_DECISION_SHA256",
                            _file_sha(self.decision_path))

    def rewrite_manifests(self, val_rows: list[dict], eval_rows: list[dict]) -> None:
        self.val_rows = val_rows
        self.eval_rows = eval_rows
        self._write_manifests()
        self.refresh()

    def mutate_decision(self, mutator, *, update_card: bool = True) -> None:
        decision = _read_json(self.decision_path)
        mutator(decision)
        _write_json(self.decision_path, decision)
        if update_card:
            self.card["approvals"]["owner_decision"]["sha256"] = _file_sha(
                self.decision_path)
            self._sync_anchor()
            self.save_anchor()
            self.monkeypatch.setattr(runner, "OWNER_DECISION_SHA256",
                                     _file_sha(self.decision_path))
            self.card["approvals"]["delegation"]["sha256"] = self.anchor_sha
            self.save_card()

    def mutate_policy(self, mutator, *, update_card: bool = True) -> None:
        policy = _read_json(self.policy_path)
        mutator(policy)
        _write_json(self.policy_path, policy)
        if update_card:
            self.card["approvals"]["policy"]["sha256"] = _file_sha(
                self.policy_path)
            self.save_card()

    def replace_checkpoint(self, index: int, payload) -> None:
        path = self.base_path if index == 0 else self.pro_path
        path.unlink()
        if isinstance(payload, dict):
            torch.save(payload, path)
        else:
            path.write_bytes(payload)
        self.card["arms"][index]["sha256"] = _file_sha(path)
        self.refresh()

    def mutate_checkpoint_file(self, index: int, data: bytes) -> None:
        path = self.base_path if index == 0 else self.pro_path
        path.unlink()
        path.write_bytes(data)

    def set_arm_hash(self, index: int, value: str) -> None:
        self.card["arms"][index]["sha256"] = value
        self.refresh()

    def preflight_path(self) -> Path:
        return self.output_root / "preflight.json"

    def journal_path(self, index: int) -> Path:
        arm_id = self.card["arms"][index]["arm_id"]
        return self.output_root / (arm_id + ".jsonl")

    def partial_path(self, index: int) -> Path:
        arm_id = self.card["arms"][index]["arm_id"]
        return self.output_root / (arm_id + ".jsonl.partial")

    def preflight_doc(self) -> dict:
        return _read_json(self.preflight_path())

    def result_doc(self) -> dict:
        return _read_json(self.output_root / "result.json")


@pytest.fixture
def cap(tmp_path, monkeypatch, checkpoint_templates):
    fixture = Fixture(tmp_path, checkpoint_templates)
    fixture.install(monkeypatch)
    return fixture


def _run(capsys, *arguments: str) -> tuple[int, str, str]:
    code = runner.main(list(arguments))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _preflight(capsys, fixture: Fixture) -> tuple[int, str, str]:
    return _run(capsys, "preflight", "--card", str(fixture.card_path))


def _up(capsys, fixture: Fixture) -> tuple[int, str, str]:
    return _run(capsys, "run", "--card", str(fixture.card_path))


def _forward_spy(monkeypatch, *, nonfinite: bool = False) -> dict:
    calls = {"count": 0}

    def forward(self, value):
        calls["count"] += 1
        logits = torch.zeros((1, 4, 260), dtype=torch.float32)
        logits[0, 0, 1] = 3.0
        if nonfinite:
            logits[0, 1, 2] = float("inf")
        return logits

    monkeypatch.setattr(HrnetCtcRecogniser, "forward", forward)
    return calls


# --------------------------------------------------------------------------
# Card, anchor, sidecar, and approval rejection
# --------------------------------------------------------------------------


def test_preflight_go_binds_every_row_and_never_forwards(cap, monkeypatch, capsys):
    def forbidden(self, value):
        raise AssertionError("preflight must not forward")

    monkeypatch.setattr(HrnetCtcRecogniser, "forward", forbidden)
    code, out, err = _preflight(capsys, cap)
    assert code == 0, (out, err)
    document = cap.preflight_doc()
    assert document["status"] == "GO"
    assert document["inference_executed"] is False
    assert document["row_count"] == 3
    assert [item["uid"] for item in document["images"]] == [
        "r00000", "r00001", "r00002"]
    assert all(len(item["raw_sha256"]) == 64 for item in document["images"])
    assert all(item["relative_path"].count("/") == 1
               for item in document["images"])


def test_anchor_hash_mismatch_is_rejected_before_card_read(cap, monkeypatch, capsys):
    monkeypatch.setattr(runner, "TRUST_ANCHOR_SHA256", "1" * 64)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_HASH" in err
    assert not cap.output_root.exists()
    assert cap.preflight_path().exists() is False


def test_final_trust_anchor_and_owner_decision_pins_are_current():
    assert runner.ANCHOR_SCHEMA_VERSION == "qalam-owner-delegation/1"
    assert runner.TRUST_ANCHOR_SHA256 == (
        "6b969f3c91adba82579471e4d2b836651c990784ad316b05dcb1a4da8d3220e5")
    assert runner.OWNER_DECISION_ID == "owner-decision-2026-12-08-r1"
    assert runner.OWNER_DECISION_SHA256 == (
        "1b0acf898dc239d2fb4f091ad09acc7580357237d5b3c8c9bd9e906d203e31aa")


def test_production_anchor_and_owner_decision_bytes_match_final_pins():
    anchor = Path(runner.TRUST_ANCHOR_PATH)
    if not anchor.exists():
        pytest.skip("production anchor is absent from this worktree")
    assert _file_sha(anchor) == runner.TRUST_ANCHOR_SHA256
    decision = anchor.parent / "owner-decision-2026-12-08-r1.json"
    if not decision.exists():
        pytest.skip("production owner decision is absent from this worktree")
    assert _file_sha(decision) == runner.OWNER_DECISION_SHA256


def test_anchor_requires_owner_delegation_schema(cap, capsys):
    cap.anchor["schema"] = runner.SCHEMA_VERSION
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize("field", ["decision_id", "sha256"])
def test_anchor_owner_decision_ref_must_match_the_hard_pin(cap, capsys, field):
    cap.anchor["owner_decision_ref"][field] = (
        "owner-decision-wrong" if field == "decision_id" else "a" * 64)
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize("field", [
    "best_results_meaning", "model_selected_by_results",
    "arms_fixed_before_capture"])
def test_anchor_requires_current_owner_fields(cap, capsys, field):
    del cap.anchor[field]
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize(("field", "value"), [
    ("best_results_meaning", "performance comparison"),
    ("model_selected_by_results", True),
    ("arms_fixed_before_capture", False)])
def test_anchor_current_owner_field_values_are_enforced(cap, capsys, field, value):
    cap.anchor[field] = value
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize(("key", "value"), [
    ("grayscale", False),
    ("horizontal_flip", False),
    ("resample", "bilinear"),
    ("canvas_value", 0),
    ("content_origin_after_flip", "x=1,y=1"),
    ("intensity_scale", "raw"),
    ("deterministic_algorithms", False),
    ("charset", "other"),
    ("num_classes", 259),
    ("strict_state_dict_load", False),
    ("pretrained", True)])
def test_anchor_serving_contract_expanded_fields_are_enforced(
        cap, capsys, key, value):
    cap.anchor["capture_contract"]["serving"][key] = value
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


def test_anchor_serving_contract_rejects_missing_expanded_field(cap, capsys):
    del cap.anchor["capture_contract"]["serving"]["pretrained"]
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize(("field", "value"), [
    ("max_boss_requests_per_question", 2),
    ("boss_unavailable_trigger", ["timeout"]),
    ("boss_request_scope", "broad_search"),
    ("if_boss_unavailable", "block_forever")])
def test_anchor_automation_contract_fields_are_enforced(
        cap, capsys, field, value):
    cap.anchor["automation_escalation"][field] = value
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


def test_anchor_automation_contract_rejects_missing_boss_field(cap, capsys):
    del cap.anchor["automation_escalation"]["boss_unavailable_trigger"]
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize(("index", "field"), [
    (0, "step"), (0, "role"), (1, "step"), (1, "role")])
def test_anchor_arms_require_step_and_role(cap, capsys, index, field):
    del cap.anchor["capture_contract"]["arms"][index][field]
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize(("index", "field", "value"), [
    (0, "step", 16500), (0, "role", "quarantined_diagnostic_arm")])
def test_anchor_arm_step_and_role_are_validated(
        cap, capsys, index, field, value):
    cap.anchor["capture_contract"]["arms"][index][field] = value
    cap.save_anchor()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "ANCHOR_SCHEMA" in err


@pytest.mark.parametrize(("index", "field", "value"), [
    (0, "step", 1), (1, "role", "baseline")])
def test_card_arm_step_and_role_must_match_contract(
        cap, capsys, index, field, value):
    cap.card["arms"][index][field] = value
    cap.save_card()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_CONTRACT" in err


def test_self_consistent_fake_card_and_sidecar_are_rejected(cap, monkeypatch, capsys):
    called = {"evidence": False}

    def forbidden(*args, **kwargs):
        called["evidence"] = True
        raise AssertionError("evidence must not be read")

    monkeypatch.setattr(runner, "_collect_evidence", forbidden)
    cap.card["output"]["root"] = str(cap.tmp / "fake-output")
    cap.save_card()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_CONTRACT" in err
    assert called["evidence"] is False
    assert not cap.output_root.exists()


def test_three_row_card_cannot_impersonate_production_3709_contract(
        cap, monkeypatch, capsys):
    contract = cap.anchor["capture_contract"]
    contract["row_count"] = 3709
    contract["uid_sequence"] = "r00000..r03708"
    contract["book_counts"] = {"mha_aab_e_hyaat_1913": 3234,
                               "vqait_e_hind_1864": 475}
    cap.anchor["choices"]["source_map_and_tree"]["source_proposal"][
        "row_count"] = 3709
    cap.save_anchor()
    monkeypatch.setattr(runner, "TRUST_ANCHOR_SHA256", cap.anchor_sha)

    def forbidden(*args, **kwargs):
        raise AssertionError("no evidence read")

    monkeypatch.setattr(runner, "_collect_evidence", forbidden)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_CONTRACT" in err


@pytest.mark.parametrize("mutation", ["unknown", "missing"])
def test_card_nested_schema_is_strict(cap, capsys, mutation):
    if mutation == "unknown":
        cap.card["unexpected"] = True
    else:
        del cap.card["cohort"]["cohort_role"]
    cap.save_card()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_SCHEMA" in err


def test_placeholder_hash_is_rejected(cap, capsys):
    cap.card["source"]["runner"]["sha256"] = "0" * 64
    cap.save_card()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_PLACEHOLDER" in err


def test_sidecar_mismatch_is_rejected(cap, capsys):
    Path(str(cap.card_path) + ".sha256").write_text("2" * 64 + "\n",
                                                    encoding="ascii")
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_SIDECAR" in err


def test_missing_sidecar_is_rejected(cap, capsys):
    Path(str(cap.card_path) + ".sha256").unlink()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_SIDECAR" in err or "PATH_MISSING" in err


def test_boolean_prohibition_must_be_literal(cap, capsys):
    cap.card["prohibitions"]["scoring_allowed"] = True
    cap.save_card()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "CARD_CONTRACT" in err


def test_decision_hash_mismatch_is_rejected(cap, capsys):
    cap.decision_path.write_text(cap.decision_path.read_text(encoding="utf-8")
                                 + "\n", encoding="utf-8")
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "APPROVAL_HASH" in err


def test_decision_scope_cannot_authorize_training(cap, capsys):
    def mutate(decision):
        decision["answers"]["B_print_val_select_3709_capture"][
            "training_authorized"] = True

    cap.mutate_decision(mutate)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "APPROVAL_CONTENT" in err


def test_baseline_approval_is_not_certification(cap, capsys):
    def mutate(policy):
        policy["baseline_registry"]["records"][0]["certification_eligible"] = True

    cap.mutate_policy(mutate)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "APPROVAL_CONTENT" in err


def test_print_pro_cannot_claim_scoring(cap, capsys):
    def mutate(policy):
        policy["diagnostic_artifact_registry"]["records"][0][
            "scoring_authorized"] = True

    cap.mutate_policy(mutate)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "APPROVAL_CONTENT" in err


def test_output_root_symlink_is_rejected(cap, capsys):
    target = cap.tmp / "real-output"
    target.mkdir()
    cap.output_root.parent.mkdir(parents=True, exist_ok=True)
    cap.output_root.symlink_to(target, target_is_directory=True)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "OUTPUT_ROOT_SYMLINK" in err


@pytest.mark.parametrize("component", sorted(runner._BANNED_PARTS))
def test_banned_card_component_is_rejected_before_card_read(
        cap, capsys, component):
    banned_dir = cap.research / component.upper()
    banned_dir.mkdir()
    moved = banned_dir / "card.json"
    shutil.move(cap.card_path, moved)
    shutil.move(Path(str(cap.card_path) + ".sha256"),
                Path(str(moved) + ".sha256"))
    cap.anchor["capture_contract"]["card_path"] = str(moved)
    cap.save_anchor()
    reads: list[str] = []
    real = runner._read_regular_file

    def recording(path, **kwargs):
        reads.append(str(path))
        return real(path, **kwargs)

    cap.monkeypatch.setattr(runner, "_read_regular_file", recording)
    code, out, err = _run(capsys, "preflight", "--card", str(moved))
    assert code == 2
    assert "CARD_PATH_FORBIDDEN" in err
    assert not any(str(moved) in path for path in reads)


@pytest.mark.parametrize("component", sorted(runner._BANNED_PARTS))
def test_banned_output_component_is_rejected_before_evidence(
        cap, capsys, component):
    banned_root = cap.tmp / component.upper() / "capture"
    cap.card["output"]["root"] = str(banned_root)
    cap.anchor["capture_contract"]["output_root"] = str(banned_root)
    cap.save_anchor()
    cap.policy["delegation_ref"]["sha256"] = cap.anchor_sha
    cap.save_policy()
    cap.card["approvals"]["delegation"]["sha256"] = cap.anchor_sha
    cap.save_card()
    called = {"evidence": False}

    def forbidden(*args, **kwargs):
        called["evidence"] = True
        raise AssertionError("evidence must not be read")

    cap.monkeypatch.setattr(runner, "_collect_evidence", forbidden)
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "OUTPUT_ROOT_FORBIDDEN" in err
    assert called["evidence"] is False
    assert not banned_root.exists()


def test_no_force_flag_exists(cap):
    with pytest.raises(SystemExit) as error:
        runner.main(["preflight", "--card", str(cap.card_path), "--force"])
    assert error.value.code == 2


def test_malformed_card_returns_structured_error(cap, capsys):
    cap.card_path.write_text("{", encoding="utf-8")
    Path(str(cap.card_path) + ".sha256").write_text(
        _file_sha(cap.card_path) + "\n", encoding="ascii")
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    payload = json.loads(err.strip())
    assert payload["status"] == "ERROR"
    assert "Traceback" not in err


# --------------------------------------------------------------------------
# Manifest and source-map failures (before any forward)
# --------------------------------------------------------------------------


def test_manifest_hash_mismatch_blocks(cap, capsys):
    cap.val_path.write_text(cap.val_path.read_text(encoding="utf-8") + "\n",
                            encoding="utf-8")
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert cap.preflight_doc()["status"] == "BLOCKED_NO_INFERENCE"
    assert "MANIFEST_HASH" in out


def test_manifest_row_count_mismatch_blocks(cap, capsys):
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows[:2])
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_COUNT" in out or "MANIFEST_ALIGNMENT" in out


def test_manifest_uid_order_mismatch_blocks(cap, capsys):
    cap.val_rows[0], cap.val_rows[1] = cap.val_rows[1], cap.val_rows[0]
    cap.eval_rows[0], cap.eval_rows[1] = cap.eval_rows[1], cap.eval_rows[0]
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_UID" in out


def test_manifest_duplicate_uid_blocks(cap, capsys):
    cap.eval_rows[1]["uid"] = cap.eval_rows[0]["uid"]
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_UID" in out


def test_manifest_duplicate_image_blocks(cap, capsys):
    cap.val_rows[1]["image"] = cap.val_rows[0]["image"]
    cap.eval_rows[1]["image"] = cap.eval_rows[0]["image"]
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_DUPLICATE_IMAGE" in out or "MANIFEST_ALIGNMENT" in out


def test_manifest_empty_reference_blocks(cap, capsys):
    cap.val_rows[0]["text"] = "   "
    cap.eval_rows[0]["reference"] = "   "
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_EMPTY_REFERENCE" in out


def test_manifest_reference_mismatch_blocks(cap, capsys):
    cap.eval_rows[0]["reference"] = "different"
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_REFERENCE_MISMATCH" in out


def test_production_val_manifest_schema_has_no_uid(cap, capsys):
    val_on_disk = [json.loads(line) for line in
                   cap.val_path.read_text(encoding="utf-8").splitlines()]
    eval_on_disk = [json.loads(line) for line in
                    cap.eval_path.read_text(encoding="utf-8").splitlines()]
    assert all(set(row) == {"image", "text"} for row in val_on_disk)
    assert all(set(row) == {"uid", "image", "reference"}
               for row in eval_on_disk)
    assert all(set(row) == {"image", "text"} for row in cap.val_rows)
    assert all(set(row) == {"uid", "image", "reference"}
               for row in cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 0, (out, err)


def test_val_manifest_uid_is_rejected(cap, capsys):
    cap.val_rows[0]["uid"] = "r00000"
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_SCHEMA" in out


def test_eval_manifest_extra_key_is_rejected(cap, capsys):
    cap.eval_rows[0]["book"] = "book_alpha"
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_SCHEMA" in out


def test_eval_uid_is_the_alignment_source(cap, capsys):
    cap.eval_rows[1]["uid"] = "r00009"
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_UID" in out


def test_manifest_image_misalignment_blocks(cap, capsys):
    cap.eval_rows[0]["image"] = str(
        cap.old_root / "book_alpha" / "a_002.png")
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_ALIGNMENT" in out


def test_manifest_book_count_mismatch_blocks(cap, capsys):
    cap.card["cohort"]["book_counts"] = {"book_alpha": 1, "book_beta": 2}
    cap.refresh()
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "MANIFEST_BOOK" in out


def test_source_image_missing_blocks(cap, capsys):
    cap.image_path(1).unlink()
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "PATH_MISSING" in out
    assert cap.preflight_doc()["status"] == "BLOCKED_NO_INFERENCE"


def test_source_image_symlink_blocks(cap, capsys):
    path = cap.image_path(1)
    target = cap.tmp / "copied.png"
    shutil.copy2(path, target)
    path.unlink()
    path.symlink_to(target)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "IMAGE_SYMLINK" in out


def test_source_root_symlink_blocks(cap, capsys):
    target = cap.tmp / "relocated-images"
    cap.new_root.rename(target)
    cap.new_root.symlink_to(target, target_is_directory=True)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "SOURCE_ROOT_SYMLINK" in out


def test_source_parent_symlink_blocks(cap, capsys):
    parent = cap.new_root.parent
    target = cap.tmp / "actual-parent"
    parent.rename(target)
    parent.symlink_to(target, target_is_directory=True)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "SOURCE_ROOT_SYMLINK" in out or "PATH_SYMLINK" in out


def test_source_outside_root_blocks(cap, capsys):
    outside = str(cap.old_root / ".." / "escape.png")
    cap.val_rows[0]["image"] = outside
    cap.eval_rows[0]["image"] = outside
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "SOURCE_OUTSIDE_ROOT" in out or "SOURCE_PATH_SHAPE" in out


def test_source_extra_path_component_blocks(cap, capsys):
    image = str(cap.old_root / "book_alpha" / "nested" / "a.png")
    cap.val_rows[0]["image"] = image
    cap.eval_rows[0]["image"] = image
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "SOURCE_PATH_SHAPE" in out


def test_source_locked_collection_blocks(tmp_path, monkeypatch,
                                        checkpoint_templates, capsys):
    fixture = Fixture(tmp_path, checkpoint_templates,
                      new_root_parts=("locked", "images"))
    fixture.install(monkeypatch)
    code, out, err = _preflight(capsys, fixture)
    assert code == 3
    assert "SOURCE_LOCKED" in out


@pytest.mark.parametrize("component", sorted(runner._BANNED_PARTS))
def test_banned_source_root_component_blocks_with_zero_image_reads(
        tmp_path, monkeypatch, checkpoint_templates, capsys, component):
    fixture = Fixture(tmp_path, checkpoint_templates,
                      new_root_parts=(component.upper(), "images"))
    fixture.install(monkeypatch)
    reads: list[str] = []
    real = runner._read_regular_file

    def recording(path, **kwargs):
        reads.append(str(path))
        return real(path, **kwargs)

    monkeypatch.setattr(runner, "_read_regular_file", recording)
    calls = _forward_spy(monkeypatch)
    code, out, err = _preflight(capsys, fixture)
    assert code == 3
    assert "SOURCE_LOCKED" in out
    assert calls["count"] == 0
    assert not any(str(fixture.new_root) in path for path in reads)


@pytest.mark.parametrize("component", sorted(runner._BANNED_PARTS))
def test_banned_manifest_component_blocks_with_zero_image_reads(
        cap, capsys, component):
    image = str(cap.old_root / component.upper() / "a_002.png")
    cap.val_rows[1]["image"] = image
    cap.eval_rows[1]["image"] = image
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    reads: list[str] = []
    real = runner._read_regular_file

    def recording(path, **kwargs):
        reads.append(str(path))
        return real(path, **kwargs)

    cap.monkeypatch.setattr(runner, "_read_regular_file", recording)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "SOURCE_LOCKED" in out
    assert not any(str(cap.new_root) in path for path in reads)


def test_source_corrupt_image_blocks(cap, capsys):
    cap.image_path(1).write_bytes(b"not an image")
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "IMAGE_HASH" in out


def test_corrupt_decode_helper_uses_fixed_code():
    with pytest.raises(runner.EvidenceError) as error:
        runner._decode_image_bytes(b"not an image", "/tmp/x.png", "r00000", 0)
    assert error.value.code == "IMAGE_CORRUPT"


def test_source_missing_file_has_no_basename_fallback(cap, capsys):
    fallback = cap.tmp / "elsewhere"
    fallback.mkdir()
    shutil.copy2(cap.image_path(1), fallback / "a_002.png")
    cap.image_path(1).unlink()
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "PATH_MISSING" in out


def test_reference_sentinel_never_leaks(cap, capsys):
    sentinel = "SENTINEL_REFERENCE_9f4e2b"
    cap.val_rows[0]["text"] = sentinel
    cap.eval_rows[0]["reference"] = sentinel
    cap.rewrite_manifests(cap.val_rows, cap.eval_rows)
    cap.image_path(1).unlink()
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    artifact = cap.preflight_path().read_text(encoding="utf-8")
    assert sentinel not in artifact
    assert sentinel not in out
    assert sentinel not in err

# --------------------------------------------------------------------------
# Checkpoint, source, environment, and network failures
# --------------------------------------------------------------------------


def test_checkpoint_hash_mismatch_blocks(cap, capsys):
    cap.set_arm_hash(1, "3" * 64)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "CHECKPOINT_HASH" in out


def test_checkpoint_strict_load_failure_blocks(cap, capsys):
    cap.replace_checkpoint(1, {"model": {}, "charset": build_charset(),
                               "backbone": "hrnet_w32"})
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "CHECKPOINT_LOAD" in out


def test_checkpoint_charset_failure_blocks(cap, capsys):
    cap.replace_checkpoint(1, {"model": {}, "charset": ["<blank>", "x"],
                               "backbone": "hrnet_w32"})
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "CHECKPOINT_CHARSET" in out


def test_checkpoint_backbone_failure_blocks(cap, capsys):
    cap.replace_checkpoint(1, {"model": {}, "charset": build_charset(),
                               "backbone": "bogus"})
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "CHECKPOINT_BACKBONE" in out


def test_checkpoint_head_failure_blocks(cap, monkeypatch, capsys):
    real = runner.load_owned_checkpoint

    def fake(path, device):
        if "print_pro" in str(path):
            stub = types.SimpleNamespace(
                num_classes=260, backbone_name="hrnet_w32",
                head=types.SimpleNamespace(out_features=259))
            return stub, build_charset()
        return real(path, device)

    monkeypatch.setattr(runner, "load_owned_checkpoint", fake)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "CHECKPOINT_HEAD" in out


def test_checkpoint_mutation_between_hash_checks_blocks(cap, monkeypatch, capsys):
    real = runner._checkpoint_sha256
    calls = {"pro": 0}

    def fake(path):
        digest = real(path)
        if "print_pro" in str(path):
            calls["pro"] += 1
            if calls["pro"] == 2:
                return "4" * 64
        return digest

    monkeypatch.setattr(runner, "_checkpoint_sha256", fake)
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "CHECKPOINT_MUTATED" in out


def test_source_hash_mismatch_blocks(cap, capsys):
    target = cap.repo / runner.OWNED_RECOGNISER_RELATIVE_PATH
    target.write_text(target.read_text(encoding="utf-8") + "\n",
                      encoding="utf-8")
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "SOURCE_HASH" in out


def test_environment_mismatch_blocks(cap, capsys):
    cap.card["environment"]["torch"] = "0.0.0"
    cap.save_card()
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    assert "ENVIRONMENT_MISMATCH" in out


def test_runtime_versions_are_exact_strings_for_every_key():
    versions = runner._runtime_versions()
    assert set(versions) == runner._ENVIRONMENT_KEYS
    for key, value in versions.items():
        assert type(value) is str, key
    assert type(versions["torch"]) is str
    assert versions["torch"] == str(torch.__version__)


def test_card_with_natural_runtime_versions_passes_validation(cap):
    contract = runner._validate_anchor(cap.anchor)
    cap.card["environment"] = runner._runtime_versions()
    assert type(cap.card["environment"]["torch"]) is str
    runner._validate_card(cap.card, contract)


def test_checkpoint_load_performs_no_network(cap, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", forbidden)
    code, out, err = _preflight(capsys, cap)
    assert code == 0, (out, err)
    assert cap.preflight_doc()["status"] == "GO"


def test_existing_preflight_is_never_overwritten(cap, capsys):
    code, out, err = _preflight(capsys, cap)
    assert code == 0
    original = cap.preflight_path().read_bytes()
    card_before = cap.card_path.read_bytes()
    code, out, err = _preflight(capsys, cap)
    assert code == 4
    assert cap.preflight_path().read_bytes() == original
    assert cap.card_path.read_bytes() == card_before


def test_blocked_preflight_never_writes_go(cap, capsys):
    cap.val_path.write_text(cap.val_path.read_text(encoding="utf-8") + "\n",
                            encoding="utf-8")
    code, out, err = _preflight(capsys, cap)
    assert code == 3
    document = cap.preflight_doc()
    assert document["status"] == "BLOCKED_NO_INFERENCE"
    assert document["inference_executed"] is False
    assert "GO" not in document


# --------------------------------------------------------------------------
# Run: successful capture and integrity
# --------------------------------------------------------------------------


def test_successful_two_arm_capture_is_non_certifying_and_immutable(
        cap, capsys):
    code, out, err = _preflight(capsys, cap)
    assert code == 0, (out, err)
    preflight_bytes = cap.preflight_path().read_bytes()
    card_bytes = cap.card_path.read_bytes()
    sidecar_bytes = Path(str(cap.card_path) + ".sha256").read_bytes()

    code, out, err = _preflight(capsys, cap)
    assert code == 4
    assert cap.preflight_path().read_bytes() == preflight_bytes

    code, out, err = _up(capsys, cap)
    assert code == 0, (out, err)
    result = cap.result_doc()
    assert result["status"] == "CAPTURED_NON_CERTIFYING"
    assert result["status"] not in {"PASS", "VALID"}
    assert result["inference_executed"] is True
    assert result["cross_arm"] == {
        "uids_match": True, "images_match": True, "tensors_match": True,
        "config_digest_match": True}
    assert "prediction" not in result
    assert "reference" not in json.dumps(result, ensure_ascii=False)

    names = sorted(item.name for item in cap.output_root.iterdir())
    assert names == sorted([
        "preflight.json", "base_print_v5_22000.jsonl",
        "print_pro.jsonl", "result.json"])
    assert not any(item.suffix in {".npy", ".npz"} or "logit" in item.name
                   for item in cap.output_root.iterdir())

    first = runner._read_journal(cap.journal_path(0))
    second = runner._read_journal(cap.journal_path(1))
    assert first[0]["serving_config_digest"] == second[0]["serving_config_digest"]
    assert first[0]["checkpoint_sha256"] != second[0]["checkpoint_sha256"]
    assert len(first[1]) == len(second[1]) == 3
    assert [row["uid"] for row in first[1]] == ["r00000", "r00001", "r00002"]
    for left, right in zip(first[1], second[1], strict=True):
        assert left["uid"] == right["uid"]
        assert left["image_sha256"] == right["image_sha256"]
        assert left["tensor_sha256"] == right["tensor_sha256"]
        assert left["tensor_shape"] == [1, 32, 800]
        assert left["tensor_dtype"] == "torch.float32"
        assert left["logits_finite"] is True
        assert "prediction" in left
    wide = first[1][1]
    assert (wide["image_width"], wide["image_height"]) == (2000, 40)
    assert wide["tensor_shape"] == [1, 32, 800]

    journal_bytes = {path.name: path.read_bytes()
                     for path in cap.output_root.iterdir()}
    code, out, err = _up(capsys, cap)
    assert code == 4
    for name, data in journal_bytes.items():
        assert (cap.output_root / name).read_bytes() == data
    assert cap.preflight_path().read_bytes() == preflight_bytes
    assert cap.card_path.read_bytes() == card_bytes
    assert Path(str(cap.card_path) + ".sha256").read_bytes() == sidecar_bytes


def test_empty_prediction_is_preserved_without_normalization(
        cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)
    monkeypatch.setattr(runner, "decode_greedy",
                        lambda logits, charset: [""])
    assert _preflight(capsys, cap)[0] == 0
    code, out, err = _up(capsys, cap)
    assert code == 0, (out, err)
    for index in (0, 1):
        _header, rows, trailer = runner._read_journal(cap.journal_path(index))
        assert all(row["prediction"] == "" for row in rows)
        assert trailer["empty_prediction_count"] == 3
        assert all(row["prediction_codepoints"] == 0 for row in rows)


def test_nonfinite_logits_make_run_invalid(cap, monkeypatch, capsys):
    _forward_spy(monkeypatch, nonfinite=True)
    assert _preflight(capsys, cap)[0] == 0
    code, out, err = _up(capsys, cap)
    assert code == 5
    result = cap.result_doc()
    assert result["status"] == "INVALID"
    assert result["reasons"][0]["code"] == "LOGITS_NONFINITE"
    assert result["inference_executed"] is True
    assert cap.partial_path(0).exists()
    assert not cap.journal_path(0).exists()
    assert not cap.journal_path(1).exists()


def test_decode_exception_makes_run_invalid(cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)

    def broken(logits, charset):
        raise ValueError("decode")

    monkeypatch.setattr(runner, "decode_greedy", broken)
    assert _preflight(capsys, cap)[0] == 0
    code, out, err = _up(capsys, cap)
    assert code == 5
    assert cap.result_doc()["reasons"][0]["code"] == "DECODE_FAILURE"
    assert cap.result_doc()["inference_executed"] is True
    assert cap.partial_path(0).exists()


def test_mid_run_image_mutation_makes_run_invalid(cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)
    real = runner.decode_greedy
    calls = {"count": 0}

    def mutating(logits, charset):
        calls["count"] += 1
        if calls["count"] == 1:
            path = cap.image_path(1)
            path.write_bytes(b"mutated")
        return real(logits, charset)

    monkeypatch.setattr(runner, "decode_greedy", mutating)
    assert _preflight(capsys, cap)[0] == 0
    code, out, err = _up(capsys, cap)
    assert code == 5
    result = cap.result_doc()
    assert result["status"] == "INVALID"
    assert result["inference_executed"] is True
    assert cap.partial_path(0).exists()
    assert not cap.journal_path(0).exists()
    assert not cap.journal_path(1).exists()


def test_journal_write_failure_retains_partial_and_is_invalid(
        cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)
    assert _preflight(capsys, cap)[0] == 0
    real = runner._fsync_file
    calls = {"count": 0}

    def flaky(handle):
        calls["count"] += 1
        if calls["count"] >= 2:
            raise OSError("disk")
        real(handle)

    monkeypatch.setattr(runner, "_fsync_file", flaky)
    code, out, err = _up(capsys, cap)
    assert code == 5
    assert cap.result_doc()["status"] == "INVALID"
    assert cap.result_doc()["inference_executed"] is True
    assert cap.partial_path(0).exists()
    assert not cap.journal_path(0).exists()
    assert not cap.journal_path(1).exists()


def test_second_arm_failure_stops_next_arm(cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)
    calls = {"count": 0}

    def failing(logits, charset):
        calls["count"] += 1
        if calls["count"] == 4:
            raise ValueError("second arm")
        return ["ok"]

    monkeypatch.setattr(runner, "decode_greedy", failing)
    assert _preflight(capsys, cap)[0] == 0
    code, out, err = _up(capsys, cap)
    assert code == 5
    result = cap.result_doc()
    assert result["status"] == "INVALID"
    assert result["inference_executed"] is True
    assert len(result["completed_arms"]) == 1
    assert cap.journal_path(0).exists()
    assert cap.partial_path(1).exists()
    assert not cap.journal_path(1).exists()


def test_first_forward_exception_markers_inference_and_retains_partial(
        cap, monkeypatch, capsys):
    calls = {"count": 0}

    def exploding(self, value):
        calls["count"] += 1
        raise RuntimeError("first forward")

    monkeypatch.setattr(HrnetCtcRecogniser, "forward", exploding)
    assert _preflight(capsys, cap)[0] == 0
    code, out, err = _up(capsys, cap)
    assert code == 5
    assert calls["count"] == 1
    result = cap.result_doc()
    assert result["status"] == "INVALID"
    assert result["reasons"][0]["code"] == "INFERENCE_FAILURE"
    assert result["reasons"][0]["uid"] == "r00000"
    assert result["inference_executed"] is True
    assert result["completed_arms"] == []
    assert cap.partial_path(0).exists()
    assert not cap.journal_path(0).exists()
    assert not cap.partial_path(1).exists()
    assert not cap.journal_path(1).exists()


def test_inference_marker_is_set_only_at_the_forward_call(cap):
    marker = runner.InferenceState()
    seen = []

    class Recorder(torch.nn.Module):
        head = types.SimpleNamespace(out_features=260)

        def forward(self, value):
            seen.append(marker.executed)
            return torch.zeros((1, 4, 260), dtype=torch.float32)

    path = cap.image_path(0)
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        mode, fmt = image.mode, image.format
    binding = {"uid": "r00000", "index": 0, "book": "book-a",
               "source_path": str(path), "raw_sha256": _file_sha(path),
               "width": width, "height": height, "mode": mode, "format": fmt}
    expected = {"uid": "r00000", "index": 0, "raw_sha256": _file_sha(path),
                "width": width, "height": height, "mode": mode, "format": fmt}
    assert marker.executed is False
    row = runner._capture_row(Recorder(), list(build_charset()), binding,
                              expected, cap.card["serving"], marker)
    assert seen == [True]
    assert marker.executed is True
    assert row["logits_finite"] is True


def test_run_without_go_exits_three_before_evidence(cap, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("image read")

    monkeypatch.setattr(runner, "_validate_images", forbidden)
    code, out, err = _up(capsys, cap)
    assert code == 3
    assert not cap.output_root.exists()


def test_corrupt_preflight_json_exits_three_before_inference(
        cap, monkeypatch, capsys):
    def forbidden_collect(*args, **kwargs):
        raise AssertionError("evidence read")

    def forbidden_forward(self, value):
        raise AssertionError("inference")

    assert _preflight(capsys, cap)[0] == 0
    assert cap.preflight_doc()["status"] == "GO"
    cap.preflight_path().write_text('{"status": "GO",,}', encoding="utf-8")
    corrupt_bytes = cap.preflight_path().read_bytes()
    monkeypatch.setattr(runner, "_collect_evidence", forbidden_collect)
    monkeypatch.setattr(HrnetCtcRecogniser, "forward", forbidden_forward)
    code, out, err = _up(capsys, cap)
    assert code == 3
    assert json.loads(err) == {
        "status": "ERROR",
        "error": {"code": "PREFLIGHT_MISMATCH",
                  "path": str(cap.preflight_path())},
    }
    assert out == ""
    assert cap.preflight_path().read_bytes() == corrupt_bytes
    assert not (cap.output_root / "result.json").exists()
    assert not cap.partial_path(0).exists()
    assert not cap.journal_path(0).exists()
    assert not cap.partial_path(1).exists()
    assert not cap.journal_path(1).exists()
    assert sorted(item.name for item in cap.output_root.iterdir()) == [
        "preflight.json"]


def test_run_revalidation_catches_checkpoint_drift(cap, capsys):
    assert _preflight(capsys, cap)[0] == 0
    cap.mutate_checkpoint_file(1, b"drifted checkpoint")
    code, out, err = _up(capsys, cap)
    assert code == 5
    result = cap.result_doc()
    assert result["status"] == "INVALID"
    assert result["inference_executed"] is False
    assert not cap.partial_path(0).exists()
    assert not cap.journal_path(0).exists()


def test_run_refuses_preexisting_journal(cap, capsys):
    assert _preflight(capsys, cap)[0] == 0
    cap.journal_path(0).write_text("", encoding="utf-8")
    code, out, err = _up(capsys, cap)
    assert code == 4
    assert not (cap.output_root / "result.json").exists()


def test_cross_arm_validation_detects_drift(cap, monkeypatch, capsys):
    assert _preflight(capsys, cap)[0] == 0
    _forward_spy(monkeypatch)
    assert _up(capsys, cap)[0] == 0
    first = runner._read_journal(cap.journal_path(0))
    second = runner._read_journal(cap.journal_path(1))
    tampered_rows = [dict(row) for row in first[1]]
    tampered_rows[0]["tensor_sha256"] = "5" * 64
    with pytest.raises(runner.RuntimeFailure) as error:
        runner._validate_cross_arm((first[0], tampered_rows, first[2]), second)
    assert error.value.code == "CROSS_ARM_TENSOR"
    bad_header = dict(second[0])
    bad_header["serving_config_digest"] = "6" * 64
    with pytest.raises(runner.RuntimeFailure) as error:
        runner._validate_cross_arm(first, (bad_header, second[1], second[2]))
    assert error.value.code == "CROSS_ARM_CONFIG"
    with pytest.raises(runner.RuntimeFailure) as error:
        runner._validate_cross_arm(first, (second[0], second[1][:2], second[2]))
    assert error.value.code == "CROSS_ARM_ROW_COUNT"


def test_journal_row_hash_chain_is_deterministic_and_excludes_elapsed(
        cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)
    assert _preflight(capsys, cap)[0] == 0
    assert _up(capsys, cap)[0] == 0
    _header, rows, trailer = runner._read_journal(cap.journal_path(0))
    chain = "0" * 64
    for row in rows:
        assert runner._row_hash(row) == row["row_sha256"]
        chain = runner._row_chain(chain, row["row_sha256"])
    assert chain == trailer["row_hash_chain"]
    mutated = dict(rows[0])
    mutated["elapsed_ms"] = mutated["elapsed_ms"] + 1000.0
    assert runner._row_hash(mutated) == rows[0]["row_sha256"]
    assert "created_at_utc" not in runner._ROW_HASH_KEYS


# --------------------------------------------------------------------------
# Extra integrity coverage required by the review corrections
# --------------------------------------------------------------------------


def test_journal_promotion_is_no_clobber(tmp_path):
    partial = tmp_path / "arm.jsonl.partial"
    final = tmp_path / "arm.jsonl"
    partial.write_bytes(b"partial bytes")
    final.write_bytes(b"final bytes")
    with pytest.raises(runner.OutputConflictError) as error:
        runner._promote_journal(partial, final)
    assert error.value.code == "JOURNAL_EXISTS"
    assert partial.read_bytes() == b"partial bytes"
    assert final.read_bytes() == b"final bytes"


def test_image_observation_reads_bytes_once(cap, monkeypatch):
    path = cap.image_path(0)
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        mode, fmt = image.mode, image.format
    expected = {"uid": "r00000", "index": 0, "raw_sha256": _file_sha(path),
                "width": width, "height": height, "mode": mode, "format": fmt}
    real = runner._read_regular_file
    calls = {"count": 0}

    def counting(target, **kwargs):
        calls["count"] += 1
        return real(target, **kwargs)

    monkeypatch.setattr(runner, "_read_regular_file", counting)
    image = runner._load_image_for_observation(path, expected)
    image.close()
    assert calls["count"] == 1


def test_card_parent_symlink_is_rejected(cap, capsys):
    real = cap.research / "card-real"
    real.mkdir()
    link = cap.research / "card-link"
    link.symlink_to(real, target_is_directory=True)
    shutil.move(cap.card_path, real / "card.json")
    shutil.move(Path(str(cap.card_path) + ".sha256"),
                real / "card.json.sha256")
    cap.anchor["capture_contract"]["card_path"] = str(link / "card.json")
    cap.save_anchor()
    code, out, err = _run(capsys, "preflight", "--card",
                          str(link / "card.json"))
    assert code == 2
    assert "CARD_SYMLINK" in err


def test_output_root_under_data_is_rejected(cap, capsys):
    cap.card["output"]["root"] = str(cap.repo / "data" / "capture-output")
    cap.refresh()
    code, out, err = _preflight(capsys, cap)
    assert code == 2
    assert "OUTPUT_ROOT_FORBIDDEN" in err


def test_cross_arm_uid_and_image_drift_are_detected(cap, monkeypatch, capsys):
    assert _preflight(capsys, cap)[0] == 0
    _forward_spy(monkeypatch)
    assert _up(capsys, cap)[0] == 0
    first = runner._read_journal(cap.journal_path(0))
    second = runner._read_journal(cap.journal_path(1))
    rows = [dict(row) for row in first[1]]
    rows[0]["uid"] = "r99999"
    with pytest.raises(runner.RuntimeFailure) as error:
        runner._validate_cross_arm((first[0], rows, first[2]), second)
    assert error.value.code == "CROSS_ARM_UID"
    rows = [dict(row) for row in first[1]]
    rows[0]["image_sha256"] = "7" * 64
    with pytest.raises(runner.RuntimeFailure) as error:
        runner._validate_cross_arm((first[0], rows, first[2]), second)
    assert error.value.code == "CROSS_ARM_IMAGE"


def test_serving_digest_excludes_arm_identity(cap, capsys):
    assert _preflight(capsys, cap)[0] == 0
    document = cap.preflight_doc()
    rendered = json.dumps(document["serving_config"], ensure_ascii=False)
    assert "base_print_v5_22000" not in rendered
    assert "print_pro" not in rendered
    assert "680997a536c16a4bd9388deac2d03f480bc7b4372e6bb3e3ef416cb1189c883a" not in rendered
    expected = _sha256(_canonical(document["serving_config"]))
    assert document["serving_config_digest"] == expected


def test_wide_line_tensor_geometry_and_logits_metadata(cap, monkeypatch, capsys):
    _forward_spy(monkeypatch)
    assert _preflight(capsys, cap)[0] == 0
    assert _up(capsys, cap)[0] == 0
    _header, rows, _trailer = runner._read_journal(cap.journal_path(0))
    assert all(set(row) == runner._ROW_KEYS for row in rows)
    assert rows[1]["image_width"] == 2000
    assert rows[1]["tensor_shape"] == [1, 32, 800]
    assert rows[1]["logits_shape"] == [1, 4, 260]
    assert rows[1]["logits_dtype"] == "torch.float32"
    assert rows[1]["logits_finite"] is True
    serialized = cap.journal_path(0).read_text(encoding="utf-8")
    assert '"logits":' not in serialized
    assert '"tensor":' not in serialized