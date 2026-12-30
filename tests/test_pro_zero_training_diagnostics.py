"""Focused synthetic tests for scripts/pro_zero_training_diagnostics.py.

Every fixture is generated here in a temporary directory: no test reads or
writes data/, logs/, any retained result, or changes a production scorer or
normalizer. The runner is loaded from scripts/ by path, as the CLI would be.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "pro_zero_training_diagnostics.py"
SCORER = ROOT / "src" / "qalam_ocr" / "metrics.py"
NORMALIZER = ROOT / "src" / "qalam_ocr" / "normalization.py"
TEST_FILE = ROOT / "tests" / "test_pro_zero_training_diagnostics.py"


def load_runner() -> ModuleType:
    cached = sys.modules.get("pro_zero_training_diagnostics")
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("pro_zero_training_diagnostics", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


diag = load_runner()
INVARIANTS = dict(diag.DEFAULT_GLOBAL_INVARIANTS)

REF_ONE = "".join(chr(c) for c in (0x06A9, 0x062A, 0x0627, 0x0628))  # kitab
REF_TWO = "".join(chr(c) for c in (0x0633, 0x0644, 0x0627, 0x0645))  # salam
BASE_ONE = "".join(chr(c) for c in (0x06A9, 0x062A, 0x0628))  # kitb (one deletion)
BASE_TWO = "".join(chr(c) for c in (0x0633, 0x0644, 0x0645))  # slm (one deletion)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def write_png(path: Path, pixels: np.ndarray, **kwargs: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="L").save(path, **kwargs)
    return path


def operand_args(test_id: str, results: Path, work: Path) -> list[str]:
    if test_id == "z0":
        return ["--regenerated-root", str(work / "regen"), "--conversion-summary",
                str(work / "conversion.json"), "--z4-result", str(results / "z4.json")]
    if test_id in {"z2", "z3"}:
        return ["--z0-result", str(results / "z0.json")]
    if test_id == "z5":
        return ["--z0-result", str(results / "z0.json"), "--z4-result",
                str(results / "z4.json")]
    return []


def card_command(card: Path, output: Path, test_id: str, work: Path, results: Path) -> str:
    parts = ["../.venv/bin/python", "scripts/pro_zero_training_diagnostics.py", test_id,
             "--run-card", str(card), "--output", str(output),
             *operand_args(test_id, results, work)]
    return " ".join(parts)


def chain_argv(test_id: str, card: Path, results: Path, work: Path) -> list[str]:
    return [test_id, "--run-card", str(card), "--output", str(results / f"{test_id}.json"),
            *operand_args(test_id, results, work)]


def card_entry(card: Path, output: Path, test_id: str, work: Path, results: Path,
               inputs: list[Path]) -> dict[str, object]:
    return {
        "test_id": test_id,
        "preregistered": True,
        "comparison": "synthetic smoke comparison",
        "kill_rules": ["explicit synthetic rule"],
        "inputs": [{"path": str(path), "sha256": sha(path), "role": path.name}
                   for path in inputs],
        "output": str(output),
        "command": card_command(card, output, test_id, work, results),
        "fresh_inference": False,
    }


def make_workspace(tmp: Path, valid_uids: int = 2) -> Path:
    """A tiny retained-shaped corpus, correct historical reports and a full card."""
    assert valid_uids == 2
    work = tmp / "work"
    data = work / "data"
    results = work / "research"
    regen = work / "regen"
    images = [f"book_a/p{index}_L001.png" for index in range(2)]
    references = [REF_ONE, REF_TWO]
    base = [BASE_ONE, BASE_TWO]
    pro = list(references)
    pixels = np.zeros((4, 6), dtype=np.uint8)
    for image, text in zip(images, references, strict=True):
        write_png(regen / image, pixels)
        write_png(data / "alto-ref" / image, pixels)
        (regen / image).with_suffix(".txt").write_text(text, encoding="utf-8")
    val = write_jsonl(data / "val.jsonl", [{"image": image, "text": text}
                                            for image, text in zip(images, references,
                                                                   strict=True)])
    evaluated = write_jsonl(data / "val-eval.jsonl",
                            [{"uid": f"r{index:05d}", "image": image, "reference": text}
                             for index, (image, text) in enumerate(zip(images, references,
                                                                       strict=True))])
    journal_base = write_jsonl(data / "journal-base.jsonl",
                               [{"uid": f"r{index:05d}", "text": text}
                                for index, text in enumerate(base)])
    journal_pro = write_jsonl(data / "journal-pro.jsonl",
                              [{"uid": f"r{index:05d}", "text": text}
                               for index, text in enumerate(pro)])
    jugaad = data / "kaggle-push" / "jugaad-lines"
    alto = data / "alto-ref"
    roots = {
        "amrul_lughat_1891": jugaad,
        "azad_naseehat_1917": jugaad,
        "darbar_e_akbari_1922": jugaad,
        "fasana_ajaib_1864": alto,
    }
    for book, root in roots.items():
        target = root / book / "line.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(REF_ONE, encoding="utf-8")
    conversion_summary = write_json(work / "conversion.json", {
        "books": 3, "pages": 173, "lines_seen": 1500, "lines_written": 1064,
        "mean_text_chars": 12.0, "line_skips": {}, "page_skips": {}})
    cases = diag.load_cases(val, evaluated, {"base": journal_base, "pro": journal_pro},
                            expected_rows=valid_uids)
    built = {arm: diag.reproduction(cases, arm) for arm in ("base", "pro")}
    exact = {arm: {name: getattr(built[arm].pooled, name) for name in diag.PRO_MICRO_FIELDS}
             for arm in ("base", "pro")}
    base_block, pro_block = built["base"].block, built["pro"].block
    base_owned = {"macro_cer": round(100.0 * base_block.cer, 2),
                  "macro_wer": round(100.0 * base_block.wer, 2),
                  "len_ratio": round(base_block.len_ratio, 3)}
    pro_owned = {"macro_cer": round(100.0 * pro_block.cer, 2),
                 "macro_wer": round(100.0 * pro_block.wer, 2)}
    delta = (built["pro"].pooled.mean_line_cer - built["base"].pooled.mean_line_cer)
    paired = {"mean_delta_points": round(delta, 4)}
    pro_print = write_json(data / "pro-print.json", {
        "base": exact["base"], "pro": exact["pro"],
        "eval": {"base": {"blocks": len(cases), "macro_cer": base_owned["macro_cer"],
                          "macro_wer": base_owned["macro_wer"]},
                 "pro": {"blocks": len(cases), **pro_owned}},
        "paired_bootstrap": paired})
    base_json = write_json(data / "base.json", {"blocks": len(cases), **base_owned})
    per_book = {}
    for book, score in built["base"].by_book.items():
        per_book[book] = {"base_micro_cer": score.micro_cer,
                          "pro_micro_cer": built["pro"].by_book[book].micro_cer}
    per_book_path = write_json(data / "per-book.json", per_book)
    sequence = [0, 5, 5, 2, 0, 7, 7]
    logits = np.full((len(sequence), 182), -9.0)
    logits[np.arange(len(sequence)), sequence] = 0.0
    old = work / "old-logits"
    old.mkdir(parents=True, exist_ok=True)
    npz = old / "logits.npz"
    np.savez(npz, **{f"logits_{index}": logits for index in range(11)})
    index = write_json(old / "index.json", [{"i": position, "split": "old",
                                             "text": "synthetic", "greedy": "synthetic"}
                                            for position in range(11)])
    fields = {
        "canonical_dir": str(results),
        "val_jsonl": str(val),
        "val_eval_jsonl": str(evaluated),
        "journal_base_jsonl": str(journal_base),
        "journal_pro_jsonl": str(journal_pro),
        "train_roots": {book: str(root) for book, root in roots.items()},
        "valid_uids": valid_uids,
        "pro_print_json": str(pro_print),
        "per_book_validation_json": str(per_book_path),
        "owned_eval_json": str(base_json),
        "logits_npz": str(npz),
        "logits_index_json": str(index),
        "regenerated_root": str(regen),
        "conversion_summary": str(conversion_summary),
        "conversion": {
            "command": "PYTHONPATH=src ../.venv/bin/python kaggle/alto_lines.py "
                       f"--repo-root {data / 'alto-src'} --out {regen} "
                       "--max-books 9 --max-pages-per-book 120",
            "repo_root": str(data / "alto-src"),
            "out": str(regen),
            "max_books": 9,
            "max_pages_per_book": 120,
        },
    }
    card_path = work / "card.json"
    inputs = {
        "z1": [val, evaluated],
        "z4": [val, evaluated],
        # The conversion summary is produced after the card is minted, so it is an
        # operand hashed at runtime, never a declared run-card input.
        "z0": [val, evaluated, pro_print, per_book_path, base_json],
        "z2": [val, evaluated, npz, index],
        "z3": [val, evaluated],
        "z5": [val, evaluated],
    }
    card: dict[str, object] = {
        "schema_version": "1", "run_id": "pytest-synthetic",
        "created_utc": "2026-12-07T00:00:00Z",
        "global_invariants": dict(INVARIANTS),
        "source_files": {str(RUNNER): sha(RUNNER), str(SCORER): sha(SCORER),
                         str(NORMALIZER): sha(NORMALIZER)},
        **fields,
        "tests": [card_entry(card_path, results / f"{test_id}.json", test_id, work,
                             results, inputs[test_id])
                  for test_id in diag.TEST_ORDER],
    }
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
    return card_path


@pytest.fixture()
def card(tmp_path: Path) -> Path:
    return make_workspace(tmp_path)


def load(card: Path, test_id: str | None = None) -> diag.RunCard:
    return diag.load_run_card(card, test_id or "z1")


def rewrite(card: Path, change) -> Path:
    document = json.loads(card.read_text(encoding="utf-8"))
    change(document)
    card.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return card


# 1. Run-card contract: exact six tests, invariants, source files, hashes, no overwrite.

def test_card_requires_header_and_entry_fields(card: Path) -> None:
    load(card)
    for key in diag.HEADER_KEYS:
        broken = rewrite(card, lambda doc, key=key: doc.pop(key))
        with pytest.raises(diag.RunCardError):
            load(broken)
        make_workspace(card.parent.parent)
    for key in diag.ENTRY_KEYS:
        broken = rewrite(card, lambda doc, key=key: doc["tests"][0].pop(key))
        with pytest.raises(diag.RunCardError):
            load(broken)
        make_workspace(card.parent.parent)


def test_card_requires_exactly_six_tests_and_every_invariant(card: Path) -> None:
    partial = rewrite(card, lambda doc: doc["tests"].pop())
    with pytest.raises(diag.RunCardError, match="exactly"):
        load(partial, "z1")
    make_workspace(card.parent.parent)
    missing = rewrite(card, lambda doc: doc["global_invariants"].pop("no_network"))
    assert any("no_network" in fault for fault in diag.invariant_kills(
        json.loads(missing.read_text(encoding="utf-8"))["global_invariants"]))
    output = missing.parent / "research" / "z1.json"
    assert diag.main(["z1", "--run-card", str(missing), "--output", str(output)]) == 2
    assert not output.exists()


def test_card_requires_preregistration_output_and_freshness(card: Path) -> None:
    load(card)
    not_preregistered = rewrite(card, lambda doc: doc["tests"][0].update({"preregistered": False}))
    with pytest.raises(diag.RunCardError, match="preregistered"):
        load(not_preregistered)
    make_workspace(card.parent.parent)
    wrong = rewrite(card, lambda doc: doc["tests"][0].update({"output": "elsewhere.json"}))
    with pytest.raises(diag.RunCardError, match="pre-registered output"):
        diag.check_output(load(wrong), card.parent / "research" / "z1.json")
    make_workspace(card.parent.parent)
    duplicate = rewrite(card, lambda doc: doc["tests"].append(dict(doc["tests"][0])))
    with pytest.raises(diag.RunCardError, match="duplicate"):
        load(duplicate)
    make_workspace(card.parent.parent)
    fresh = rewrite(card, lambda doc: doc["tests"][0].update({"fresh_inference": True}))
    args = diag.parse_args(["z1", "--run-card", str(fresh),
                            "--output", str(fresh.parent / "research" / "z1.json")])
    assert any("fresh-inference" in fault for fault in diag.command_faults(load(fresh), args))


def test_source_files_are_verified_path_hash_records(card: Path) -> None:
    parsed = load(card)
    assert {Path(row["path"]) for row in parsed.sources} >= {RUNNER, SCORER, NORMALIZER}
    drifted = rewrite(card, lambda doc: doc["source_files"].update({str(RUNNER): "0" * 64}))
    with pytest.raises(diag.InputHashError, match="source SHA256"):
        load(drifted)
    make_workspace(card.parent.parent)
    malformed = rewrite(card, lambda doc: doc["source_files"].update({str(RUNNER): 7}))
    with pytest.raises(diag.RunCardError, match="source_files"):
        load(malformed)
    make_workspace(card.parent.parent)
    missing = rewrite(card, lambda doc: doc["source_files"].update(
        {str(card.parent / "gone.py"): "1" * 64}))
    with pytest.raises(diag.InputHashError, match="missing"):
        load(missing)


def test_input_hash_mismatch_and_missing_input(card: Path) -> None:
    verified = diag.verify_inputs(load(card))
    assert len(verified) == 2 and all(diag.is_sha256(row["sha256"]) for row in verified)
    drifted = rewrite(card, lambda doc: doc["tests"][0]["inputs"][0].update({"sha256": "0" * 64}))
    with pytest.raises(diag.InputHashError, match="SHA256 mismatch"):
        diag.verify_inputs(load(drifted))
    make_workspace(card.parent.parent)
    removed = rewrite(card, lambda doc: doc["tests"][0]["inputs"].append(
        {"path": str(card.parent / "missing.jsonl"), "sha256": "1" * 64, "role": "gone"}))
    with pytest.raises(diag.InputHashError, match="missing declared input"):
        diag.verify_inputs(load(removed))


def test_output_is_never_overwritten(card: Path) -> None:
    work, results = card.parent, card.parent / "research" / "z1.json"
    assert str(diag.check_output(load(card), results)) == str(results)
    assert diag.main(chain_argv("z1", card, work / "research", work)) == 0
    written = results.read_text(encoding="utf-8")
    assert json.loads(written)["test_id"] == "z1"
    assert diag.main(chain_argv("z1", card, work / "research", work)) == 4
    assert results.read_text(encoding="utf-8") == written
    with pytest.raises(FileExistsError):
        diag.atomic_write_json_new(results, {"again": True})
    replacement = work / "fresh.json"
    diag.atomic_write_json_new(replacement, {"once": True})
    assert json.loads(replacement.read_text(encoding="utf-8")) == {"once": True}


def test_run_card_violation_writes_nothing(card: Path) -> None:
    broken = rewrite(card, lambda doc: doc.update({"global_invariants": {}}))
    output = broken.parent / "research" / "z1.json"
    assert diag.main(["z1", "--run-card", str(broken), "--output", str(output)]) == 2
    assert not output.exists()


def test_command_must_match_the_actual_invocation(card: Path) -> None:
    results = card.parent / "research"
    args = diag.parse_args(["z1", "--run-card", str(card),
                            "--output", str(results / "z1.json")])
    assert diag.command_faults(load(card), args) == []
    original = load(card).entry.command
    with_env = rewrite(card, lambda doc: doc["tests"][0].update(
        {"command": "PYTHONPATH=src " + original}))
    assert diag.command_faults(load(with_env), args) == []
    make_workspace(card.parent.parent)
    missing_flag = rewrite(card, lambda doc: doc["tests"][0].update(
        {"command": f"../.venv/bin/python scripts/pro_zero_training_diagnostics.py z1 "
                    f"--run-card {card}"}))
    assert any("--output" in fault for fault in diag.command_faults(load(missing_flag), args))
    make_workspace(card.parent.parent)
    driver = rewrite(card, lambda doc: doc["tests"][0].update(
        {"command": f"../.venv/bin/python kaggle/owned_eval.py z1 --run-card {card} "
                    f"--output {results / 'z1.json'}"}))
    assert any("not the diagnostics runner" in fault
               for fault in diag.command_faults(load(driver), args))
    make_workspace(card.parent.parent)
    extra = rewrite(card, lambda doc: doc["tests"][0].update(
        {"command": original + " --regenerated-root /tmp/elsewhere"}))
    assert any("unrequested flag" in fault for fault in diag.command_faults(load(extra), args))
    make_workspace(card.parent.parent)
    z0_args = diag.parse_args(["z0", "--run-card", str(card),
                               "--output", str(results / "z0.json"),
                               "--regenerated-root", str(card.parent / "regen"),
                               "--conversion-summary", str(card.parent / "conversion.json"),
                               "--z4-result", str(results / "z4.json")])
    assert diag.command_faults(load(card, "z0"), z0_args) == []
    def break_operand(doc: dict[str, object]) -> None:
        entry = doc["tests"][2]
        entry["command"] = entry["command"].replace(
            str(card.parent / "conversion.json"), str(card.parent / "other.json"))

    wrong_operand = rewrite(card, break_operand)
    assert any("--conversion-summary" in fault
               for fault in diag.command_faults(load(wrong_operand, "z0"), z0_args))


# 2-3. Identity/NFC/EVAL transforms, inventories, semantic deletion, sequential replays.

def test_identity_is_untouched_text_and_nfc_is_canonical() -> None:
    composed = "\u0622"
    decomposed = unicodedata.normalize("NFD", composed)
    assert len(decomposed) == 2
    assert diag.normalize_identity(decomposed) == decomposed
    assert diag.normalize_nfc(decomposed) == composed != decomposed
    assert diag.normalize_nfc("\u0649") == "\u0649" and diag.normalize_eval("\u0649") == "\u06cc"
    arabic_heh = "\u0647"
    assert diag.normalize_identity(arabic_heh) == diag.normalize_nfc(arabic_heh) == arabic_heh
    assert diag.normalize_eval(arabic_heh) == "\u06c1"
    from qalam_ocr.normalization import RAW, normalize

    assert diag.normalize_identity("\ufeff\u0633\u0644\u0627\u0645") != normalize(
        "\ufeff\u0633\u0644\u0627\u0645", RAW)


def test_z1_fold_table_is_exactly_the_pinned_normalization_mapping() -> None:
    from qalam_ocr import normalization

    assert diag.EVAL_FOLDS == dict(normalization._ARABIC_TO_URDU)


def test_scores_distinguish_the_three_transforms() -> None:
    refs, hyps = ["\u0649 \u06a9\u062a\u0627\u0628"], ["\u06cc \u06a9\u062a\u0627\u0628"]
    identity = diag.score_with_transform(refs, hyps, diag.normalize_identity)
    nfc = diag.score_with_transform(refs, hyps, diag.normalize_nfc)
    eval_ = diag.score_with_transform(refs, hyps, diag.normalize_eval)
    assert identity.micro_cer > 0 and identity.micro_cer == nfc.micro_cer
    assert eval_.micro_cer == 0.0 == eval_.share_over_50
    composed = diag.score_with_transform(["\u0622"], [unicodedata.normalize("NFD", "\u0622")],
                                         diag.normalize_nfc)
    assert composed.micro_cer == 0.0 == composed.median_line_cer


def test_score_matches_protocol_estimands() -> None:
    protocol = diag.default_repo().protocol()
    refs, hyps = ["\u0633\u0644\u0627\u0645 \u062f\u0646\u06cc\u0627", ""], [
        "\u0633\u0644\u0627\u0645 \u062f\u0646\u0628\u0627", "x"]
    expected = protocol.score(refs, hyps)
    scored = diag.score_with_transform(refs, hyps, diag.normalize_eval)
    for name in ("micro_cer", "micro_wer", "median_line_cer", "mean_line_cer",
                 "share_over_50"):
        assert scored.__dict__[name] == pytest.approx(expected[name], abs=1e-12)


def test_inventory_is_exact_and_deterministic() -> None:
    raw = "a\u200cb \u0640\u062a\u0627\u0628"
    rows = diag.codepoint_inventory(raw, diag.normalize_eval(raw))
    assert {row["key"] for row in rows} == {"delete:\u200c->", "delete:\u0640->"}
    assert {tuple(row["before_codepoints"]) for row in rows} == {("U+200C",), ("U+0640",)}
    assert {row["before_names"][0] for row in rows} == {"ZERO WIDTH NON-JOINER",
                                                       "ARABIC TATWEEL"}
    assert rows == diag.codepoint_inventory(raw, diag.normalize_eval(raw))
    decomposed = unicodedata.normalize("NFD", "\u0622")
    nfc_rows = diag.codepoint_inventory(decomposed, diag.normalize_nfc(decomposed))
    assert nfc_rows[0]["classification"] == "nfc_canonical_composition"
    presentation = "\ufef1"
    eval_rows = diag.codepoint_inventory(presentation, diag.normalize_eval(presentation))
    assert eval_rows[0]["classification"] == "documented_eval_fold"


def test_character_inventory_counts_raw_and_transformed() -> None:
    marks = "".join(chr(code) for code in (0x06F1, 0x06F2, 0x06F3))
    report = diag.character_inventory([marks, "abc"], ["r00000", "r00001"],
                                      diag.normalize_eval)
    digit_rows = [row for row in report["classes"] if row["label"].startswith("digit_style_")]
    assert digit_rows and len(digit_rows) == 3
    assert sum(row["raw_occurrences"] for row in digit_rows) == len(marks)
    heh = [row for row in report["classes"] if row["label"] == "do_chashmi_heh"]
    assert heh and heh[0]["raw_occurrences"] == 0
    assert {row["codepoint"] for row in report["bidi_controls"]} >= {"U+200E", "U+061C"}


def test_deleted_meaningful_characters_are_kills() -> None:
    deleted = diag.kill_semantic_deletion("\u0633\u0644\u0627\u0645", "\u0633\u0644\u0645",
                                          "reference/r00000")
    assert deleted and any("transform deleted U+0627" in fault for fault in deleted)
    for before, after in (("a1", "a"), ("a\u06d4", "a"), ("abc", "ac")):
        assert diag.kill_semantic_deletion(before, after, "x")
    assert diag.kill_semantic_deletion("\u0633\u0644\u0627\u0645", "\u0633\u0644\u0627\u0645",
                                       "reference/r00000") == []
    assert diag.kill_semantic_deletion("abc", diag.normalize_identity("abc"), "x") == []


def test_removed_bidi_or_joiner_is_a_kill() -> None:
    for control in ("\u200c", "\u200d", "\u200e", "\u061c"):
        faults = diag.kill_semantic_deletion(f"a{control}b", "ab", "eval/r00000")
        assert any("bidi/joiner" in fault for fault in faults)


def test_tatweel_and_whitespace_repair_are_not_semantic_deletions() -> None:
    assert diag.kill_semantic_deletion("a  b", "a b", "eval/r00000") == []
    assert diag.kill_semantic_deletion("  a\tb  ", "a b", "eval/r00000") == []
    tatweel = "\u062a\u0640\u0627\u0628"
    assert diag.kill_semantic_deletion(tatweel, diag.normalize_eval(tatweel),
                                       "eval/r00000") == []
    presentation = "\ufef1"
    assert diag.kill_semantic_deletion(presentation, diag.normalize_eval(presentation),
                                       "eval/r00000") == []


def test_stage_attribution_is_sequential_and_replays_eval() -> None:
    text = "\ufef1"  # NFKC produces ARABIC YEH, which only then folds to URDU YEH.
    report = diag.stage_attribution([text])
    assert report["final_replay_equals_eval"] is True
    assert report["mismatched_lines"] == 0
    assert report["stages"]["nfkc_unfold"]["changed_lines"] == 1
    assert report["stages"]["arabic_variant_folds"]["changed_lines"] == 1
    assert list(report["stages"]) == [name for name, _ in diag.named_stages()]
    repaired = diag.stage_attribution(["a  \u0640b"])
    assert repaired["stages"]["tatweel_removal"]["changed_lines"] == 1
    assert repaired["stages"]["whitespace_repair"]["changed_lines"] == 1
    assert repaired["final_replay_equals_eval"] is True


def test_val_reference_mismatch_is_a_z1_kill(card: Path) -> None:
    document = json.loads(card.read_text(encoding="utf-8"))
    data = Path(document["val_jsonl"])
    write_jsonl(data, [{"image": "fasana_ajaib_1864/p1_L001.png", "text": "different"},
                       {"image": "vqait_e_hind_1864/p2_L001.png", "text": "changed"}])
    document["tests"][0]["inputs"][0]["sha256"] = sha(data)
    card.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    result = diag.run_z1(load(card))
    assert result["status"] == "kill"
    assert any("val_reference_or_journal_integrity" in rule
               for rule in result["kill_rules_fired"])
    assert result["data"]["rows"] == 0


# 4. Charset contract, exact .strip() filter, partial removals and split train roots.

def test_charset_contract_is_260_classes() -> None:
    charset = diag.build_charset_list()
    faults, report = diag.audit_charset(charset)
    assert faults == []
    assert report["classes"] == 260 and report["unique"] == 260
    assert report["blank_at_zero"] and report["unknown_sentinels"] == []
    assert report["space_index"] == 1
    extra = [*charset, "Z"]
    assert any("expected 260" in fault for fault in diag.audit_charset(extra)[0])
    with_unknown = [charset[0], "<unk>", *charset[1:]]
    assert any("unknown sentinel" in fault for fault in diag.audit_charset(with_unknown)[0])
    assert diag.charset_index(charset)[charset[1]] == 1


def test_model_target_is_strip_then_exact_filter() -> None:
    index = diag.charset_index(diag.build_charset_list())
    expected = [index[chr(code)] for code in (0x06A9, 0x062A, 0x0627, 0x0628)]
    raw = "  " + "".join(chr(code) for code in (0x06A9, 0x062A, 0x0627, 0x0628)) + "\t"
    assert diag.model_target(raw, index) == expected
    assert diag.model_target("a\u00a0", index) == []
    emoji = "\U0001F600"
    line = diag.audit_target("x", " " + chr(0x06A9) + emoji, index)
    assert line["strip_removed"] == 1 and line["filter_removed"] == 1
    assert line["oov"] == {"U+1F600": 1}
    assert line["oov_reasons"] == {"letter_or_punctuation": 1}


def test_filter_removed_ids_cover_partial_stripping() -> None:
    index = diag.charset_index(diag.build_charset_list())
    blank_line = "abc"
    keep_line = "".join(chr(c) for c in (0x06A9, 0x062A, 0x0627, 0x0628))
    partial = keep_line + "\U0001F600"
    report = diag.aggregate([diag.audit_target("x0", blank_line, index),
                             diag.audit_target("x1", keep_line, index),
                             diag.audit_target("x2", partial, index)])
    assert report["filter_removed_ids"] == ["x0", "x2"]
    assert report["filter_removed_chars"] == 4
    assert report["empty_ids"]["model_target"] == ["x0"]
    assert report["nonempty_to_empty"] is True
    coverage = diag.TRAIN_COVERAGE
    assert (coverage["books"], coverage["rows"]) == (4, 1064)
    assert (coverage["expected_books"], coverage["expected_rows"]) == (6, 5196)
    assert coverage["partial"] is True and coverage["missing_books"] == list(
        diag.MISSING_TRAIN_BOOKS)


def test_partial_filter_removal_is_a_z4_kill(card: Path) -> None:
    results = card.parent / "research"
    assert diag.main(chain_argv("z1", card, results, card.parent)) == 0
    train = card.parent / "data" / "kaggle-push" / "jugaad-lines" / \
        "azad_naseehat_1917" / "line.txt"
    train.write_text(REF_ONE + "\U0001F600", encoding="utf-8")
    assert diag.main(chain_argv("z4", card, results, card.parent)) == 0
    result = json.loads((results / "z4.json").read_text(encoding="utf-8"))
    assert result["status"] == "kill"
    assert result["data"]["train"]["azad_naseehat_1917"]["filter_removed_ids"] == [
        "azad_naseehat_1917/line.txt"]
    assert any("azad_naseehat_1917/line.txt" in rule
               for rule in result["kill_rules_fired"])


def test_train_roots_are_split_per_book_and_ids_are_traceable(card: Path) -> None:
    results = card.parent / "research"
    assert diag.main(chain_argv("z1", card, results, card.parent)) == 0
    result = diag.run_z4(load(card, "z4"))
    train = result["data"]["train"]
    assert set(train) == set(diag.TRAIN_BOOKS)
    assert "azad_naseehat_1917" in train and "azad_nasehehat_1917" not in train
    assert train["azad_naseehat_1917"]["root"].endswith("jugaad-lines")
    assert train["fasana_ajaib_1864"]["root"].endswith("alto-ref")
    assert train["azad_naseehat_1917"]["rows"] == 1
    assert result["status"] == "pass"
    document = json.loads(card.read_text(encoding="utf-8"))
    del document["train_roots"]["azad_naseehat_1917"]
    broken = card.parent / "broken-card.json"
    broken.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(diag.RunCardError, match="train_roots"):
        diag.train_roots(diag.load_run_card(broken, "z4"))


def test_prior_z1_kill_cannot_yield_z4_pass(card: Path) -> None:
    results = card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "z1.json", {
        "status": "kill", "kill_rules_fired": ["z1_kill: synthetic normalization kill"],
        "run_card_sha256": sha(card)})
    result = diag.run_z4(load(card, "z4"))
    assert result["status"] == "kill"
    assert result["interpretation_allowed"] is False
    assert "z1_kill: synthetic normalization kill" in result["kill_rules_fired"]
    assert result["data"]["recognizer_error_interpretation_allowed"] is False


def test_uid_order_and_duplicates_are_rejected(card: Path) -> None:
    data = Path(json.loads(card.read_text(encoding="utf-8"))["val_jsonl"]).parent
    journals = {"base": data / "journal-base.jsonl", "pro": data / "journal-pro.jsonl"}
    images = ["ab/one.png", "ab/two.png"]
    texts = ["\u0627", "\u0628"]
    write_jsonl(data / "val.jsonl", [{"image": image, "text": text}
                                     for image, text in zip(images, texts, strict=True)])
    duplicated = data / "dup.jsonl"
    write_jsonl(duplicated, [{"uid": "r00000", "image": images[0], "reference": texts[0]},
                             {"uid": "r00000", "image": images[1], "reference": texts[1]}])
    with pytest.raises(ValueError, match="ordered"):
        diag.load_cases(data / "val.jsonl", duplicated, journals)
    aligned = data / "aligned.jsonl"
    write_jsonl(aligned, [{"uid": "r00000", "image": images[0], "reference": texts[0]},
                          {"uid": "r00001", "image": images[1], "reference": texts[1]}])
    with pytest.raises(ValueError, match="UID"):
        diag.load_cases(data / "val.jsonl", aligned, {"base": data / "journal-base.jsonl",
                                                      "pro": duplicated})
    cases = diag.load_cases(data / "val.jsonl", aligned, journals)
    assert [case.uid for case in cases] == ["r00000", "r00001"]
    assert {case.book for case in cases} == {"ab"}
    mismatched = data / "mismatched.jsonl"
    write_jsonl(mismatched, [{"uid": "r00000", "image": "zz/one.png", "reference": texts[0]},
                             {"uid": "r00001", "image": images[1], "reference": texts[1]}])
    with pytest.raises(ValueError, match="image"):
        diag.load_cases(data / "val.jsonl", mismatched, journals)
    retyped = data / "retyped.jsonl"
    write_jsonl(retyped, [{"uid": "r00000", "image": images[0], "reference": "xyz"},
                          {"uid": "r00001", "image": images[1], "reference": texts[1]}])
    with pytest.raises(ValueError, match="text"):
        diag.load_cases(data / "val.jsonl", retyped, journals)


def test_historical_block_scores_reproduce_owned_eval_estimands() -> None:
    from qalam_ocr.bench.stitch import block_cer
    from qalam_ocr.metrics import word_error_rate
    from qalam_ocr.normalization import JIWER_COMPAT

    refs = ["\u0633\u0644\u0627\u0645 \u062f\u0646\u06cc\u0627",
            "\u06a9\u062a\u0627\u0628 \u0645\u06cc\u06ba"]
    hyps = ["\u0633\u0644\u0627\u0645 \u062f\u0646\u0628\u0627", ""]
    block = diag.historical_block_scores(refs, hyps)
    expected_cer = 100 * sum(block_cer(ref, [hyp])["cer"]
                             for ref, hyp in zip(refs, hyps, strict=True)) / 2
    expected_wer = 100 * sum(word_error_rate(ref, hyp, JIWER_COMPAT)
                             for ref, hyp in zip(refs, hyps, strict=True)) / 2
    assert 100 * block.cer == pytest.approx(expected_cer, abs=1e-12)
    assert 100 * block.wer == pytest.approx(expected_wer, abs=1e-12)
    assert diag.historical_block_scores([""], [""]).len_ratio == 1.0


# 5. Run-card row parameter, prior chaining and exact/rounded tiers.

def test_expected_rows_defaults_to_production_and_accepts_synthetic(card: Path) -> None:
    parsed = load(card)
    assert diag.expected_rows(parsed) == 2
    document = json.loads(card.read_text(encoding="utf-8"))
    document.pop("valid_uids")
    production = card.parent / "production-card.json"
    production.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    assert diag.expected_rows(diag.load_run_card(production, "z1")) == diag.VALID_UIDS
    document["valid_uids"] = 0
    invalid = card.parent / "invalid-card.json"
    invalid.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(diag.RunCardError, match="valid_uids"):
        diag.expected_rows(diag.load_run_card(invalid, "z1"))


def test_exact_and_rounded_tiers() -> None:
    assert diag.tolerance_for(2) == pytest.approx(0.005 + 1e-12, rel=1e-12)
    assert diag.tolerance_for(4) == pytest.approx(0.00005 + 1e-12, rel=1e-12)
    assert diag.exact_faults(12.3456, 12.3456 + 1e-11, "x") == []
    assert diag.exact_faults(12.3456, 12.3456 + 1e-9, "x")
    assert diag.rounded_faults(36.2349, 36.23, 2, "macro_cer") == []
    assert diag.rounded_faults(36.2361, 36.23, 2, "macro_cer")
    assert diag.rounded_faults(0.9384, 0.938, 3, "len_ratio") == []
    assert diag.rounded_faults(0.9387, 0.938, 3, "len_ratio")
    assert diag.rounded_faults(-5.34522, -5.3452, 4, "delta") == []


def test_historical_report_nesting_and_absent_pro_len_ratio() -> None:
    cases = [diag.Case("r00000", "a/x.png", REF_ONE, REF_ONE, REF_ONE, "a")]
    rebuilt = diag.reproduction(cases, "base")
    exact = {name: getattr(rebuilt.pooled, name) for name in diag.PRO_MICRO_FIELDS}
    base_owned = {"macro_cer": 0.0, "macro_wer": 0.0, "len_ratio": 1.0}
    pro_owned = {"macro_cer": 0.0, "macro_wer": 0.0}
    pro_report = {"base": exact, "pro": exact,
                  "eval": {"base": {"macro_cer": 0.0, "macro_wer": 0.0},
                           "pro": pro_owned},
                  "paired_bootstrap": {"mean_delta_points": 0.0},
                  "mean_delta_points": 99.0}
    per_book = {"a": {"base_micro_cer": rebuilt.pooled.micro_cer,
                      "pro_micro_cer": rebuilt.pooled.micro_cer}}
    both = {"base": rebuilt, "pro": rebuilt}
    kills, absent = diag.reproduction_faults(both, pro_report, per_book, base_owned,
                                             pro_owned, pro_report["paired_bootstrap"])
    assert kills == []
    assert "owned-eval:pro.len_ratio" in absent
    kills, absent = diag.reproduction_faults(both, pro_report, per_book, base_owned,
                                             pro_owned, None)
    assert "paired_bootstrap:mean_delta_points" in absent
    assert not any("99" in item for item in absent)
    owned_off = {**pro_owned, "macro_cer": 1.5}
    kills, _ = diag.reproduction_faults(both, pro_report, per_book, base_owned,
                                        owned_off, pro_report["paired_bootstrap"])
    assert any("owned_eval:pro.macro_cer" in kill for kill in kills)


def test_prior_chain_is_fixed_and_card_hash_bound(card: Path) -> None:
    results = card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    parsed = load(card, "z4")
    assert diag.prior_path(parsed, "z1") == results / "z1.json"
    assert diag.prior_path(load(card, "z5"), "z4") == results / "z4.json"
    with pytest.raises(diag.PriorChainError, match="does not exist"):
        diag.prior_records(parsed, {"z1": diag.prior_path(parsed, "z1")})
    stale = results / "z1.json"
    stale.write_text(json.dumps({"status": "pass", "run_card_sha256": "0" * 64}),
                     encoding="utf-8")
    with pytest.raises(diag.PriorChainError, match="not the current"):
        diag.prior_records(parsed, {"z1": stale})
    stale.write_text(json.dumps({"status": "pass", "run_card_sha256": diag.sha256_file(card)}),
                     encoding="utf-8")
    records = diag.prior_records(parsed, {"z1": stale})
    assert records["run_card_sha256"] == diag.sha256_file(card)
    assert records["z1"]["sha256"] == sha(stale)
    assert set(records["z1"]) == {"test_id", "path", "sha256", "run_card_sha256"}


# 6. Raster dispositions, conversion config and EVAL length tails.

def test_decoded_pixels_equal_despite_different_bytes(tmp_path: Path) -> None:
    pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
    first = write_png(tmp_path / "a.png", pixels, compress_level=9)
    second = write_png(tmp_path / "b.png", pixels, compress_level=0)
    assert first.read_bytes() != second.read_bytes()
    assert diag.compare_raster(first, second)[0] == "pixel_equal"


def test_pixel_shape_and_missing_dispositions(tmp_path: Path) -> None:
    pixels = np.zeros((4, 6), dtype=np.uint8)
    same = write_png(tmp_path / "same.png", pixels)
    shaped = write_png(tmp_path / "shape.png", np.zeros((4, 7), dtype=np.uint8))
    darker = write_png(tmp_path / "dark.png", np.full((4, 6), 7, dtype=np.uint8))
    assert diag.compare_raster(same, same)[0] == "pixel_equal"
    assert diag.compare_raster(shaped, same)[0] == "pixel_different"
    assert diag.compare_raster(darker, same)[0] == "pixel_different"
    assert diag.compare_raster(tmp_path / "absent.png", same)[0] == "missing_regenerated"
    assert diag.compare_raster(same, tmp_path / "absent.png")[0] == "missing_comparator"


def test_text_mismatch_is_disjoint_from_pixel_equal(tmp_path: Path) -> None:
    anchor = tmp_path / "repo"
    regen = tmp_path / "regen"
    pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
    cases = [diag.Case("r00000", "book_a/a.png", REF_ONE, REF_ONE, REF_ONE, "book_a"),
             diag.Case("r00001", "book_a/b.png", REF_TWO, REF_TWO, REF_TWO, "book_a")]
    for case in cases:
        write_png(regen / "book_a" / Path(case.image).name, pixels)
        write_png(anchor / "data" / "alto-ref" / "book_a" / Path(case.image).name, pixels)
    (regen / "book_a" / "a.txt").write_text(REF_TWO, encoding="utf-8")
    (regen / "book_a" / "b.txt").write_text(REF_TWO, encoding="utf-8")
    dispositions, errors = diag.raster_audit(cases, regen, anchor)
    assert errors == []
    counts = {key: len(value) for key, value in dispositions.items()}
    assert counts["text_mismatch"] == 1 and counts["pixel_equal"] == 1
    assert sum(counts.values()) == len(cases)
    assert "r00000" in dispositions["text_mismatch"]
    assert "r00000" not in dispositions["pixel_equal"]


def test_conversion_config_and_raw_summary_are_validated(card: Path) -> None:
    parsed = load(card, "z0")
    settings = diag.conversion_settings(parsed)
    assert settings["max_books"] == 9 and settings["max_pages_per_book"] == 120
    assert settings["command"] == json.loads(card.read_text(encoding="utf-8"))[
        "conversion"]["command"]
    summary = json.loads((card.parent / "conversion.json").read_text(encoding="utf-8"))
    regenerated = Path(settings["out"])
    assert summary["books"] == 3 and summary["pages"] == 173
    assert diag.conversion_faults(settings, summary, regenerated) == []
    assert "max_books" not in summary and "max_pages" not in summary
    bad = {**summary, "books": 2, "pages": 1, "lines_written": 0}
    faults = diag.conversion_faults(settings, bad, regenerated)
    assert any("books=2" in fault for fault in faults)
    assert any("pages=1" in fault for fault in faults)
    assert any("lines_written" in fault for fault in faults)
    assert diag.conversion_faults(settings, summary, tmp := card.parent / "other-regen")
    assert not tmp.exists()


@pytest.mark.parametrize("command", [None, "", "   ", 7])
def test_conversion_command_must_be_present_and_non_empty(card: Path,
                                                          command: object) -> None:
    def change(doc: dict[str, object]) -> None:
        conversion = doc["conversion"]
        assert isinstance(conversion, dict)
        if command is None:
            conversion.pop("command")
        else:
            conversion["command"] = command

    broken = rewrite(card, change)
    with pytest.raises(diag.RunCardError, match="conversion.command"):
        diag.conversion_settings(load(broken, "z0"))


@pytest.mark.parametrize(("name", "content"), [
    ("missing", None), ("malformed", "{not-json"), ("non_object", "[]")])
def test_z0_unusable_conversion_summary_is_persisted_blocked(
        tmp_path: Path, name: str, content: str | None) -> None:
    card = make_workspace(tmp_path)
    work, results = card.parent, card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    summary = work / "conversion.json"
    if content is None:
        summary.unlink()
    else:
        summary.write_text(content, encoding="utf-8")
    write_json(results / "z4.json", {
        "status": "pass", "kill_rules_fired": [], "run_card_sha256": sha(card)})
    assert diag.main(chain_argv("z0", card, results, work)) == 0
    result = json.loads((results / "z0.json").read_text(encoding="utf-8"))
    assert result["status"] == "blocked"
    assert result["comparison_executed"] is False
    assert result["interpretation_allowed"] is False
    assert result["kill_rules_fired"] == []
    assert any("conversion summary unusable" in blocker
               for blocker in result["blockers"])
    assert result["inputs"] == diag.verify_inputs(load(card, "z0"))
    assert result["prior_results"]["z4"]["test_id"] == "z4"
    conversion = result["data"]["conversion"]
    assert conversion["summary_path"] == str(summary.resolve())
    assert conversion["runner_executes_conversion"] is False
    assert conversion["settings"]["max_books"] == 9
    assert conversion["settings"]["max_pages_per_book"] == 120
    assert conversion["settings"]["command"].startswith("PYTHONPATH=src ")
    assert conversion["summary"] is None
    assert conversion["summary_sha256"] is None
    assert "conversion summary" in conversion["error"]
    offline = result["data"]["offline_integrity"]
    assert offline["status"] == "not_executed"
    assert offline["journal_integrity"] == "not_evaluated"
    assert offline["kill_rules_fired"] == []
    assert "conversion summary" in offline["reason"]
    assert diag.z0_offline_integrity_kills(result) == []


def test_eval_length_ratio_tails_are_per_arm() -> None:
    cases = [diag.Case("r00000", "a/x.png", "abcdefghij", "a" * 20, "a", "a"),
             diag.Case("r00001", "a/y.png", "abcde", "a", "a" * 20, "a")]
    assert diag.eval_length_tails(cases, "base") == {"under_0_5": 1, "over_1_5": 1}
    assert diag.eval_length_tails(cases, "pro") == {"under_0_5": 1, "over_1_5": 1}


def test_comparator_root_is_single_and_book_deterministic() -> None:
    anchor = Path("/repo")
    vqait = diag.comparator_path(anchor, "vqait_e_hind_1864/p1_L001.png")
    assert vqait == anchor / "data/alto-ref-vqait/vqait_e_hind_1864/p1_L001.png"
    other = diag.comparator_path(anchor, "fasana_ajaib_1864/p1_L001.png")
    assert other == anchor / "data/alto-ref/fasana_ajaib_1864/p1_L001.png"
    assert diag.comparator_root(anchor, "mha_aab_e_hyaat_1913") == anchor / "data/alto-ref"
    assert diag.comparator_root(anchor, diag.VQAIT_BOOK) == anchor / "data/alto-ref-vqait"


# 7. Old logit schema, numeric ordering, parity and gates.

def one_hot(path: list[int], confidence: float = 9.0) -> np.ndarray:
    logits = np.full((len(path), 182), -confidence)
    logits[np.arange(len(path)), path] = 0.0
    return logits


def non_parity_logits() -> np.ndarray:
    return np.random.default_rng(37).normal(0.0, 2.0, size=(12, 182))


def test_one_hot_greedy_and_beam_one_agree_on_text() -> None:
    from qalam_ocr.ctc_beam import prefix_beam_search
    from qalam_ocr.engine.hrnet_ctc import build_charset, decode_greedy

    charset = build_charset()
    logits = one_hot([0, 5, 5, 2, 0, 7, 7])
    greedy, beam = diag.greedy_token_ids(logits), diag.beam_token_ids(logits)
    assert greedy == [5, 2, 7] and beam == greedy
    import torch

    expected = "".join(charset[index] for index in greedy)
    assert decode_greedy(torch.from_numpy(logits), charset) == [expected]
    prefix, _ = prefix_beam_search(logits, blank=0, lm=None, beam=1, chars=None)
    assert "".join(charset[index] for index in prefix) == expected


def test_beam_one_differs_on_a_realistic_array() -> None:
    logits = non_parity_logits()
    greedy, beam = diag.greedy_token_ids(logits), diag.beam_token_ids(logits)
    assert greedy == [63, 57, 101, 4, 173, 44, 97, 75, 109, 48, 72, 44]
    assert beam == [63, 57, 101, 4, 173, 44, 75, 109, 48, 72, 44]
    probe = diag.parity_probe({"logits_0": logits})
    assert probe["mismatches"] and probe["mismatches"][0]["greedy_ids"] == greedy
    assert probe["mismatches"][0]["beam_ids"] == beam
    assert probe["mismatches"][0]["first_difference"] == 6


def test_early_stop_halts_at_first_mismatch() -> None:
    good = one_hot([2, 2, 0, 9])
    mixed = diag.parity_probe({"logits_0": good, "logits_1": good,
                               "logits_2": non_parity_logits(),
                               "logits_3": non_parity_logits()})
    assert mixed["processed"] == 2 and mixed["halted_early"] is True
    assert mixed["mismatches"][0]["key"] == "logits_2"
    assert mixed["mismatches"][0]["index"] == 2
    clean = diag.parity_probe({"logits_0": good, "logits_1": good})
    assert clean["mismatches"] == [] and clean["processed"] == 2
    assert clean["halted_early"] is False


def test_z2_non_parity_label_is_the_preregistered_contract_without_cer(card: Path) -> None:
    document = json.loads(card.read_text(encoding="utf-8"))
    npz = Path(document["logits_npz"])
    with np.load(npz) as payload:
        arrays = {key: payload[key] for key in payload.files}
    arrays["logits_3"] = non_parity_logits()
    np.savez(npz, **arrays)
    entry = next(row for row in document["tests"] if row["test_id"] == "z2")
    for item in entry["inputs"]:
        if Path(item["path"]) == npz:
            item["sha256"] = sha(npz)
    card.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    results = card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "z0.json", {
        "status": "blocked", "blockers": ["fresh pixels unavailable"],
        "kill_rules_fired": [], "run_card_sha256": sha(card)})
    result = diag.run_z2(load(card, "z2"))
    assert result["status"] == "kill"
    assert result["comparison_executed"] is True
    assert result["kill_rules_fired"] == [
        "z2_kill: beam-1 and greedy token IDs differ on the old arrays"]
    assert result["data"]["parity_contract"] == (
        "raw decode_greedy argmax versus beam-1 candidate/prefix implementation contract")
    assert "implementation kill" in result["data"]["non_parity_label"]
    assert result["data"]["cer_or_tuning"] is False
    assert result["data"]["wider_beam_or_lm_executed"] is False
    assert result["data"]["logits"]["old_array_classes"] == 182
    assert result["data"]["logits"]["charset_classes"] == 260


def test_beam_path_never_receives_the_260_class_charset(monkeypatch: pytest.MonkeyPatch) -> None:
    from qalam_ocr import ctc_beam

    seen: list[dict[str, object]] = []
    original = ctc_beam.prefix_beam_search

    def spy(logits: object, **kwargs: object) -> object:
        seen.append({key: kwargs.get(key) for key in ("chars", "lm", "blank", "beam")})
        return original(logits, **kwargs)

    monkeypatch.setattr(ctc_beam, "prefix_beam_search", spy)
    diag.beam_token_ids(one_hot([3, 3, 0, 4]))
    assert seen == [{"chars": None, "lm": None, "blank": 0, "beam": 1}]


def test_logit_schema_sorts_numeric_suffixes_with_eleven_rows(tmp_path: Path) -> None:
    logits = one_hot([0, 5, 5, 2, 0, 7, 7])
    npz = tmp_path / "logits.npz"
    np.savez(npz, **{f"logits_{index}": logits for index in (0, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9)})
    index = write_json(tmp_path / "index.json",
                       [{"i": position, "split": "old", "text": "x", "greedy": "x"}
                        for position in range(11)])
    arrays, report, problems = diag.logit_schema(npz, index, tmp_path / "val-select")
    assert problems == []
    assert report["selected"] == [f"logits_{position}" for position in range(11)]
    assert report["array_ids"] == list(range(11))
    assert report["class_count"] == [182]
    assert report["old_array_classes"] == 182 and report["charset_classes"] == 260
    assert "lexicographic" in report["selection_order"]
    assert len(diag.build_charset_list()) == 260 and len(arrays) == 11


def test_z0_offline_integrity_gate_is_explicit() -> None:
    blocked = {"status": "blocked", "blockers": ["fresh pixels unavailable"],
               "kill_rules_fired": []}
    assert diag.z0_offline_integrity_kills(blocked) == []
    offline = {"status": "kill", "kill_rules_fired": ["z0_kill: journal integrity"],
               "data": {"offline_integrity": {"status": "kill",
                                              "kill_rules_fired": ["z0_kill: journal"]}}}
    assert diag.z0_offline_integrity_kills(offline) == ["z0_kill: journal"]
    pixel_only = {"status": "kill", "kill_rules_fired": ["z0_kill: pixel mismatch"],
                  "data": {"offline_integrity": {"status": "pass", "kill_rules_fired": []}}}
    assert diag.z0_offline_integrity_kills(pixel_only) == []
    conservative = {"status": "kill", "kill_rules_fired": ["z0_kill: old result"]}
    assert diag.z0_offline_integrity_kills(conservative) == ["z0_kill: old result"]


def test_z0_blocked_on_pixels_does_not_suppress_z2_but_offline_kill_does(card: Path) -> None:
    results = card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    z0 = results / "z0.json"
    write_json(z0, {"status": "blocked", "blockers": ["fresh pixels/config unavailable"],
                    "kill_rules_fired": [], "run_card_sha256": sha(card)})
    parsed = diag.run_z2(load(card, "z2"))
    assert parsed["comparison_executed"] is True
    assert parsed["status"] == "blocked"
    assert parsed["data"]["early_stop"]["processed"] == 11
    assert parsed["data"]["z0"]["offline_integrity_kills"] == []
    write_json(z0, {"status": "kill", "blockers": [],
                    "kill_rules_fired": ["z0_kill: journal integrity"],
                    "run_card_sha256": sha(card),
                    "data": {"offline_integrity": {"status": "kill",
                                                   "kill_rules_fired": [
                                                       "z0_kill: journal integrity"]}}})
    stopped = diag.run_z2(load(card, "z2"))
    assert stopped["comparison_executed"] is False
    assert stopped["blockers"] == ["Z0 offline integrity: z0_kill: journal integrity"]


def test_z0_offline_kill_stops_z5_decomposition(card: Path) -> None:
    results = card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "z0.json", {
        "status": "kill", "kill_rules_fired": ["z0_kill: journal integrity"],
        "run_card_sha256": sha(card),
        "data": {"offline_integrity": {"status": "kill",
                                       "kill_rules_fired": ["z0_kill: journal integrity"]}}})
    write_json(results / "z4.json", {
        "status": "pass", "kill_rules_fired": [], "run_card_sha256": sha(card)})
    result = diag.run_z5(load(card, "z5"))
    assert result["comparison_executed"] is False
    assert result["status"] == "blocked"
    assert "base" not in result["data"] and "pro" not in result["data"]


def test_z4_kill_still_allows_mechanical_z5_decomposition(card: Path) -> None:
    results = card.parent / "research"
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "z0.json", {
        "status": "blocked", "blockers": ["fresh pixels unavailable"],
        "kill_rules_fired": [], "run_card_sha256": sha(card),
        "data": {"offline_integrity": {"status": "pass", "kill_rules_fired": []}}})
    write_json(results / "z4.json", {
        "status": "kill", "kill_rules_fired": ["z4_kill: target"],
        "run_card_sha256": sha(card)})
    result = diag.run_z5(load(card, "z5"))
    assert result["comparison_executed"] is True
    assert result["status"] == "partial"
    assert result["interpretation_allowed"] is False
    assert result["data"]["base"]["rows"] == 2 and result["data"]["pro"]["rows"] == 2


# 8. Geometry and serving parity on synthetic fixtures.

def test_width_rounding_resolves_to_a_multiple_of_32() -> None:
    predict = diag.default_repo().predict()
    assert predict.round_up_width(345) == 352 and predict.round_up_width(800) == 800
    assert -(-800 // 4) == 200


def test_narrow_train_eval_serving_tensors_are_identical() -> None:
    report, faults = diag.geometry_report(diag.checkered(120, 24))
    paths = report["paths"]
    serving_hash = paths["predict.prepare_line"]["sha256"]
    for name in ("owned_pretrain.preprocess", "owned_finetune.fit_preprocess",
                 "owned_eval.fit_line"):
        assert paths[name]["sha256"] == serving_hash
    serving = paths["predict.prepare_line"]
    assert serving["shape"] == [1, 32, 800] and serving["trailing_pad"] == 640
    assert serving["temporal_width_ceil_div_4"] == 200
    assert faults == []


def test_wide_fitted_outputs_have_shape_1_32_800_and_pad_mismatch_kills() -> None:
    image = diag.checkered(2600, 20)
    report, faults = diag.geometry_report(image)
    assert report["wide"] is True
    assert report["fixture"] == [2600, 20]
    assert report["expected_model_input_shape"] == [1, 32, 800]
    assert report["paths"]["owned_pretrain.preprocess"]["disposition"] == diag.GEOMETRY_SKIP
    for name in ("owned_finetune.fit_preprocess", "owned_eval.fit_line",
                 "predict.prepare_line"):
        assert report["paths"][name]["disposition"] == diag.GEOMETRY_TENSOR
        assert report["paths"][name]["shape"] == [1, 32, 800]
        assert report["paths"][name]["temporal_width_ceil_div_4"] == 200
    assert report["content_shape"] == [1, 32, 800]
    assert report["paths"]["owned_finetune.fit_preprocess"]["vertical_band"] == [13, 13]
    assert report["paths"]["predict.prepare_line"]["vertical_band"] == [0, 0]
    assert any("wide train-versus-serving vertical padding" in fault for fault in faults)
    transposed = {**report["paths"], "predict.prepare_line": {
        **report["paths"]["predict.prepare_line"], "shape": [1, 800, 32]}}
    assert any("[1, 800, 32]" in fault
               for fault in diag.geometry_faults({}, {**report, "paths": transposed},
                                                 "2600x20"))


def test_flip_direction_pad_defects_and_silent_exclusion_are_killed() -> None:
    report, faults = diag.geometry_report(diag.directional_edge(300, 32))
    assert faults == [] and report["flip"]["flipped"] is True
    padding = report["paths"]["predict.prepare_line"]["trailing_pad"]
    assert padding == 500
    calls = diag.geometry_paths(diag.default_repo())
    original = diag.directional_edge(300, 32)
    content = calls["predict.prepare_line"](original, 300)[0, :, :300]
    assert diag.flip_evidence(original, content.unsqueeze(0))["flipped"] is True
    evidence = diag.flip_evidence(original, content.unsqueeze(0))
    assert evidence["flipped"] == (abs(evidence["tensor_mean_dark"]
                                       - evidence["mirrored_mean_dark"]) < 0.02)

    def skip_wide(img: object, width: int) -> None:
        assert round(diag.FIXTURE_HEIGHT * img.size[0] / img.size[1]) > width
        return None

    dropped = {**calls, "owned_eval.fit_line": skip_wide}
    wide_report, wide_faults = diag.geometry_report(diag.checkered(2600, 20), None, dropped)
    assert wide_report["paths"]["owned_eval.fit_line"]["disposition"] == diag.GEOMETRY_SKIP
    assert any("silently excluded" in fault for fault in wide_faults)


# 9. Levenshtein S/D/I tie-break, invariants and Z4/Z0 propagation.

@pytest.mark.parametrize(("reference", "hypothesis", "expected"), [
    ("abc", "abd", {"matches": 2, "substitutions": 1, "deletions": 0, "insertions": 0}),
    ("abc", "ab", {"matches": 2, "substitutions": 0, "deletions": 1, "insertions": 0}),
    ("abc", "ac", {"matches": 2, "substitutions": 0, "deletions": 1, "insertions": 0}),
    ("ab", "abc", {"matches": 2, "substitutions": 0, "deletions": 0, "insertions": 1}),
    ("", "xy", {"matches": 0, "substitutions": 0, "deletions": 0, "insertions": 2}),
    ("xyz", "", {"matches": 0, "substitutions": 0, "deletions": 3, "insertions": 0}),
    ("abc", "xyz", {"matches": 0, "substitutions": 3, "deletions": 0, "insertions": 0}),
])
def test_edit_operations_tie_break(reference: str, hypothesis: str,
                                   expected: dict[str, int]) -> None:
    from qalam_ocr.metrics import edit_distance

    operations = diag.edit_operations(reference, hypothesis)
    assert {key: operations[key] for key in expected} == expected
    assert operations["distance"] == edit_distance(reference, hypothesis)
    assert operations["matches"] + operations["substitutions"] + operations["deletions"] == (
        len(reference))
    assert operations["matches"] + operations["substitutions"] + operations["insertions"] == (
        len(hypothesis))


def test_z4_target_kill_propagates_into_z5_interpretation(card: Path) -> None:
    document = json.loads(card.read_text(encoding="utf-8"))
    cases = diag.load_cases(Path(document["val_jsonl"]), Path(document["val_eval_jsonl"]),
                            {"base": Path(document["journal_base_jsonl"]),
                             "pro": Path(document["journal_pro_jsonl"])})
    report = diag.decompose(cases, "base")
    assert report["rows"] == 2 and report["operations"]["distance"] >= 0
    mechanical = diag.prior_signals(
        {"kill_rules_fired": ["z4_kill: target"], "blockers": []}, "z4")
    assert [signal["scope"] for signal in mechanical] == ["mechanical"]
    blocking = diag.prior_signals(
        {"kill_rules_fired": ["z0_kill: journal"], "blockers": []}, "z0")
    assert [signal["scope"] for signal in blocking] == ["blocking"]


# 10. End-to-end small chain with correct historical reports.

def test_small_chain_runs_success_paths(card: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    results = card.parent / "research"
    work = card.parent
    assert diag.main(chain_argv("z1", card, results, work)) == 0
    z1 = json.loads((results / "z1.json").read_text(encoding="utf-8"))
    assert z1["status"] == "pass" and z1["comparison_executed"] is True
    assert z1["data"]["rows"] == 2
    base_eval = z1["data"]["arm_reports"]["base"]["eval"]
    assert base_eval["stage_replay"]["final_replay_equals_eval"] is True
    assert z1["data"]["arm_reports"]["base"]["identity"]["replay_divergence"] == []
    assert z1["data"]["arm_reports"]["base"]["eval"]["replay_divergence"] == []
    assert z1["source_files"] and len(z1["source_files"]) == 3

    assert diag.main(chain_argv("z4", card, results, work)) == 0
    z4 = json.loads((results / "z4.json").read_text(encoding="utf-8"))
    assert z4["status"] == "pass"
    assert z4["data"]["val"]["filter_removed_ids"] == []
    assert z4["data"]["train_coverage"]["partial"] is True

    with monkeypatch.context() as patch:
        patch.setattr(diag, "default_repo", lambda: diag.Repo(work))
        assert diag.main(chain_argv("z0", card, results, work)) == 0
    z0 = json.loads((results / "z0.json").read_text(encoding="utf-8"))
    assert z0["status"] == "blocked" and z0["comparison_executed"] is True
    assert z0["data"]["offline_integrity"]["status"] == "pass"
    assert z0["data"]["conversion"]["summary_sha256"] == sha(work / "conversion.json")
    assert all(Path(row["path"]) != (work / "conversion.json") for row in z0["inputs"])
    assert z0["data"]["offline_reproduction"]["not_retained"] == ["owned-eval:pro.len_ratio"]
    assert z0["data"]["pixels"]["counts"]["pixel_equal"] == 2
    assert z0["data"]["pixels"]["counts"]["text_mismatch"] == 0
    assert z0["data"]["pixels"]["dispositions_are_disjoint"] is True
    assert z0["data"]["offline_reproduction"]["arms"]["base"]["summary"][
        "eval_length_ratio_tails"] == {"under_0_5": 0, "over_1_5": 0}
    assert z0["data"]["fresh_inference_gate"]["executed"] is False

    assert diag.main(chain_argv("z2", card, results, work)) == 0
    z2 = json.loads((results / "z2.json").read_text(encoding="utf-8"))
    assert z2["status"] == "blocked" and z2["comparison_executed"] is True
    assert z2["data"]["early_stop"]["processed"] == 11
    assert z2["data"]["early_stop"]["mismatches"] == []
    assert z2["data"]["z0"]["offline_integrity_kills"] == []

    assert diag.main(chain_argv("z3", card, results, work)) == 0
    z3 = json.loads((results / "z3.json").read_text(encoding="utf-8"))
    assert z3["status"] == "kill"
    wide = z3["data"]["cases"]["wide"]
    assert wide["paths"]["predict.prepare_line"]["shape"] == [1, 32, 800]
    assert any("wide train-versus-serving vertical padding" in rule
               for rule in z3["kill_rules_fired"])

    assert diag.main(chain_argv("z5", card, results, work)) == 0
    z5 = json.loads((results / "z5.json").read_text(encoding="utf-8"))
    assert z5["status"] == "partial" and z5["comparison_executed"] is True
    assert z5["data"]["base"]["rows"] == 2 and z5["data"]["pro"]["rows"] == 2
    assert z5["data"]["human_oracle"]["status"] == "blocked"


def test_cli_smoke_chain_respects_order_and_no_overwrite(card: Path) -> None:
    results = card.parent / "research"
    work = card.parent
    assert diag.main(chain_argv("z4", card, results, work)) == 5
    assert diag.main(chain_argv("z1", card, results, work)) == 0
    written = (results / "z1.json").read_text(encoding="utf-8")
    z1 = json.loads(written)
    assert z1["run_card_sha256"] == sha(card) and z1["test_id"] == "z1"
    assert z1["prior_results"] == {"run_card_sha256": sha(card)}
    assert diag.main(chain_argv("z1", card, results, work)) == 4
    assert (results / "z1.json").read_text(encoding="utf-8") == written
    assert diag.main(["z1", "--run-card", str(card),
                      "--output", str(results / "elsewhere.json")]) == 2
    assert not (results / "elsewhere.json").exists()
    assert diag.main(chain_argv("z2", card, results, work)) == 5
    write_json(results / "z0.json", {
        "status": "blocked", "blockers": ["no fresh pixels"],
        "kill_rules_fired": [], "run_card_sha256": sha(card)})
    assert diag.main(chain_argv("z2", card, results, work)) == 0
    z2 = json.loads((results / "z2.json").read_text(encoding="utf-8"))
    assert z2["status"] == "blocked" and z2["comparison_executed"] is True


# 11. No retained data access; no production scorer or normalizer change.

def test_no_test_reads_retained_data_or_logs() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "data/" + "models" not in source
    assert "sub" + "process" not in source and "urlli" + "b" not in source
    assert "data/alto-ref" in source
    assert load_runner() is diag


def test_production_primitives_match_the_documented_contract() -> None:
    from qalam_ocr.metrics import edit_distance
    from qalam_ocr.normalization import EVAL

    assert EVAL.fold_arabic_variants and not EVAL.strip_diacritics
    assert edit_distance("\u06a9\u062a\u0627\u0628", "\u06a9\u062a\u0628") == 1
    assert diag.sha256_file(SCORER) == sha(SCORER)
    assert diag.sha256_file(NORMALIZER) == sha(NORMALIZER)
