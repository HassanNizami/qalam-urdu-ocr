"""kaggle/project_status.py on synthetic fixtures in tmp_path: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "project_status.py"
TITLES = ("RETRACTED", "CURRENT NUMBERS", "ARMED", "LEDGER", "MISSING", "UNREADABLE")


def _load_script():
    spec = importlib.util.spec_from_file_location("project_status", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _section(out: str, title: str) -> list[str]:
    """Return the indented body lines under one section header."""
    lines = out.splitlines()
    start = lines.index(f"{title}:") + 1
    body = []
    for line in lines[start:]:
        if line.endswith(":") and not line.startswith("  ") and line[:-1] in TITLES:
            break
        body.append(line.strip())
    return body


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "print-book2-leak-2026-12-03.json").write_text(json.dumps({
        "date": "2026-12-03",
        "retraction": "The 6-point spread is WITHDRAWN. It measured memorisation.",
        "result": 0.31,
    }), encoding="utf-8")
    (evals / "news-200line-eval-2026-12-02.json").write_text(json.dumps({
        "date": "2026-12-02",
        "micro_cer": 0.0345,
        "pro_macro_cer": 0.1,
        "unrelated": "ignored",
    }), encoding="utf-8")
    (evals / "broken.json").write_text("{not json", encoding="utf-8")
    armed = tmp_path / "armed"
    armed.mkdir()
    (armed / "kernel-metadata.json").write_text(json.dumps({
        "id": "user/qalam-test-kernel",
        "dataset_sources": ["user/source", "user/eval"],
    }), encoding="utf-8")
    (armed / "kernel.py").write_text("raise SystemExit('must never run')\n", encoding="utf-8")
    child = armed / "kernel-a"
    child.mkdir()
    (child / "kernel-metadata.json").write_text(json.dumps({
        "id": "user/kernel-a", "dataset_sources": ["user/source"]}), encoding="utf-8")
    (armed / "kernel-b").mkdir()
    todo = tmp_path / "todo.md"
    todo.write_text("# ledger\n- step 1 [x]\nnote\n- step 2 [x]\n", encoding="utf-8")
    return evals, armed, todo, tmp_path


def _run(mod, capsys, evals: Path, armed: Path, todo: Path, *extra: str) -> tuple[int, str]:
    code = mod.main(["--evals-dir", str(evals), "--armed-dir", str(armed),
                     "--todo", str(todo), *extra])
    return code, capsys.readouterr().out


def test_retracted_file_listed_and_excluded_from_current(tmp_path, capsys):
    mod = _load_script()
    evals, armed, todo, _ = _fixture(tmp_path)
    code, out = _run(mod, capsys, evals, armed, todo)

    assert code == 0
    retracted = _section(out, "RETRACTED")
    assert retracted == [
        "print-book2-leak-2026-12-03.json: The 6-point spread is WITHDRAWN."]
    current = _section(out, "CURRENT NUMBERS")
    assert not any("print-book2-leak" in line for line in current)


def test_numbers_file_renders_its_keys(tmp_path, capsys):
    mod = _load_script()
    evals, armed, todo, _ = _fixture(tmp_path)
    _, out = _run(mod, capsys, evals, armed, todo)

    assert _section(out, "CURRENT NUMBERS") == [
        "news-200line-eval-2026-12-02.json (2026-12-02): micro_cer=0.0345 pro_macro_cer=0.1"]


def test_armed_dir_renders_id_and_dataset_count_and_never_reads_py(tmp_path, capsys):
    mod = _load_script()
    evals, armed, todo, _ = _fixture(tmp_path)
    _, out = _run(mod, capsys, evals, armed, todo)

    assert _section(out, "ARMED") == [
        f"{armed} id=user/qalam-test-kernel datasets=2",
        f"{armed / 'kernel-a'} id=user/kernel-a datasets=1",
    ]


def test_malformed_file_reports_unreadable_without_aborting(tmp_path, capsys):
    mod = _load_script()
    evals, armed, todo, _ = _fixture(tmp_path)
    code, out = _run(mod, capsys, evals, armed, todo)

    assert code == 0
    assert _section(out, "UNREADABLE") == ["broken.json: unreadable"]
    assert _section(out, "CURRENT NUMBERS") != []


def test_missing_expected_files_are_listed(tmp_path, capsys):
    mod = _load_script()
    evals, armed, todo, _ = _fixture(tmp_path)
    (evals / "pro-plan-2026-12-02.json").write_text("{}", encoding="utf-8")
    _, out = _run(mod, capsys, evals, armed, todo)

    missing = _section(out, "MISSING")
    assert str(evals / "phase3-capacity-2026-12-02.json") in missing
    assert str(evals / "print-ref319-2026-12-03.json") in missing
    assert str(evals / "pro-plan-2026-12-02.json") not in missing


def test_todo_lines_truncates_ledger(tmp_path, capsys):
    mod = _load_script()
    evals, armed, todo, _ = _fixture(tmp_path)
    _, out = _run(mod, capsys, evals, armed, todo, "--todo-lines", "1")

    assert _section(out, "LEDGER") == ["- step 2 [x]"]


def test_missing_evals_dir_exits_2(tmp_path, capsys):
    mod = _load_script()
    _, armed, todo, _ = _fixture(tmp_path)
    code = mod.main(["--evals-dir", str(tmp_path / "nope"), "--armed-dir", str(armed),
                     "--todo", str(todo)])

    assert code == 2
    assert "evals dir not found" in capsys.readouterr().err
