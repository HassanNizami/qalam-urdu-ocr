#!/usr/bin/env python3
"""Print what the repo knows: retractions, current numbers, armed pushes, todo ledger, gaps.

Reads the top-level *.json files in --evals-dir (default data/evals), the last lines of
--todo (default .agent_todo.md), and kernel-metadata.json in each --armed-dir (default
data/kaggle-push, plus each of its subdirectories). Metadata only: no .py file is opened. Read-only, no network.

Sections, in order: RETRACTED, CURRENT NUMBERS, ARMED, LEDGER, MISSING, and UNREADABLE
(printed only when something was unreadable). A malformed JSON file is listed as
"<file>: unreadable" and does not abort. Exit 2 only when --evals-dir is not a directory.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_EVALS = Path("data/evals")
DEFAULT_TODO = Path(".agent_todo.md")
DEFAULT_ARMED = [Path("data/kaggle-push")]
DEFAULT_TODO_LINES = 5
NUMBER_KEYS = ("micro_cer", "pro_macro_cer", "base_macro_cer", "result", "final_size")
EXPECTED = (
    "pro-plan-2026-12-02.json",
    "phase3-capacity-2026-12-02.json",
    "print-book2-leak-2026-12-03.json",
    "print-ref319-2026-12-03.json",
)
SECTION_LIMIT = 20
MAX_LINE = 300
MAX_VALUE = 80
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
READ_ERRORS = (OSError, UnicodeDecodeError, json.JSONDecodeError)


def load_evals(evals_dir: Path) -> tuple[dict[str, dict], list[str]]:
    """Return ({filename: top-level object}, ["<file>: unreadable", ...]), sorted by name."""
    loaded: dict[str, dict] = {}
    unreadable: list[str] = []
    for path in sorted(evals_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except READ_ERRORS:
            unreadable.append(f"{path.name}: unreadable")
            continue
        loaded[path.name] = data if isinstance(data, dict) else {}
    return loaded, unreadable


def first_sentence(value: object) -> str:
    """Return the first sentence of a retraction value as one clipped line."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    head = SENTENCE_END_RE.split(text, maxsplit=1)[0]
    return head if len(head) <= MAX_LINE else head[: MAX_LINE - 3] + "..."


def file_date(name: str, data: dict) -> str:
    value = data.get("date")
    if isinstance(value, str) and value.strip():
        return value.strip()
    match = DATE_RE.search(name)
    return match.group(0) if match else "undated"


def number_text(value: object) -> str:
    if isinstance(value, float):
        return str(round(value, 4))
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return text if len(text) <= MAX_VALUE else text[: MAX_VALUE - 3] + "..."
    return str(value)


def retracted_lines(loaded: dict[str, dict]) -> list[str]:
    return [f"{name}: {first_sentence(data['retraction'])}"
            for name, data in loaded.items() if "retraction" in data]


def current_lines(loaded: dict[str, dict]) -> list[str]:
    lines = []
    for name, data in loaded.items():
        if "retraction" in data:
            continue
        keys = [key for key in NUMBER_KEYS if key in data]
        if not keys:
            continue
        numbers = " ".join(f"{key}={number_text(data[key])}" for key in keys)
        lines.append(f"{name} ({file_date(name, data)}): {numbers}")
    return lines


def armed_candidates(armed_dirs: list[Path]) -> list[Path]:
    """Each armed dir itself, then its immediate subdirectories (one kernel per subdir)."""
    found: list[Path] = []
    for directory in armed_dirs:
        found.append(directory)
        if directory.is_dir():
            found.extend(sorted(p for p in directory.iterdir() if p.is_dir()))
    return found


def armed_lines(armed_dirs: list[Path]) -> tuple[list[str], list[str]]:
    """Return (armed lines, unreadable lines) for every kernel-metadata.json found."""
    lines: list[str] = []
    unreadable: list[str] = []
    for directory in armed_candidates(armed_dirs):
        meta_path = directory / "kernel-metadata.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except READ_ERRORS:
            meta = None
        if not isinstance(meta, dict):
            unreadable.append(f"{meta_path}: unreadable")
            continue
        sources = meta.get("dataset_sources")
        count = len(sources) if isinstance(sources, list) else 0
        lines.append(f"{directory} id={meta.get('id', '?')} datasets={count}")
    return lines, unreadable


def ledger_lines(todo: Path, count: int) -> list[str]:
    if not todo.is_file():
        return [f"(no todo file: {todo})"]
    try:
        text = todo.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [f"{todo}: unreadable"]
    items = [line for line in text.splitlines() if line.startswith("- ")]
    return items[-count:] if count > 0 else []


def missing_lines(evals_dir: Path) -> list[str]:
    return [str(evals_dir / name) for name in EXPECTED if not (evals_dir / name).exists()]


def clip(body: list[str]) -> list[str]:
    if len(body) <= SECTION_LIMIT:
        return body
    return body[:SECTION_LIMIT] + [f"... +{len(body) - SECTION_LIMIT} more"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evals-dir", type=Path, default=DEFAULT_EVALS,
                        help="directory of evaluation JSON files")
    parser.add_argument("--todo", type=Path, default=DEFAULT_TODO,
                        help="todo file for the LEDGER section")
    parser.add_argument("--armed-dir", type=Path, action="append",
                        help="dir holding kernel-metadata.json (repeatable)")
    parser.add_argument("--todo-lines", type=int, default=DEFAULT_TODO_LINES,
                        help="number of trailing '- ' todo lines to show")
    args = parser.parse_args(argv)
    if not args.evals_dir.is_dir():
        print(f"error: evals dir not found: {args.evals_dir}", file=sys.stderr)
        return 2

    loaded, unreadable = load_evals(args.evals_dir)
    armed, armed_bad = armed_lines(args.armed_dir or DEFAULT_ARMED)
    sections = [
        ("RETRACTED", retracted_lines(loaded)),
        ("CURRENT NUMBERS", current_lines(loaded)),
        ("ARMED", armed),
        ("LEDGER", ledger_lines(args.todo, args.todo_lines)),
        ("MISSING", missing_lines(args.evals_dir)),
    ]
    if unreadable or armed_bad:
        sections.append(("UNREADABLE", unreadable + armed_bad))
    for title, body in sections:
        print(f"{title}:")
        for line in clip(body) or ["(none)"]:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
