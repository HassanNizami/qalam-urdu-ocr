#!/usr/bin/env python3
"""Generate a compact structural map of the repo (REPO_MAP.md).

Read-only: walks the tree, skips noise, prints a small tree plus per-file
functions/classes/types/routes/key imports. Hard-capped so it never bloats.

Usage: python3 scripts/repo-map.py [--quiet] [--out PATH] [--max-lines N]
"""

from __future__ import annotations

import argparse
import os
import re
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IGNORE_DIRS = {
    "node_modules", ".git", "dist", "build", ".next", "venv", ".venv",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".turbo",
    "coverage", ".nyc_output", "vendor", "target", "out", ".cache",
    "site-packages", ".idea", ".vscode", ".gradle", ".terraform",
    # ML / data artifacts (this repo holds ~7G of datasets under data/)
    "data", "logs", "checkpoints", "runs", "wandb", "mlruns", "artifacts",
}
IGNORE_FILE_RE = re.compile(
    r"(^package-lock\.json$|^yarn\.lock$|^pnpm-lock\.yaml$|^poetry\.lock$|"
    r"^uv\.lock$|^Cargo\.lock$|^go\.sum$|^composer\.lock$|.*\.lock$|"
    r".*\.min\..*|.*\.map$|.*\.svg$|.*\.(png|jpe?g|gif|webp|ico|woff2?|ttf|pdf|zip|gz)$|"
    r".*\.(jsonl|parquet|safetensors|ckpt|pth?|bin|onnx|npz|npy|arrow)$)"
)
SKIP_FILES = {"REPO_MAP.md", ".consult_budget.json", ".escalate_packet.txt", ".gate_state"}

CODE_EXTS = {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".go", ".rs",
             ".rb", ".php", ".java", ".kt", ".sh", ".bash", ".md", ".toml", ".yml", ".yaml"}

MAX_FILE_BYTES = 200_000
MAX_TREE_LINES = 70
MAX_SYMBOL_LINES = 140
MAX_FILES_WITH_SYMBOLS = 60
PER_FILE_SYMBOLS = 10

STDLIB = {
    "os", "sys", "re", "json", "time", "datetime", "pathlib", "typing", "math",
    "collections", "subprocess", "shutil", "tempfile", "logging", "argparse",
    "functools", "itertools", "dataclasses", "enum", "abc", "io", "unittest",
}


def walk(root: str) -> list[str]:
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in IGNORE_DIRS and not d.startswith(".git") and d != ".deepai-code"
        )
        for name in sorted(filenames):
            if name.startswith(".") or name in SKIP_FILES or IGNORE_FILE_RE.match(name):
                continue
            files.append(os.path.relpath(os.path.join(dirpath, name), root))
    return files


def add(rows: list[str], label: str, names: list[str], cap: int = 8) -> None:
    names = [n for n in dict.fromkeys(names) if n]
    if names:
        shown = ", ".join(names[:cap])
        rows.append(f"  {label} {shown}{' …' if len(names) > cap else ''}")


PY_DEF = re.compile(r"^(?:async\s+)?def\s+([A-Za-z_]\w*)")
PY_CLASS = re.compile(r"^class\s+([A-Za-z_]\w*)")
PY_ROUTE = re.compile(r"@(?:app|router|bp|api)\.(get|post|put|patch|delete)\(\s*[\"']([^\"']+)")
PY_IMPORT = re.compile(r"^(?:from|import)\s+([A-Za-z_][\w.]*)")

JS_FN = re.compile(r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)", re.M)
JS_ARROW = re.compile(r"^export\s+(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>", re.M)
JS_CONST_FN = re.compile(r"^export\s+(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?function", re.M)
JS_TYPE = re.compile(r"^export\s+(?:default\s+|abstract\s+)?(?:class|interface|type|enum)\s+(\w+)", re.M)
JS_EXPORT_LIST = re.compile(r"^export\s*\{([^}]*)\}", re.M)
JS_ROUTE = re.compile(r"(?:app|router|server)\.(get|post|put|patch|delete|use)\(\s*[`'\"]([^`'\"]+)")
JS_HANDLER = re.compile(r"^export\s+(?:async\s+)?(?:function\s+)?(GET|POST|PUT|PATCH|DELETE)\b", re.M)
JS_IMPORT = re.compile(r"^import\s+(?:[^'\"]+\s+from\s+)?['\"]([^'\"]+)['\"]", re.M)

GO_FN = re.compile(r"^func\s+(?:\([^)]+\)\s*)?(\w+)", re.M)
GO_TYPE = re.compile(r"^type\s+(\w+)\s+(?:struct|interface)", re.M)
RS_FN = re.compile(r"^\s*pub\s+(?:async\s+)?fn\s+(\w+)", re.M)
RS_TYPE = re.compile(r"^\s*pub\s+(?:struct|enum|trait)\s+(\w+)", re.M)
MD_HEAD = re.compile(r"^##\s+(.+)$", re.M)


def symbols(rel: str, text: str) -> list[str]:
    ext = os.path.splitext(rel)[1].lower()
    rows: list[str] = []

    if ext == ".py":
        add(rows, "fn", PY_DEF.findall(text))
        add(rows, "class", PY_CLASS.findall(text))
        add(rows, "route", [f"{m.upper()} {p}" for m, p in PY_ROUTE.findall(text)])
        imports = [m for m in PY_IMPORT.findall(text) if m.split(".")[0] not in STDLIB]
        add(rows, "imports", imports, 4)
    elif ext in {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"}:
        names = JS_FN.findall(text) + JS_ARROW.findall(text) + JS_CONST_FN.findall(text)
        add(rows, "fn", names)
        add(rows, "type", JS_TYPE.findall(text))
        exported = []
        for group in JS_EXPORT_LIST.findall(text):
            exported += [part.strip().split(" as ")[-1] for part in group.split(",")]
        add(rows, "exports", exported, 6)
        add(rows, "route", [f"{m.upper()} {p}" for m, p in JS_ROUTE.findall(text)])
        add(rows, "routes", JS_HANDLER.findall(text))
        add(rows, "imports", JS_IMPORT.findall(text), 4)
    elif ext == ".go":
        add(rows, "fn", GO_FN.findall(text))
        add(rows, "type", GO_TYPE.findall(text))
    elif ext == ".rs":
        add(rows, "fn", RS_FN.findall(text))
        add(rows, "type", RS_TYPE.findall(text))
    elif ext == ".md":
        add(rows, "§", [h.strip() for h in MD_HEAD.findall(text)], 5)
    return rows


def render_tree(files: list[str], budget: int) -> list[str]:
    tree: dict = {}
    for rel in files:
        parts = rel.split(os.sep)
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part + "/", {})
        node[parts[-1]] = None

    lines: list[str] = []
    skipped = [0]

    def count(node) -> int:
        if node is None:
            return 1
        return sum(count(v) for v in node.values())

    def walk_node(node: dict, prefix: str) -> None:
        for name, child in node.items():
            if len(lines) >= budget:
                skipped[0] += count(child)
                continue
            lines.append(prefix + name)
            if child:
                walk_node(child, prefix + "  ")

    walk_node(tree, "")
    if skipped[0]:
        lines.append(f"… {skipped[0]} more entries")
    return lines


def config_signals(root: str) -> list[str]:
    signals: list[str] = []
    for name in ("package.json", "tsconfig.json", "pyproject.toml", "Makefile",
                 "Cargo.toml", "go.mod", "requirements.txt"):
        if os.path.isfile(os.path.join(root, name)):
            signals.append(name)
    if os.path.isdir(os.path.join(root, "tests")) or os.path.isdir(os.path.join(root, "test")):
        signals.append("tests/")
    if os.path.isdir(os.path.join(root, ".github", "workflows")):
        signals.append(".github/workflows/")
    return signals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "REPO_MAP.md"))
    ap.add_argument("--max-lines", type=int, default=240)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    files = walk(ROOT)
    header = [
        "# REPO_MAP",
        "<!-- generated by scripts/repo-map.py — do not edit by hand -->",
        f"root: {os.path.basename(ROOT) or ROOT}  files: {len(files)}",
    ]
    signals = config_signals(ROOT)
    if signals:
        header.append("signals: " + ", ".join(signals))

    out = header + ["", "## tree", "```"] + render_tree(files, MAX_TREE_LINES) + ["```", "", "## symbols"]
    used = len(out)

    shown = 0
    for rel in files:
        ext = os.path.splitext(rel)[1].lower()
        if ext not in CODE_EXTS or shown >= MAX_FILES_WITH_SYMBOLS:
            continue
        path = os.path.join(ROOT, rel)
        try:
            if os.path.getsize(path) > MAX_FILE_BYTES:
                continue
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
        except OSError:
            continue
        rows = symbols(rel, text)[:PER_FILE_SYMBOLS]
        if not rows:
            continue
        block = [f"### {rel}"] + rows
        if used + len(block) + 2 > args.max_lines:
            out.append("… symbol list truncated to stay within line budget")
            break
        out += block
        used += len(block)
        shown += 1

    if shown == 0:
        out.append("(no parsable source files yet)")

    text = "\n".join(out) + "\n"
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    if not args.quiet:
        print(f"repo-map: {len(files)} files, {len(out)} lines -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
