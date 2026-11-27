#!/usr/bin/env python3
"""Build the character LM corpus, leak-filtered dev and sanity splits, and models.

Pipeline (CPU only, text only)
------------------------------
1. Load every utrset-real and qaari-lines label file. Each file holds one line;
   non-empty lines are normalized with the EVAL preset.
2. Leakage filter: drop every corpus line that shares a 20-character window
   with any UNB-829 reference line (references split on newlines), per source.
3. Split by page id (all lines of a page stay together):
   - dev: whole qaari pages, shuffled with a fixed seed, until about 2000 lines;
   - sanity: whole utrset pages, shuffled, until at least 300 lines; the first
     300 of those lines are the clean sanity set, and every line of those pages
     is held out of training.
4. Train CharLM(order=6, backoff=0.4) on the remaining utrset + qaari lines
   (data/lm/charlm6.json) and on the remaining utrset lines only
   (data/lm/charlm6-clean.json).
5. Report sizes, train times, and mean score() on dev, sanity, and random
   character strings of matched length (the floor).
6. Write data/lm/dev_manifest.jsonl and data/lm/sanity_manifest.jsonl (image,
   text, page, source per line, same order as the txt files). Before any output
   is written, assert no dev or sanity text is a substring of the training text.

Page id: utrset ``<doc>_<page>_<line>.txt`` -> ``<doc>_<page>``;
qaari ``<hash>-L<nnn>.txt`` -> ``<hash>``.

Usage: ``python kaggle/lm_build.py`` from the repository root.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from qalam_ocr.lm import CharLM, leakage_filter
from qalam_ocr.normalization import EVAL, normalize

ROOT = Path(__file__).resolve().parents[1]
UTRSET_DIR = ROOT / "data/train-lines/utrset-real/labels"
QAARI_DIR = ROOT / "data/train-lines/qaari-lines/labels"
REFERENCES = ROOT / "data/eval/unb-829/references.jsonl"
OUT_DIR = ROOT / "data/lm"

ORDER = 6
BACKOFF = 0.4
WINDOW = 20
DEV_TARGET = 2000
SANITY_TARGET = 300
SEED = 0

UTRSET_PAGE_RE = re.compile(r"^(.*)_\d+$")
QAARI_PAGE_RE = re.compile(r"^(.*)-L\d+$")


@dataclass(frozen=True)
class Line:
    source: str
    page: str
    text: str
    image: str


def image_index(root: Path) -> dict[str, Path]:
    """Map label stem -> image path in root/train or root/val (stems are unique)."""
    index: dict[str, Path] = {}
    for split in ("train", "val"):
        for path in sorted((root / split).iterdir()):
            if path.is_file():
                if path.stem in index:
                    raise RuntimeError(f"duplicate image stem: {path.stem}")
                index[path.stem] = path
    return index


def load_source(directory: Path, source: str, page_re: re.Pattern[str]) -> list[Line]:
    lines: list[Line] = []
    images = image_index(directory.parent)
    for path in sorted(directory.glob("*.txt")):
        match = page_re.match(path.stem)
        page = f"{source}:{match.group(1) if match else path.stem}"
        image = images[path.stem].relative_to(ROOT).as_posix()
        for raw in path.read_text(encoding="utf-8").splitlines():
            text = normalize(raw, EVAL)
            if text.strip():
                lines.append(Line(source, page, text, image))
    return lines


def manifest_rows(lines: list[Line]) -> list[str]:
    rows = []
    for line in lines:
        row = {
            "image": line.image,
            "text": line.text,
            "page": line.page.split(":", 1)[1],
            "source": line.source,
        }
        rows.append(json.dumps(row, ensure_ascii=False))
    return rows


def reference_lines() -> list[str]:
    refs: list[str] = []
    with open(REFERENCES, encoding="utf-8") as fh:
        for row in map(json.loads, fh):
            refs.extend(row["reference"].split("\n"))
    return refs


def leak_filter_source(lines: list[Line], refs: list[str]) -> list[Line]:
    kept = set(leakage_filter([line.text for line in lines], refs, WINDOW))
    return [line for line in lines if line.text in kept]


def group_pages(lines: list[Line]) -> dict[str, list[Line]]:
    pages: dict[str, list[Line]] = defaultdict(list)
    for line in lines:
        pages[line.page].append(line)
    return pages


def pick_pages(pages: dict[str, list[Line]], target: int, rng: random.Random) -> list[str]:
    keys = sorted(pages)
    rng.shuffle(keys)
    picked: list[str] = []
    count = 0
    for key in keys:
        if count >= target:
            break
        picked.append(key)
        count += len(pages[key])
    return picked


def mean_score(lm: CharLM, texts: list[str]) -> float:
    return sum(lm.score(t) for t in texts) / len(texts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refs = reference_lines()
    print(f"reference lines (split on newline): {len(refs)}")

    utr_files = len(list(UTRSET_DIR.glob("*.txt")))
    qaari_files = len(list(QAARI_DIR.glob("*.txt")))
    utr_raw = load_source(UTRSET_DIR, "utrset", UTRSET_PAGE_RE)
    qaari_raw = load_source(QAARI_DIR, "qaari", QAARI_PAGE_RE)
    print(f"utrset-real: {utr_files} files, {len(utr_raw)} non-empty lines")
    print(f"qaari-lines: {qaari_files} files, {len(qaari_raw)} non-empty lines")

    utr_kept = leak_filter_source(utr_raw, refs)
    qaari_kept = leak_filter_source(qaari_raw, refs)
    print(f"leakage (window={WINDOW}): utrset dropped {len(utr_raw) - len(utr_kept)}, "
          f"qaari dropped {len(qaari_raw) - len(qaari_kept)}")

    rng = random.Random(SEED)
    qaari_pages = group_pages(qaari_kept)
    dev_pages = set(pick_pages(qaari_pages, DEV_TARGET, rng))
    dev = [line for key in sorted(dev_pages) for line in qaari_pages[key]]

    utr_pages = group_pages(utr_kept)
    sanity_pages = set(pick_pages(utr_pages, SANITY_TARGET, rng))
    held_utr = [line for key in sorted(sanity_pages) for line in utr_pages[key]]
    sanity = held_utr[:SANITY_TARGET]

    train_utr = [line for line in utr_kept if line.page not in sanity_pages]
    train_qaari = [line for line in qaari_kept if line.page not in dev_pages]
    train_mixed = train_utr + train_qaari

    train_text = "\n".join(line.text for line in train_mixed)
    leaked = {line.text for line in dev + sanity if line.text in train_text}
    if leaked:
        dropped = sum(line.text in leaked for line in dev + sanity)
        print(f"leak: dropping {dropped} dev/sanity lines that occur in training text")
        dev = [line for line in dev if line.text not in leaked]
        sanity = [line for line in sanity if line.text not in leaked]
    still_leaked = [line.text for line in dev + sanity if line.text in train_text]
    if still_leaked:
        raise RuntimeError(f"{len(still_leaked)} dev/sanity lines occur in training text")
    print(f"leak check: {len(dev) + len(sanity)} dev+sanity lines, 0 in training text")

    print(f"dev: {len(dev)} lines from {len(dev_pages)} qaari pages")
    print(f"sanity: {len(sanity)} lines from {len(sanity_pages)} utrset pages "
          f"({len(held_utr)} lines held out)")
    print(f"train (mixed): utrset {len(train_utr)} + qaari {len(train_qaari)} "
          f"= {len(train_mixed)}")
    print(f"train (clean): utrset {len(train_utr)}")

    (OUT_DIR / "dev_lines.txt").write_text(
        "\n".join(line.text for line in dev) + "\n", encoding="utf-8")
    (OUT_DIR / "sanity_lines.txt").write_text(
        "\n".join(line.text for line in sanity) + "\n", encoding="utf-8")
    for name, lines in (("dev_manifest.jsonl", dev), ("sanity_manifest.jsonl", sanity)):
        rows = manifest_rows(lines)
        (OUT_DIR / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"{name}: {len(rows)} rows")

    models: dict[str, CharLM] = {}
    for name, lines in (("charlm6", train_mixed), ("charlm6-clean", train_utr)):
        lm = CharLM(order=ORDER, backoff=BACKOFF)
        start = time.perf_counter()
        lm.train(line.text for line in lines)
        elapsed = time.perf_counter() - start
        path = OUT_DIR / f"{name}.json"
        lm.save(path)
        size_mb = path.stat().st_size / 1e6
        print(f"{name}: train {elapsed:.1f}s, {path.relative_to(ROOT)} {size_mb:.2f} MB")
        models[name] = lm

    vocab = sorted({ch for line in train_mixed for ch in line.text})
    char_rng = random.Random(SEED + 1)
    random_texts = ["".join(char_rng.choice(vocab) for _ in range(len(line.text)))
                    for line in sanity]

    sets = {
        "dev": [line.text for line in dev],
        "sanity": [line.text for line in sanity],
        "random": random_texts,
    }
    print("mean score() (log10 per char; perplexity = 10 ** -score):")
    print("| model | set | n | mean score | perplexity |")
    print("|---|---|---|---|---|")
    for name, lm in models.items():
        for set_name, texts in sets.items():
            score = mean_score(lm, texts)
            print(f"| {name} | {set_name} | {len(texts)} | {score:.4f} | {10 ** -score:.2f} |")


if __name__ == "__main__":
    main()
