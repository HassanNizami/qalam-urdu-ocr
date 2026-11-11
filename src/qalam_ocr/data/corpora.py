"""Urdu text pools for synthetic rendering.

Three sources, in increasing size:

* :data:`BUILTIN_SENTENCES` — a small, checked pool so the generator works with no
  network at all (tests, offline builds, first runs).
* a local ``.txt`` corpus (one document per line).
* any Hugging Face parquet text corpus, streamed through the same ranged reader the
  image ingest uses.

Text quality is the ceiling on synthetic data quality: rendering garbage produces
a model that reads fluently and transcribes nonsense, so the pool is sentence-level
text with punctuation, digits and mixed-script tokens included on purpose.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

__all__ = [
    "BUILTIN_SENTENCES",
    "MIXED_SCRIPT_TOKENS",
    "iter_texts",
    "corpus_stats",
    "iter_upti_zip",
    "write_corpus",
]

# Deliberately simple, plain Urdu sentences plus the code-switching cases that
# break Urdu OCR in practice (Latin words, ASCII digits with Urdu text, dates).
BUILTIN_SENTENCES: tuple[str, ...] = (
    "پاکستان کی قومی زبان اردو ہے۔",
    "تعلیم ہر انسان کا بنیادی حق ہے۔",
    "کتاب انسان کی بہترین دوست ہے۔",
    "محنت کا پھل میٹھا ہوتا ہے۔",
    "آج موسم بہت خوشگوار ہے۔",
    "بچے میدان میں کھیل رہے ہیں۔",
    "ہمارا اسکول شہر کے وسط میں واقع ہے۔",
    "ڈاکٹر نے مریض کو دوا تجویز کی۔",
    "سائنس اور ٹیکنالوجی نے زندگی آسان بنا دی ہے۔",
    "اردو ادب میں غزل کا اہم مقام ہے۔",
    "بارش کے بعد ہوا میں خوشبو پھیل گئی۔",
    "حکومت نے نئی سڑکیں بنانے کا اعلان کیا۔",
    "میٹنگ کل صبح دس بجے شروع ہوگی۔",
    "براہ کرم فارم مکمل کر کے جمع کروائیں۔",
    "کل درجہ حرارت چالیس ڈگری تک پہنچ سکتا ہے۔",
    "اخبار میں آج زراعت سے متعلق خبر شائع ہوئی۔",
    "محکمہ صحت نے احتیاطی تدابیر جاری کیں۔",
    "طلبہ نے امتحان میں نمایاں کامیابی حاصل کی۔",
    "قیمت 14,500 روپے ہے اور ادائیگی فوری ہے۔",
    "داخلہ فارم نمبر 2026/45 جمع کروایا گیا۔",
    "COVID-19 کی ویکسین تمام اسپتالوں میں دستیاب ہے۔",
    "ٹرین صبح سات بجے لاہور سے روانہ ہوگی۔",
    "کسان نے گندم کی نئی قسم کاشت کی۔",
    "بجلی کی لوڈ شیڈنگ نے کاروبار متاثر کیا۔",
)

# Short mixed-script fragments used to build code-switched lines and table cells.
MIXED_SCRIPT_TOKENS: tuple[str, ...] = (
    "COVID-19", "Rs. 14,500/-", "2026ء", "PN-1234", "https://example.org",
    "42%", "3.5 kg", "SMS", "Email", "Tax", "CNIC", "Section 144",
)


def _iter_file(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line and len(line.split()) >= 2:
                yield line


def iter_texts(
    corpus: Sequence[str] | str | Path | None = None,
    hf_urls: Sequence[str] | None = None,
    hf_text_field: str = "text",
    limit: int | None = None,
    min_words: int = 2,
    max_chars: int = 600,
) -> Iterator[str]:
    """Yield candidate strings in priority order: builtin, file, remote corpus."""
    produced = 0
    if corpus is None:
        for text in BUILTIN_SENTENCES:
            yield text
            produced += 1
    elif isinstance(corpus, (str, Path)):
        path = Path(corpus).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"corpus file not found: {path}")
        for text in _iter_file(path):
            if len(text) <= max_chars:
                yield text
                produced += 1
                if limit is not None and produced >= limit:
                    return
    else:
        for text in corpus:
            cleaned = str(text).strip()
            if cleaned and len(cleaned.split()) >= min_words and len(cleaned) <= max_chars:
                yield cleaned
                produced += 1
                if limit is not None and produced >= limit:
                    return

    if hf_urls:
        from .ingest import iter_parquet_rows
        for row in iter_parquet_rows(hf_urls, columns=[hf_text_field], limit=limit):
            text = row.get(hf_text_field)
            if not isinstance(text, str):
                continue
            cleaned = text.strip().replace("\n", " ")
            if len(cleaned.split()) >= min_words and len(cleaned) <= max_chars:
                yield cleaned
                produced += 1
                if limit is not None and produced >= limit:
                    return


def corpus_stats(texts: Iterable[str]) -> dict[str, object]:
    """Character inventory and length stats, useful when choosing a text pool."""
    total = 0
    chars = 0
    words = 0
    unique: set[str] = set()
    lengths: list[int] = []
    for text in texts:
        total += 1
        chars += len(text)
        words += len(text.split())
        unique.update(text)
        lengths.append(len(text))
    return {
        "documents": total,
        "characters": chars,
        "words": words,
        "unique_characters": len(unique),
        "mean_length": round(chars / total, 1) if total else 0.0,
        "max_length": max(lengths) if lengths else 0,
    }


def iter_upti_zip(path: str | Path, splits: Sequence[str] = ("train", "test"),
                  min_chars: int = 8) -> Iterator[str]:
    """Yield the UPTI 2.0 ground-truth lines from the Zenodo archive.

    The UPTI 2.0 deposit is **text only** - its README states the rendered line
    images are not included - so the honest use of it is as a *corpus*: 120,000
    lines selected for ligature coverage (>18,000 unique ligatures, ~70% of what
    practical Urdu text uses). Rendering those lines with our own six-font
    renderer gives broader ligature *and* font coverage than the original images
    would have had.
    """
    import zipfile

    archive = Path(path).expanduser()
    if not archive.exists():
        raise FileNotFoundError(f"UPTI archive not found: {archive}")
    wanted = tuple(f"groundtruth/{split}/" for split in splits)
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(zf.namelist()):
            if not name.startswith(wanted) or not name.endswith(".txt"):
                continue
            text = zf.read(name).decode("utf-8", errors="replace").strip()
            if len(text) >= min_chars:
                yield " ".join(text.split())


def write_corpus(lines: Iterable[str], path: str | Path, limit: int | None = None) -> int:
    """Write one document per line, deduplicated, and return the count written."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    written = 0
    with target.open("w", encoding="utf-8") as handle:
        for line in lines:
            text = line.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            handle.write(text + "\n")
            written += 1
            if limit is not None and written >= limit:
                break
    return written
