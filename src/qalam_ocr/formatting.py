"""Conservative typography cleanup for Urdu OCR output.

This module is a post-normalization formatting layer: it only adjusts whitespace
around punctuation and at line edges. It never changes letters, digits, or
diacritics, and it preserves line breaks, so it cannot turn one word into another
or hide a recognition error. It is deliberately dependency-free (stdlib only) so
the MCP server and offline tools can import it cheaply.

The rules are typographic and language-agnostic rather than tuned to a benchmark:

* fold Unicode horizontal spaces to ASCII spaces and collapse runs;
* trim line edges;
* remove spaces before closing punctuation (``، ؛ ؟ ! . , : ; ) ] }``);
* remove spaces after opening brackets (``( [ {``);
* put one space after Urdu punctuation (``، ؛ ؟``) and closing brackets when the
  next character is directly attached text.

Spaces between digits and letters are intentionally left alone: Urdu print mixes
attached and detached forms and changing them can turn correct transcription into
wrong spacing.
"""

from __future__ import annotations

import re

__all__ = ["clean_formatting"]

_SPACE_CHARS = frozenset(
    ["\u00a0", "\u1680", "\u202f", "\u205f", "\u3000"]
    + [chr(cp) for cp in range(0x2000, 0x200B)]
)
_HSPACE_RE = re.compile(r"[ \t]+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r" +([،؛؟!.,:;)\]}])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{]) +")
_SPACE_AFTER_URDU_PUNCT_RE = re.compile(r"([،؛؟])(?=[^\s،؛؟!.,:;)\]}-])")
_SPACE_AFTER_CLOSE_RE = re.compile(r"([)\]])(?=[^\s،؛؟!.,:;)\]}])")


def _clean_line(line: str) -> str:
    for ch in _SPACE_CHARS:
        if ch in line:
            line = line.replace(ch, " ")
    line = _HSPACE_RE.sub(" ", line).strip()
    if not line:
        return ""
    line = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", line)
    line = _SPACE_AFTER_OPEN_RE.sub(r"\1", line)
    line = _SPACE_AFTER_URDU_PUNCT_RE.sub(r"\1 ", line)
    line = _SPACE_AFTER_CLOSE_RE.sub(r"\1 ", line)
    return line


def clean_formatting(text: str) -> str:
    """Apply conservative punctuation/whitespace cleanup, preserving newlines.

    The function is idempotent: ``clean_formatting(clean_formatting(t))`` equals
    ``clean_formatting(t)``. It raises ``TypeError`` for non-string input.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_formatting() expects str, got {type(text).__name__}")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(_clean_line(line) for line in text.split("\n"))
