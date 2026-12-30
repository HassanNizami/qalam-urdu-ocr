"""MCP server exposing Urdu OCR and scoring tools.

Transports
----------
``stdio``            default; what Claude Desktop, Cursor, Windsurf, Zed and
                     DeepAI Code launch as a subprocess.
``streamable-http``  for a deployed/remote server.

The server is thin on purpose: it validates inputs, calls
:mod:`qalam_ocr.engine` / :mod:`qalam_ocr.metrics`, and returns structured
results. Model-dependent tools report ``ok=false`` with an actionable message
when no backend is configured, so the server is installable and testable before
weights exist.
"""

from __future__ import annotations

import base64
import glob as globlib
import inspect
import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.request import urlopen

from PIL import Image

from .. import __version__
from ..engine.backend import BackendUnavailable, EchoBackend, OcrBackend, build_backend
from ..engine.pipeline import PagePipeline
from ..formatting import clean_formatting
from ..metrics import evaluate_all_presets, format_table
from ..normalization import EVAL, LENIENT, RAW, diagnose, normalize, normalize_digits
from ._compat import Context, _ServerBase
from .models import available, backend_kind, is_configured, resolve
from .models import describe as describe_models
from .router import Router
from .schemas import (
    BatchItemModel,
    BatchResponse,
    FormatTextResponse,
    ModelInfoModel,
    ModelsResponse,
    NormalizeResponse,
    OcrBlockModel,
    OcrResponse,
    ScoreReportModel,
    ScoreResponse,
)

__all__ = ["create_server", "main", "mcp"]

_PRESETS = {"raw": RAW, "eval": EVAL, "lenient": LENIENT}

# --------------------------------------------------------------------------
# Runtime (lazily built, cached)
# --------------------------------------------------------------------------

_backend: OcrBackend | None = None
_pipeline: PagePipeline | None = None
_checkpoint_pipelines: dict[str, PagePipeline] = {}
_router = Router()


def _get_backend(name: str = "newsprint") -> OcrBackend:
    """Backend for model *name*: its registry path, served by the registry's kind.

    ``utrnet`` when QALAM_UTRNET_CKPT is set (newsprint only). An unconfigured
    newsprint keeps the legacy single-model backend from QALAM_BACKEND, built once.
    """
    global _backend
    if name == "newsprint" and not is_configured(name):
        if _backend is None:
            _backend = build_backend()
        return _backend
    path, spec = resolve(name)
    kwargs: dict[str, object] = {"model_id": str(path)}
    kind = backend_kind(name)
    if kind != "transformers":  # no kind keeps the QALAM_BACKEND default
        kwargs["kind"] = kind
    options = spec.get("backend_options")
    if isinstance(options, dict):
        kwargs.update(options)
    return build_backend(**kwargs)


def _get_pipeline(name: str = "newsprint") -> PagePipeline:
    global _pipeline
    if name == "newsprint" and not is_configured(name):
        if _pipeline is None:
            _pipeline = PagePipeline(_get_backend(name))
        return _pipeline
    if name not in _checkpoint_pipelines:
        _checkpoint_pipelines[name] = PagePipeline(_get_backend(name))
    return _checkpoint_pipelines[name]


def _select_model(model: str) -> tuple[str, Path | None]:
    """Map an explicit ``model`` argument to ``(model_name, checkpoint)``.

    ``auto`` needs an image, so the OCR tools route it per image with
    :func:`_route_auto`. Without an image it picks ``docs`` when installed and
    ``newsprint`` otherwise. An unconfigured ``newsprint`` returns ``checkpoint=None``
    so the existing single-model backend is used unchanged. Any other missing
    checkpoint raises :class:`~qalam_ocr.mcp_server.models.ModelUnavailable`.
    """
    name = model
    if model == "auto":
        installed = available()
        if "docs" in installed:
            name = "docs"
        elif "newsprint" in installed:
            name = "newsprint"
        elif installed:
            name = next(iter(installed))
        else:
            name = "newsprint"
    if name == "newsprint" and not is_configured(name):
        return name, None
    checkpoint, _ = resolve(name)
    return name, checkpoint


def _route_auto(image: Image.Image) -> tuple[str, str]:
    """``(model, routed_by)`` for ``model="auto"``: the router's pick, or its fallback."""
    routed = _router.route(image)
    chosen = _router.route_available(image)
    return chosen, "router" if chosen == routed else "fallback"


def reset_runtime() -> None:
    """Drop cached backend/pipeline (used by tests and after env changes)."""
    global _backend, _pipeline
    _backend = None
    _pipeline = None
    _checkpoint_pipelines.clear()


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def _allowed_roots() -> list[Path] | None:
    raw = os.environ.get("QALAM_ALLOWED_ROOTS", "").strip()
    if not raw:
        return None
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def _check_path(path: Path) -> Path:
    roots = _allowed_roots()
    resolved = path.expanduser().resolve()
    if roots is not None and not any(
        resolved == root or root in resolved.parents for root in roots
    ):
        raise PermissionError(
            f"{resolved} is outside QALAM_ALLOWED_ROOTS ({', '.join(map(str, roots))})")
    return resolved


def load_image(image_source: str, allow_remote: bool | None = None) -> Image.Image:
    """Load an image from a local path, ``http(s)://`` URL or ``data:`` URI.

    Remote fetching is opt-in via ``allow_remote`` or ``QALAM_ALLOW_REMOTE=1``:
    the default keeps a local OCR server from making outbound requests.
    """
    src = image_source.strip()

    if src.startswith("data:"):
        header, _, payload = src.partition(",")
        if ";base64" not in header:
            raise ValueError("data URI must be base64 encoded (data:image/...;base64,...)")
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")

    if src.startswith(("http://", "https://")):
        permitted = allow_remote if allow_remote is not None else \
            os.environ.get("QALAM_ALLOW_REMOTE", "0") == "1"
        if not permitted:
            raise PermissionError(
                "remote image URLs are disabled; pass allow_remote=True or set "
                "QALAM_ALLOW_REMOTE=1")
        with urlopen(src, timeout=30) as response:  # noqa: S310 - explicit opt-in
            return Image.open(io.BytesIO(response.read())).convert("RGB")

    path = _check_path(Path(src))
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    return Image.open(path).convert("RGB")


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------

INSTRUCTIONS = """\
Urdu OCR and text-canonicalization tools.

Typical flow:
1. `urdu_models` to inspect every registered model (`newsprint`, `docs`, `print`,
   `handwriting`, `newspaper`) and which checkpoints are installed.
2. `urdu_ocr_image` on a scan, screenshot or photo to get Urdu text (optionally
   with per-region bounding boxes). The default `model="newsprint"` keeps the
   legacy single-model backend; `auto` routes the image to an installed specialist.
3. `urdu_normalize` when you already have Urdu text and need canonical Unicode
   (Arabic lookalikes folded to Urdu letters, presentation forms unfolded) or a
   label-quality check.
4. `urdu_format_text` to clean OCR formatting (whitespace and punctuation
   spacing without changing letters or digits), or pass `format_output=true`
   (the default) on the OCR tools.
5. `urdu_score` to measure CER/WER of predictions against references.

Notes:
- Scores are reported per normalization preset. `eval` is the headline number;
  `raw` shows surface error; `lenient` is an ablation, not a substitute.
- `urdu_ocr_image` returns a `confidence` in (0, 1] (the minimum over regions) and
  sets `abstained=true` when it falls below the `abstain_threshold` you pass, so
  uncertain pages can be routed to human review instead of trusted.
- `urdu_ocr_*` needs a model backend (QALAM_BACKEND / QALAM_MODEL_ID, or a
  registry checkpoint via QALAM_MODEL_* / QALAM_MODELS_DIR). Without one the tools
  return ok=false and an explanation instead of failing.
"""


def create_server(name: str = "qalam-urdu-ocr") -> Any:
    """Build the MCP server with all tools registered."""
    try:
        server = _ServerBase(name, instructions=INSTRUCTIONS)
    except TypeError:  # older SDKs without `instructions`
        server = _ServerBase(name)

    @server.tool()
    def urdu_models() -> ModelsResponse:
        """List all registry models, their purpose, licence, and checkpoint availability.

        Returns one row per model accepted by the OCR tools: `newsprint` (research
        UTRNet or legacy transformers), `docs` (owned clean-room HRNet document
        recogniser), `print`, `handwriting` and `newspaper` (Qalam OS specialists).
        An unconfigured row has `available=false` and `error=null`; a configured
        but missing/invalid path reports the actionable `error`.
        """
        try:
            return ModelsResponse(
                models=[ModelInfoModel(**row) for row in describe_models()])
        except Exception as exc:  # pragma: no cover - defensive
            return ModelsResponse(ok=False, error=f"{type(exc).__name__}: {exc}")

    @server.tool()
    def urdu_normalize(
        text: str,
        preset: Literal["raw", "eval", "lenient"] = "eval",
        digit_style: Literal["preserve", "ascii", "urdu"] = "preserve",
    ) -> NormalizeResponse:
        """Canonicalize Urdu text and report label-quality problems.

        Folds Arabic-keyboard letters (ي ك ه) to Urdu (ی ک ہ), unfolds Arabic
        presentation forms from PDF text layers, strips tatweel and invisible
        control characters, and normalizes whitespace. Diacritics are kept by
        default so the text stays faithful to the image.

        Args:
            text: Urdu text to canonicalize.
            preset: raw (encoding fixes only), eval (primary), lenient (also
                strips diacritics and folds digits to ASCII).
            digit_style: preserve, ascii (۰-۹ -> 0-9) or urdu (0-9 -> ۰-۹).
        """
        try:
            cfg = _PRESETS[preset]
            out = normalize(text, cfg)
            if digit_style != "preserve":
                out = normalize_digits(out, digit_style)
            return NormalizeResponse(
                input=text,
                normalized=out,
                preset=preset,
                changed=out != text,
                diagnostics=[d.to_dict() for d in diagnose(text)],
            )
        except Exception as exc:  # pragma: no cover - defensive
            return NormalizeResponse(
                ok=False, input=text, normalized="", preset=preset,
                changed=False, error=f"{type(exc).__name__}: {exc}")

    @server.tool()
    def urdu_format_text(text: str) -> FormatTextResponse:
        """Clean OCR formatting without changing letters or digits.

        Applies conservative typography cleanup: folds Unicode horizontal spaces,
        collapses runs, trims line edges, removes spaces before closing punctuation
        and after opening brackets, and puts a space after Urdu punctuation or
        closing brackets when text is directly attached. Line breaks are preserved.

        This is a formatting layer, not spell correction or digit recognition; use
        `urdu_normalize` first when Unicode canonicalization is also needed.
        """
        try:
            formatted = clean_formatting(text)
            return FormatTextResponse(
                input=text,
                formatted=formatted,
                changed=formatted != text,
            )
        except Exception as exc:  # pragma: no cover - defensive
            return FormatTextResponse(
                ok=False, input=text, formatted="", changed=False,
                error=f"{type(exc).__name__}: {exc}")

    @server.tool()
    def urdu_score(
        references: list[str],
        hypotheses: list[str],
        split: str = "unspecified",
        presets: list[Literal["raw", "eval", "lenient"]] | None = None,
        worst_examples: int = 5,
    ) -> ScoreResponse:
        """Score Urdu OCR predictions with CER, WER and chrF, per normalization preset.

        Both lists must be aligned: hypotheses[i] is the prediction for
        references[i]. CER is computed per example and averaged, matching how the
        Urdu OCR benchmarks report it. 95% intervals come from resampling the
        examples, so treat small differences on few images as inconclusive.

        Args:
            references: Ground-truth transcriptions.
            hypotheses: Model predictions, same order and length.
            split: Label for the report, e.g. "unb_eval" or "utr_real".
            presets: Presets to report; defaults to raw + eval.
            worst_examples: How many highest-CER pairs to return for analysis.
        """
        try:
            if len(references) != len(hypotheses):
                raise ValueError(
                    f"references ({len(references)}) and hypotheses "
                    f"({len(hypotheses)}) must have the same length")
            chosen = [_PRESETS[p] for p in (presets or ["raw", "eval"])]
            reports = evaluate_all_presets(
                references, hypotheses, split=split, presets=chosen, keep_examples=True)

            primary = reports.get("eval") or reports[chosen[0].name]
            ordered = sorted(primary.examples, key=lambda e: e.cer, reverse=True)
            worst = [
                {
                    "index": ex.index,
                    "cer": ex.cer,
                    "reference": references[ex.index][:400],
                    "hypothesis": hypotheses[ex.index][:400],
                    "hallucination": ex.hallucination,
                    "repetition": ex.repetition,
                }
                for ex in ordered[:max(0, worst_examples)]
            ]
            return ScoreResponse(
                reports={
                    key: ScoreReportModel(**report.to_dict()) for key, report in reports.items()
                },
                table=format_table(list(reports.values())),
                worst_examples=worst,
            )
        except Exception as exc:
            return ScoreResponse(ok=False, error=f"{type(exc).__name__}: {exc}")

    @server.tool()
    def urdu_ocr_image(
        image_source: str,
        output_format: Literal["text", "markdown", "json_lines"] = "text",
        mode: Literal["auto", "direct", "columns"] = "auto",
        normalize_output: bool = True,
        format_output: bool = True,
        digit_style: Literal["preserve", "ascii", "urdu"] = "preserve",
        allow_remote: bool = False,
        abstain_threshold: float | None = None,
        model: Literal["newsprint", "docs", "print", "handwriting", "newspaper", "auto"] = "newsprint",
    ) -> OcrResponse:
        """Transcribe Urdu text from an image (line, paragraph, page or screenshot).

        Large or multi-column images are cut into line regions and read
        right-to-left; small images are deskewed and decoded directly.

        Args:
            image_source: Local file path, http(s) URL, or data:image/...;base64 URI.
            output_format: text, markdown, or json_lines (one JSON array of lines).
            mode: auto (decide from layout), direct (single decode), columns (segment).
            normalize_output: Canonicalize Urdu Unicode in the output.
            format_output: Apply conservative formatting cleanup (punctuation and
                whitespace spacing only; letters/digits are never changed). Raw
                backend text is still returned in `raw_text`.
            digit_style: Digit script in the output.
            allow_remote: Permit fetching http(s) URLs.
            abstain_threshold: Confidence in (0, 1] below which the page is flagged
                for human review (``abstained=true``). Omit to disable abstention.
                Confidence is the minimum over regions and is a *raw* model score,
                so calibrate it first with :mod:`qalam_ocr.calibration` if you are
                choosing a threshold from data.
            model: newsprint (scanned newspaper pages, default), docs (clean
                documents/renders), print (printed book/scan lines), handwriting
                (Urdu handwriting lines), newspaper (newspaper line crops), or
                auto (route the image with the heuristic router, then fall back
                to an installed specialist). The owned HRNet+BiLSTM+CTC line
                models use the checkpoint paths from QALAM_MODEL_DOCS /
                QALAM_MODEL_PRINT / QALAM_MODEL_HANDWRITING /
                QALAM_MODEL_NEWSPAPER or the shared QALAM_MODELS_DIR; newsprint
                uses QALAM_UTRNET_CKPT or QALAM_MODEL_NEWSPRINT.
        """
        name = model
        routed_by: str | None = None
        image: Image.Image | None = None
        if model == "auto":
            try:
                image = load_image(image_source, allow_remote=allow_remote)
            except Exception as exc:
                return OcrResponse(
                    ok=False, model=name, error=f"{type(exc).__name__}: {exc}")
            name, routed_by = _route_auto(image)
        try:
            name, _ = _select_model(name)
            pipeline = _get_pipeline(name)
        except Exception as exc:
            return OcrResponse(ok=False, model=name, error=f"backend unavailable: {exc}")

        if image is None:
            try:
                image = load_image(image_source, allow_remote=allow_remote)
            except Exception as exc:
                return OcrResponse(
                    ok=False, model=name, error=f"{type(exc).__name__}: {exc}")

        try:
            result = pipeline.run(
                image,
                mode=mode,
                output_format=output_format,
                normalize_output=normalize_output,
                digit_style=digit_style,
                abstain_threshold=abstain_threshold,
                format_output=format_output,
            )
        except BackendUnavailable as exc:
            return OcrResponse(
                ok=False,
                model=name,
                error=f"backend unavailable: {exc}",
                backend={"backend": os.environ.get("QALAM_BACKEND", "transformers")},
            )
        except Exception as exc:
            return OcrResponse(ok=False, model=name, error=f"{type(exc).__name__}: {exc}")

        return OcrResponse(
            ok=True,
            model=name,
            routed_by=routed_by,
            text=result.text,
            raw_text=result.raw_text,
            format=result.output_format,
            mode=result.mode,
            resolved_mode=result.resolved_mode,
            backend=result.backend,
            preprocessing=result.preprocessing,
            formatting=result.formatting,
            processing_ms=result.processing_ms,
            block_count=len(result.blocks),
            blocks=[
                OcrBlockModel(order=b.order, bbox=list(b.bbox) if b.bbox else None,
                              column=b.column, text=b.text, confidence=b.confidence)
                for b in result.blocks
            ],
            confidence=result.confidence,
            abstained=result.abstained,
            abstain_threshold=result.abstain_threshold,
        )

    @server.tool()
    def urdu_ocr_pdf(
        pdf_path: str,
        pages: str | None = None,
        dpi: int = 200,
        output_format: Literal["text", "markdown"] = "markdown",
        mode: Literal["auto", "direct", "columns"] = "auto",
        format_output: bool = True,
        model: Literal["newsprint", "docs", "print", "handwriting", "newspaper", "auto"] = "newsprint",
    ) -> OcrResponse:
        """OCR a PDF by rasterizing pages and running the page pipeline on each.

        Useful for scanned Urdu books. Page text layers are ignored on purpose:
        this is for documents where the text layer is missing or garbage.

        Args:
            pdf_path: Path to the PDF.
            pages: Page selection like "1-5,8" (1-based, inclusive). Default: all.
            dpi: Rasterization resolution; 200-300 for scans, 400 for small type.
            output_format: text or markdown (pages separated by headers).
            mode: auto, direct, or columns.
            format_output: Apply conservative formatting cleanup per page.
            model: newsprint (default), docs, print, handwriting, newspaper, or
                auto (see urdu_ocr_image).
        """
        try:
            import pypdfium2 as pdfium  # optional dependency
        except ImportError:
            return OcrResponse(
                ok=False,
                error="urdu_ocr_pdf needs pypdfium2; install `qalam-urdu-ocr[pdf]`.")

        try:
            path = _check_path(Path(pdf_path))
            if not path.exists():
                raise FileNotFoundError(f"PDF path not found: {path}")
            document = pdfium.PdfDocument(str(path))
            total = len(document)
            indexes = _parse_pages(pages, total)
            name, _ = _select_model(model)
            pipeline = _get_pipeline(name)
        except BackendUnavailable as exc:
            return OcrResponse(ok=False, error=f"backend unavailable: {exc}")
        except Exception as exc:
            return OcrResponse(ok=False, model=model, error=f"{type(exc).__name__}: {exc}")

        sections: list[str] = []
        raw_sections: list[str] = []
        blocks: list[OcrBlockModel] = []
        modes: set[str] = set()
        elapsed = 0
        changed_pages = 0
        for page_no in indexes:
            try:
                page = document[page_no]
                bitmap = page.render(scale=dpi / 72)
                image = bitmap.to_pil().convert("RGB")
                result = pipeline.run(
                    image, mode=mode, output_format="text", format_output=format_output)
            except BackendUnavailable as exc:
                return OcrResponse(ok=False, error=f"backend unavailable: {exc}")
            except Exception as exc:
                return OcrResponse(
                    ok=False, error=f"page {page_no + 1}: {type(exc).__name__}: {exc}")
            elapsed += result.processing_ms
            modes.add(result.resolved_mode)
            sections.append(f"## Page {page_no + 1}\n\n{result.text.strip()}")
            raw_sections.append(f"## Page {page_no + 1}\n\n{result.raw_text.strip()}")
            if result.formatting.get("changed") or result.formatting.get("changed_blocks"):
                changed_pages += 1
            for block in result.blocks:
                blocks.append(OcrBlockModel(
                    order=block.order,
                    bbox=list(block.bbox) if block.bbox else None,
                    column=block.column,
                    text=block.text,
                    confidence=block.confidence,
                ))

        text = "\n\n".join(sections)
        raw_text = "\n\n".join(raw_sections)
        return OcrResponse(
            ok=True,
            model=name,
            text=text if output_format == "markdown" else _strip_headers(text),
            raw_text=(raw_text if output_format == "markdown"
                      else _strip_headers(raw_text)),
            format=output_format,
            mode=mode,
            resolved_mode=",".join(sorted(modes)),
            backend=pipeline.backend.describe(),
            formatting={"format_output": format_output, "changed_pages": changed_pages},
            processing_ms=elapsed,
            block_count=len(blocks),
            blocks=blocks,
            confidence=(
                min((b.confidence for b in blocks if b.confidence is not None),
                    default=None)
            ),
        )

    @server.tool()
    async def urdu_ocr_batch(
        paths: list[str],
        output_jsonl: str = "qalam_ocr_output.jsonl",
        mode: Literal["auto", "direct", "columns"] = "auto",
        format_output: bool = True,
        model: Literal["newsprint", "docs", "print", "handwriting", "newspaper", "auto"] = "newsprint",
        ctx: Context | None = None,
    ) -> BatchResponse:
        """OCR many image files and write them to a JSONL corpus file.

        One JSON object per line with path, text, blocks and timing, so a run can
        be resumed by skipping paths already present in the output file.

        Args:
            paths: Image files or directories (directories are scanned for images).
            output_jsonl: Destination JSONL path.
            mode: auto, direct, or columns.
            format_output: Apply conservative formatting cleanup to each output.
            model: newsprint (default), docs, print, handwriting, newspaper, or
                auto (see urdu_ocr_image).
            ctx: Injected by the MCP runtime for progress reporting.
        """
        try:
            files = _expand_paths(paths)
        except Exception as exc:
            return BatchResponse(ok=False, error=f"{type(exc).__name__}: {exc}")
        if not files:
            return BatchResponse(ok=False, error="no image files matched the request")

        try:
            name, _ = _select_model(model)
            pipeline = _get_pipeline(name)
        except Exception as exc:
            return BatchResponse(ok=False, error=f"backend unavailable: {exc}")

        out_path = Path(output_jsonl).expanduser()
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        items: list[BatchItemModel] = []
        done = 0
        with out_path.open("a", encoding="utf-8") as handle:
            for index, file_path in enumerate(files):
                if ctx is not None:
                    try:
                        reporting = ctx.report_progress(
                            index, len(files), f"{file_path.name}")
                        if inspect.isawaitable(reporting):
                            await reporting
                    except Exception:  # progress is best-effort only
                        pass
                try:
                    image = Image.open(file_path).convert("RGB")
                    result = pipeline.run(
                        image, mode=mode, format_output=format_output)
                    handle.write(json.dumps({
                        "path": str(file_path),
                        "text": result.text,
                        "raw_text": result.raw_text,
                        "formatting": result.formatting,
                        "blocks": [b.to_dict() for b in result.blocks],
                        "resolved_mode": result.resolved_mode,
                        "processing_ms": result.processing_ms,
                    }, ensure_ascii=False) + "\n")
                    items.append(BatchItemModel(
                        path=str(file_path), ok=True,
                        resolved_mode=result.resolved_mode,
                        processing_ms=result.processing_ms,
                        text=result.text[:500]))
                    done += 1
                except BackendUnavailable as exc:
                    return BatchResponse(
                        ok=False, processed=done, error=f"backend unavailable: {exc}")
                except Exception as exc:
                    items.append(BatchItemModel(
                        path=str(file_path), ok=False,
                        error=f"{type(exc).__name__}: {exc}"))

        failed = sum(1 for item in items if not item.ok)
        return BatchResponse(
            ok=done > 0, processed=done, failed=failed,
            output_jsonl=str(out_path), items=items, model=name,
        )

    return server


def _parse_pages(spec: str | None, total: int) -> list[int]:
    """Parse a 1-based page selection such as ``"1-5,8"`` into 0-based indexes."""
    if spec is None or not spec.strip():
        return list(range(total))
    indexes: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_s, _, end_s = chunk.partition("-")
            start, end = int(start_s), int(end_s)
        else:
            start = end = int(chunk)
        if start < 1 or end > total or start > end:
            raise ValueError(f"page range {chunk!r} is outside 1..{total}")
        indexes.extend(range(start - 1, end))
    return indexes


def _strip_headers(markdown: str) -> str:
    return "\n\n".join(
        line for line in markdown.split("\n") if not line.startswith("## Page ")
    ).strip()


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def _expand_paths(paths: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for entry in paths:
        path = _check_path(Path(entry))
        if path.is_dir():
            files.extend(sorted(
                p for p in path.rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES))
        elif any(ch in entry for ch in "*?[]"):
            files.extend(sorted(Path(p) for p in globlib.glob(entry, recursive=True)))
        else:
            files.append(path)
    seen: set[Path] = set()
    unique: list[Path] = []
    for file in files:
        if file not in seen:
            seen.add(file)
            unique.append(file)
    return unique


def main(argv: Sequence[str] | None = None) -> None:
    """Console entry point: ``qalam-urdu-ocr [--transport stdio|streamable-http]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="qalam-urdu-ocr",
        description="Urdu OCR MCP server: OCR images/PDFs, canonicalize Urdu text, score CER/WER.",
    )
    parser.add_argument("--transport", default="stdio",
                        choices=["stdio", "streamable-http", "sse"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--version", action="version", version=f"qalam-urdu-ocr {__version__}")
    parser.add_argument("--echo-backend", action="store_true",
                        help="use the deterministic echo backend (no model needed)")
    args = parser.parse_args(argv)

    if args.echo_backend:
        global _backend
        _backend = EchoBackend()

    server = create_server()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)


mcp = create_server()
