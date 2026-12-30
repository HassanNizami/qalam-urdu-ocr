"""MCP server package for Qalam Urdu OCR.

Everything is resolved lazily so that ``import qalam_ocr.mcp_server`` works without
the optional ``mcp``/``pydantic`` dependencies installed; only actually using a
tool requires them.
"""

from __future__ import annotations

_SCHEMAS = {
    "BatchItemModel",
    "BatchResponse",
    "ModelInfoModel",
    "ModelsResponse",
    "NormalizeResponse",
    "OcrBlockModel",
    "OcrResponse",
    "ScoreReportModel",
    "ScoreResponse",
}
_SERVER = {"create_server", "main", "reset_runtime", "mcp", "load_image"}

__all__ = sorted(_SCHEMAS | _SERVER)


def __getattr__(name: str):
    if name in _SCHEMAS:
        from . import schemas as _schemas
        return getattr(_schemas, name)
    if name in _SERVER:
        from . import server as _server
        return getattr(_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
