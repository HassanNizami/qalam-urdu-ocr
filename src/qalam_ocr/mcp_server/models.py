"""Checkpoint registry for the MCP server.

Each model name maps to one checkpoint, configured by an environment variable or
a shared ``QALAM_MODELS_DIR`` directory of standard filenames. The newspaper
research model, the clean-room document recogniser, and the three Qalam OS
specialists ship in one product; callers choose with the ``model`` argument of
the OCR tools and can inspect the registry with the ``urdu_models`` tool.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "MODELS",
    "MODELS_DIR_ENV",
    "ModelUnavailable",
    "available",
    "backend_kind",
    "describe",
    "is_configured",
    "resolve",
]

# Optional directory that holds the standard checkpoint filenames below.
MODELS_DIR_ENV = "QALAM_MODELS_DIR"

# Newsprint is served by the fine-tuned UTRNet-Large state dict when this is set.
UTRNET_CKPT_ENV = "QALAM_UTRNET_CKPT"

# ``default`` is None for every model on purpose: the repo's only newsprint
# candidate (data/external/utrnet/UTRNet-Large.pth) is a raw UTRNet state dict, not
# a checkpoint the transformers backend can load, and local trained weights live
# outside git under data/models. Point an env var or QALAM_MODELS_DIR at them so
# missing-model errors stay actionable.
#
# The owned HRNet models use the checkpoint's saved img_h/img_w with adaptive width;
# legacy 70M specialists without metadata fall back to img_w=160 / max_w=800, which
# measured equivalent to fixed-800 serving on a 40-line synthetic check.
MODELS: dict[str, dict[str, object]] = {
    "newsprint": {
        "env": "QALAM_MODEL_NEWSPRINT",
        "default": None,
        "license": "CC BY-NC-SA 4.0",
        "notes": "scanned newspaper pages",
    },
    "docs": {
        "env": "QALAM_MODEL_DOCS",
        "default": None,
        "filename": "qalam-os-docs.pt",
        "license": "Apache-2.0 (clean-room; model uncertified)",
        "notes": "clean documents/renders; owned HRNet+BiLSTM+CTC line recogniser",
        "kind": "owned",
    },
    "print": {
        "env": "QALAM_MODEL_PRINT",
        "default": None,
        "filename": "qalam-1-print-v5-replay-70m.pt",
        "license": "OS data basis: ALTO attribution + own OFL renders (model uncertified)",
        "notes": "historical print specialist; Qalam-1 HRNet-w48+BiLSTM+CTC, 260 classes",
        "kind": "owned",
    },
    "handwriting": {
        "env": "QALAM_MODEL_HANDWRITING",
        "default": None,
        "filename": "qalam-2-handwriting-v2-70m.pt",
        "license": "OS data basis: NUST CC BY 4.0 + PUCIT CC0 + own OFL renders (model uncertified)",
        "notes": "handwriting specialist; Qalam-2 HRNet-w48+BiLSTM+CTC, 260 classes",
        "kind": "owned",
    },
    "newspaper": {
        "env": "QALAM_MODEL_NEWSPAPER",
        "default": None,
        "filename": "qalam-3-newspaper-70m.pt",
        "license": "OS data basis: mined newspaper lines + own renders (model uncertified)",
        "notes": "newspaper specialist; Qalam-3 HRNet-w48+BiLSTM+CTC, 260 classes",
        "kind": "owned",
    },
}


class ModelUnavailable(LookupError):
    """A named model has no usable checkpoint; the message names the env var."""


def _configured(name: str) -> tuple[str, str] | None:
    """``(raw path, source env var)`` for *name*, or None when unconfigured.

    Precedence: the model's own environment variable, then ``QALAM_MODELS_DIR``
    with the standard filename, then a repo default if one exists. For
    ``newsprint``, ``QALAM_UTRNET_CKPT`` wins over ``QALAM_MODEL_NEWSPRINT``: when
    the UTRNet checkpoint is set, newsprint is served by UTRNet (see
    :func:`backend_kind`).
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {sorted(MODELS)}")
    if name == "newsprint":
        utrnet = os.environ.get(UTRNET_CKPT_ENV, "").strip()
        if utrnet:
            return utrnet, UTRNET_CKPT_ENV
    spec = MODELS[name]
    raw = os.environ.get(str(spec["env"]), "").strip()
    if raw:
        return raw, str(spec["env"])
    directory = os.environ.get(MODELS_DIR_ENV, "").strip()
    filename = spec.get("filename")
    if directory and filename:
        return str(Path(directory).expanduser() / str(filename)), MODELS_DIR_ENV
    default = spec["default"]
    return (str(default), str(spec["env"])) if default else None


def is_configured(name: str) -> bool:
    """True when the env var, models dir, or a repo default is set (path not checked)."""
    return _configured(name) is not None


def backend_kind(name: str) -> str:
    """Backend kind that serves *name*.

    ``newsprint`` uses ``utrnet`` when QALAM_UTRNET_CKPT is set; registry entries
    may declare their own ``kind`` (the owned HRNet models use ``owned``);
    everything else uses ``transformers``.
    """
    if name == "newsprint" and os.environ.get(UTRNET_CKPT_ENV, "").strip():
        return "utrnet"
    spec = MODELS.get(name)
    if spec is not None and spec.get("kind"):
        return str(spec["kind"])
    return "transformers"


def resolve(name: str) -> tuple[Path, dict[str, object]]:
    """Return ``(checkpoint_path, spec)`` for *name*, or raise :class:`ModelUnavailable`."""
    configured = _configured(name)
    spec = MODELS[name]
    if configured is None:
        raise ModelUnavailable(
            f"model {name!r} is not installed: set {spec['env']} (or {MODELS_DIR_ENV} "
            f"with {spec.get('filename', 'the standard filename')}) to its checkpoint "
            f"path ({spec['notes']}; license {spec['license']})")
    raw, env = configured
    path = Path(raw).expanduser()
    if not path.exists():
        raise ModelUnavailable(
            f"model {name!r}: checkpoint not found at {path} (from {env}); "
            "point the variable at an existing file")
    return path, spec


def available() -> dict[str, dict[str, object]]:
    """Models whose checkpoint path exists, each spec with its resolved ``path``."""
    found: dict[str, dict[str, object]] = {}
    for name in MODELS:
        try:
            path, spec = resolve(name)
        except ModelUnavailable:
            continue
        found[name] = {**spec, "path": str(path)}
    return found


def describe() -> list[dict[str, object]]:
    """Inventory of every registry model: configured, available, path, kind, licence.

    Unconfigured models are normal data (``available=false``, ``error=null``); a
    configured but missing path reports its error instead of hiding the problem.
    """
    rows: list[dict[str, object]] = []
    for name, spec in MODELS.items():
        configured = is_configured(name)
        path: str | None = None
        error: str | None = None
        try:
            resolved, _ = resolve(name)
        except ModelUnavailable as exc:
            if configured:
                error = str(exc)
        else:
            path = str(resolved)
        rows.append({
            "name": name,
            "configured": configured,
            "available": path is not None,
            "env": str(spec["env"]),
            "backend_kind": backend_kind(name),
            "license": str(spec["license"]),
            "notes": str(spec["notes"]),
            "path": path,
            "error": error,
        })
    return rows
