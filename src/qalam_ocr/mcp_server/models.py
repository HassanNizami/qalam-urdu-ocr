"""Checkpoint registry for the MCP server.

Each model name maps to one checkpoint, configured by an environment variable (or
a repo default). The newsprint model and a future documents model ship in one
product; callers choose with the ``model`` argument of the OCR tools.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["MODELS", "ModelUnavailable", "available", "backend_kind", "is_configured", "resolve"]

# Newsprint is served by the fine-tuned UTRNet-Large state dict when this is set.
UTRNET_CKPT_ENV = "QALAM_UTRNET_CKPT"

# ``default`` is None for every model on purpose: the repo's only newsprint
# candidate (data/external/utrnet/UTRNet-Large.pth) is a raw UTRNet state dict, not
# a checkpoint the transformers backend can load, so it must not become the default
# path for ``model="newsprint"`` (that would silently change current behaviour).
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
        "license": "MIT (planned)",
        "notes": "clean documents/renders",
    },
}


class ModelUnavailable(LookupError):
    """A named model has no usable checkpoint; the message names the env var."""


def _configured(name: str) -> tuple[str, str] | None:
    """``(raw path, env var it came from)`` for *name*, or None when unconfigured.

    For ``newsprint``, ``QALAM_UTRNET_CKPT`` wins over ``QALAM_MODEL_NEWSPRINT``: when
    the UTRNet checkpoint is set, newsprint is served by UTRNet (see :func:`backend_kind`).
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {sorted(MODELS)}")
    if name == "newsprint":
        utrnet = os.environ.get(UTRNET_CKPT_ENV, "").strip()
        if utrnet:
            return utrnet, UTRNET_CKPT_ENV
    spec = MODELS[name]
    raw = os.environ.get(str(spec["env"]), "").strip() or spec["default"]
    return (str(raw), str(spec["env"])) if raw else None


def is_configured(name: str) -> bool:
    """True when the env var is set or a repo default exists (path not checked)."""
    return _configured(name) is not None


def backend_kind(name: str) -> str:
    """Backend kind that serves *name*: ``utrnet`` for newsprint when QALAM_UTRNET_CKPT is set."""
    if name == "newsprint" and os.environ.get(UTRNET_CKPT_ENV, "").strip():
        return "utrnet"
    return "transformers"


def resolve(name: str) -> tuple[Path, dict[str, object]]:
    """Return ``(checkpoint_path, spec)`` for *name*, or raise :class:`ModelUnavailable`."""
    configured = _configured(name)
    spec = MODELS[name]
    if configured is None:
        raise ModelUnavailable(
            f"model {name!r} is not installed: set {spec['env']} to its checkpoint path "
            f"({spec['notes']}; license {spec['license']})")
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
