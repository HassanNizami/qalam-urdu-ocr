"""UTRNet-Large backend: the fine-tuned newsprint recogniser behind the MCP server.

Runs the vendor UTRNet code (HRNet + DBiLSTM + CTC, 32 px high) with the same steps
as ``kaggle/utrnet_eval.py``: detect text lines (``qalam_ocr.preprocess.layout_rtl``),
crop, mirror and resize to height 32 keeping the aspect ratio, pad to one width per
page, then greedy CTC or CTC prefix beam search with a character LM.

Torch and the vendor repo are imported lazily on first ``generate`` call, so importing
this module never loads a model. Paths come from ``QALAM_UTRNET_REPO`` (the vendor
checkout) and ``QALAM_UTRNET_CKPT`` (the state dict) unless passed explicitly. The
``prompt`` argument is ignored: this is a line recogniser, not an instruction model.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from ..ctc_beam import prefix_beam_search
from ..lm import CharLM
from ..preprocess.layout_rtl import crop, detect_layout
from .backend import BackendUnavailable

__all__ = ["UtrnetBackend", "block_width", "REPO_ENV", "CKPT_ENV"]

REPO_ENV = "QALAM_UTRNET_REPO"
CKPT_ENV = "QALAM_UTRNET_CKPT"

IMG_H = 32
# Upper bound on the pad width of a page: the widest line's true aspect, not a squeeze.
PAD_CAP = 800
PAD_MULTIPLE = 8
BATCH_SIZE = 16


def block_width(
    pieces: Sequence[Image.Image], img_h: int = IMG_H, cap: int = PAD_CAP,
    multiple: int = PAD_MULTIPLE,
) -> int:
    """One pad width for a block: the widest line at its true aspect, capped and rounded.

    Same rule as ``kaggle/utrnet_eval.block_width``. Splitting wide lines into 400 px
    chunks cut characters at the seams, so lines are padded to their real width instead.
    """
    widest = 0
    for piece in pieces:
        w, h = piece.size
        widest = max(widest, int(np.ceil(img_h * w / h)))
    widest = min(widest, cap)
    return max(multiple, int(np.ceil(widest / multiple) * multiple))


def _released_opt() -> SimpleNamespace:
    """The configuration UTRNet-Large was released with (matches kaggle's ``Opt``)."""
    return SimpleNamespace(
        imgH=IMG_H, imgW=400, rgb=False, num_fiducial=20, input_channel=1,
        output_channel=32, hidden_size=256, FeatureExtraction="HRNet",
        SequenceModeling="DBiLSTM", Prediction="CTC", batch_max_length=200,
    )


def _install_shims(np_mod: Any, torch_utils: Any) -> None:
    """Patch two APIs the 2023 vendor repo uses but NumPy 2 / PyTorch 2 removed."""
    if not hasattr(np_mod, "sctypes"):
        np_mod.sctypes = {
            "int": [np_mod.int8, np_mod.int16, np_mod.int32, np_mod.int64],
            "uint": [np_mod.uint8, np_mod.uint16, np_mod.uint32, np_mod.uint64],
            "float": [np_mod.float16, np_mod.float32, np_mod.float64],
            "complex": [np_mod.complex64, np_mod.complex128],
            "others": [np_mod.bool_, np_mod.object_, np_mod.bytes_, np_mod.str_],
        }
    if not hasattr(torch_utils, "_accumulate"):
        torch_utils._accumulate = lambda iterable: itertools.accumulate(iterable)


def _existing(value: Any, env: str, what: str, *, directory: bool) -> Path:
    """Resolve *value* (or *env*) to an existing path or raise BackendUnavailable."""
    raw = str(value).strip() if value is not None else ""
    if not raw:
        raw = os.environ.get(env, "").strip()
    if not raw:
        raise BackendUnavailable(f"{env} is not set: point it at the {what}")
    path = Path(raw).expanduser()
    ok = path.is_dir() if directory else path.is_file()
    if not ok:
        raise BackendUnavailable(f"{env}: {what} not found at {path}")
    return path


def _normalise_beam(beam: dict[str, Any] | str | Path | None) -> dict[str, Any] | None:
    """Accept a frozen beam_params.json path or a dict with alpha, beta, beam and lm."""
    if beam is None:
        return None
    if isinstance(beam, Mapping):
        cfg: Mapping[str, Any] = beam
        source = "dict"
    else:
        path = Path(beam).expanduser()
        if not path.is_file():
            raise BackendUnavailable(f"beam config not found at {path}")
        cfg = json.loads(path.read_text(encoding="utf-8"))
        source = str(path)
    try:
        alpha, beta, width = float(cfg["alpha"]), float(cfg["beta"]), int(cfg["beam"])
        lm_ref = cfg["lm"]
    except KeyError as exc:
        raise BackendUnavailable(f"beam config {source} is missing {exc}") from exc
    if isinstance(lm_ref, CharLM):
        lm = lm_ref
    else:
        declared = Path(str(lm_ref))
        lm_path = declared
        if not lm_path.exists() and isinstance(beam, (str, Path)):
            lm_path = Path(beam).expanduser().parent / declared.name
        if not lm_path.is_file():
            raise BackendUnavailable(f"beam config {source}: LM {lm_ref} not found")
        lm = CharLM.load(lm_path)
    return {"alpha": alpha, "beta": beta, "beam": width, "lm": lm, "source": source}


class UtrnetBackend:
    """UTRNet-Large page transcriber on CPU (or any torch device)."""

    name = "utrnet"

    def __init__(
        self,
        repo: Path | str | None = None,
        ckpt: Path | str | None = None,
        beam: dict[str, Any] | str | Path | None = None,
        device: str = "cpu",
        model_id: str | None = None,
    ) -> None:
        # ``model_id`` is the alias the server passes for "the checkpoint path".
        if ckpt is None and model_id is not None:
            ckpt = model_id
        self.repo = _existing(repo, REPO_ENV, "UTRNet repo checkout", directory=True)
        self.ckpt = _existing(ckpt, CKPT_ENV, "UTRNet checkpoint (.pth)", directory=False)
        self.device = device
        self.beam = _normalise_beam(beam)
        self._model: Any = None
        self._converter: Any = None
        self._normalize_pad: Any = None
        self._torch: Any = None

    # -- lazy loading ------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import torch._utils
        except ImportError as exc:  # pragma: no cover - depends on host
            raise BackendUnavailable(
                f"utrnet backend needs torch; install it in this environment (import error: {exc})"
            ) from exc
        _install_shims(np, torch._utils)
        if not (self.repo / "model.py").is_file():
            raise BackendUnavailable(
                f"{REPO_ENV}: no model.py in {self.repo}; point it at the UTRNet repo checkout")
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        try:
            from dataset import NormalizePAD
            from model import Model
            from utils import CTCLabelConverter
        except ImportError as exc:
            raise BackendUnavailable(
                f"could not import the UTRNet repo at {self.repo} ({exc})") from exc

        glyphs = "".join(
            line.strip("\n") for line in
            (self.repo / "UrduGlyphs.txt").read_text(encoding="utf-8").splitlines(True))
        opt = _released_opt()
        opt.character = glyphs + " "
        converter = CTCLabelConverter(opt.character)
        opt.num_class = len(converter.character)
        opt.device = self.device
        model = Model(opt)

        state = torch.load(self.ckpt, map_location=self.device, weights_only=True)
        if isinstance(state, Mapping) and isinstance(state.get("model"), Mapping):
            state = state["model"]
        model.load_state_dict(state)
        model.to(self.device).eval()

        self._torch = torch
        self._model = model
        self._converter = converter
        self._normalize_pad = NormalizePAD

    # -- inference ---------------------------------------------------------
    def _prepare(self, image: Image.Image, width: int) -> Any:
        """RGB -> L, mirror horizontally (the author's read.py does), height 32, pad."""
        gray = image.convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        w, h = gray.size
        resized_w = max(1, min(width, int(np.ceil(IMG_H * w / h))))
        gray = gray.resize((resized_w, IMG_H), Image.Resampling.BICUBIC)
        return self._normalize_pad((1, IMG_H, width))(gray)

    def _decode_page(self, page: Image.Image) -> list[str]:
        layout = detect_layout(page)
        pieces = []
        for region in layout.regions:
            if region.height <= 0 or region.width / region.height > 150:
                continue
            pieces.append(crop(page, region, pad=4))
        if not pieces:
            return []
        torch = self._torch
        width = block_width(pieces)
        lines: list[str] = []
        for start in range(0, len(pieces), BATCH_SIZE):
            chunk = pieces[start:start + BATCH_SIZE]
            batch = torch.stack([self._prepare(p, width) for p in chunk]).to(self.device)
            with torch.no_grad():
                preds = self._model(batch)
            if self.beam is None:
                _, pred_index = preds.max(2)
                decoded = self._converter.decode(
                    pred_index.data, torch.IntTensor([preds.size(1)] * len(chunk)))
                lines.extend(text.strip() for text in decoded)
                continue
            for row in preds:
                prefix, _score = prefix_beam_search(
                    row.detach().cpu().numpy(), blank=0, lm=self.beam["lm"],
                    alpha=self.beam["alpha"], beta=self.beam["beta"],
                    beam=self.beam["beam"], chars=self._converter.character)
                lines.append("".join(self._converter.character[c] for c in prefix).strip())
        return [line for line in lines if line]

    def generate(self, images: Sequence[Image.Image], prompt: str) -> list[str]:
        """One transcript per page: detected lines joined with newlines, reading order."""
        self._load()
        return ["\n".join(self._decode_page(image.convert("RGB"))) for image in images]

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "kind": "utrnet",
            "repo": str(self.repo),
            "ckpt": str(self.ckpt),
            "device": self.device,
            "decoder": "beam" if self.beam is not None else "greedy",
        }
