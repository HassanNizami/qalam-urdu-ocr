"""qalam-predict: read text lines with a shipped owned checkpoint.

  qalam-predict --checkpoint data/models/qalam-1-print-70m.pt --image line.png
  qalam-predict --checkpoint data/models/qalam-3-newspaper-70m.pt --image lines/ --decoder beam
  qalam-predict --checkpoint ... --image lines/ --decoder beam_lm --out preds.jsonl

--image is one file or a directory; a directory is read as its *.png and *.jpg files, sorted.
Each line is preprocessed by preprocess_line (width --imgw rounded up to a multiple of 32, default 800).

Decoders: greedy (default); beam (CTC prefix beam search, no LM); beam_lm (beam plus the char LM).
beam and beam_lm take alpha, beta and beam from --beam-params (default data/lm/beam_params.json).
Only beam_lm loads the char LM, from --lm (default data/lm/charlm6-clean.json). The defaults
match kaggle/owned_eval.py. Plain beam uses alpha 0.

Output: one line per image on stdout, "<path><TAB><text>". --out also writes one JSON object
per line: {"image": path, "text": text}.

Exit codes: 0 success; 2 bad arguments or a missing checkpoint, image, or decoder file;
1 a checkpoint that fails to load (wrong charset or backbone).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import torch
from PIL import Image

from qalam_ocr.ctc_beam import prefix_beam_search
from qalam_ocr.engine.hrnet_ctc import decode_greedy
from qalam_ocr.engine.owned_recogniser import load_owned_checkpoint, preprocess_line
from qalam_ocr.lm import CharLM

DECODERS = ("greedy", "beam", "beam_lm")
IMAGE_SUFFIXES = (".png", ".jpg")
DEFAULT_BEAM_PARAMS = Path("data/lm/beam_params.json")
DEFAULT_LM = Path("data/lm/charlm6-clean.json")
# The timm HRNet backbone keeps a branch at stride 32 and fuses it with the stride-4 branch. A
# padded width that is not a multiple of 32 makes the fused maps disagree by one frame and the
# forward pass raises "size of tensor a (87) must match ... (88)". Measured on
# qalam-2-handwriting-v2-70m.pt: widths 317-320, 349-352, 381-384, 413-416, 480, 512, ... pass;
# 321-348 and 690-692 fail. Rounding up to 32 always lands on a passing width.
WIDTH_MULTIPLE = 32


@dataclass(frozen=True)
class BeamSettings:
    alpha: float
    beta: float
    beam: int
    lm: Any = None  # loaded CharLM, beam_lm only


def _fail(message: str) -> NoReturn:
    print(f"qalam-predict: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="qalam-predict", description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="owned checkpoint, e.g. data/models/qalam-1-print-70m.pt")
    parser.add_argument("--image", type=Path, required=True,
                        help="one line image, or a directory of *.png/*.jpg line images")
    parser.add_argument("--imgw", type=int, default=800, help="padded line width in pixels")
    parser.add_argument("--decoder", choices=DECODERS, default="greedy",
                        help="greedy (default), beam (prefix search) or beam_lm (beam + char LM)")
    parser.add_argument("--beam-params", type=Path, default=DEFAULT_BEAM_PARAMS,
                        help="JSON with alpha, beta, beam (beam and beam_lm)")
    parser.add_argument("--lm", type=Path, default=DEFAULT_LM,
                        help="char LM JSON (beam_lm only)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--out", type=Path, default=None,
                        help="optional JSONL output: one {image, text} object per line")
    return parser.parse_args(argv)


def round_up_width(imgw: int) -> int:
    """The smallest multiple of WIDTH_MULTIPLE that is >= imgw (345 -> 352, 800 -> 800)."""
    return -(-imgw // WIDTH_MULTIPLE) * WIDTH_MULTIPLE


def prepare_line(image: Image.Image, imgw: int) -> torch.Tensor:
    """preprocess_line at the model-compatible width round_up_width(imgw). owned_eval is unchanged."""
    return preprocess_line(image, round_up_width(imgw))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def list_images(target: Path) -> list[Path]:
    """The file itself, or a directory's *.png and *.jpg files sorted by name."""
    if target.is_file():
        return [target]
    if not target.is_dir():
        _fail(f"--image {target} does not exist")
    images = sorted(p for p in target.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        _fail(f"--image {target} holds no {' or '.join('*' + s for s in IMAGE_SUFFIXES)} files")
    return images


def load_beam_settings(args: argparse.Namespace) -> BeamSettings | None:
    """Beam settings for beam and beam_lm; None for greedy. Bad or missing files exit 2."""
    if args.decoder == "greedy":
        return None
    if not args.beam_params.is_file():
        _fail(f"--decoder {args.decoder} needs beam settings, but --beam-params "
              f"{args.beam_params} does not exist")
    params = json.loads(args.beam_params.read_text(encoding="utf-8"))
    missing = [key for key in ("alpha", "beta", "beam") if key not in params]
    if missing:
        _fail(f"--beam-params {args.beam_params} lacks {', '.join(missing)}")
    beam = int(params["beam"])
    if beam < 1:
        _fail(f"--beam-params {args.beam_params}: beam must be >= 1")
    if args.decoder == "beam":
        return BeamSettings(alpha=0.0, beta=float(params["beta"]), beam=beam)
    if not args.lm.is_file():
        _fail(f"--decoder beam_lm needs the char LM, but --lm {args.lm} does not exist")
    return BeamSettings(alpha=float(params["alpha"]), beta=float(params["beta"]), beam=beam,
                        lm=CharLM.load(args.lm))


def decode_one(logits: torch.Tensor, charset: list[str], settings: BeamSettings | None) -> str:
    """Decode one [1, T, C] logit tensor to text: greedy, or prefix beam search with settings."""
    if settings is None:
        return decode_greedy(logits, charset)[0]
    row = logits[0].detach().float().cpu().numpy()
    prefix, _score = prefix_beam_search(row, blank=0, lm=settings.lm, alpha=settings.alpha,
                                        beta=settings.beta, beam=settings.beam, chars=charset)
    return "".join(charset[idx] for idx in prefix)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        _fail(f"--checkpoint {args.checkpoint} does not exist")
    if args.imgw < 1:
        _fail("--imgw must be >= 1")
    effective_w = round_up_width(args.imgw)
    if effective_w != args.imgw:
        print(f"imgw {args.imgw} rounded up to {effective_w}", file=sys.stderr)
    images = list_images(args.image)
    settings = load_beam_settings(args)

    device = resolve_device(args.device)
    try:
        model, charset = load_owned_checkpoint(args.checkpoint, device)
    except ValueError as exc:
        print(f"qalam-predict: error: cannot load {args.checkpoint}: {exc}", file=sys.stderr)
        return 1

    out_handle = args.out.open("w", encoding="utf-8") if args.out is not None else None
    try:
        for path in images:
            with Image.open(path) as image:
                tensor = prepare_line(image, args.imgw)
            with torch.inference_mode():
                logits = model(tensor.unsqueeze(0).to(device))
            text = decode_one(logits, charset, settings)
            print(f"{path}\t{text}", flush=True)
            if out_handle is not None:
                out_handle.write(json.dumps({"image": str(path), "text": text},
                                            ensure_ascii=False) + "\n")
    finally:
        if out_handle is not None:
            out_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
