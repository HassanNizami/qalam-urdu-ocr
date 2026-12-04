"""Score the owned HRNet+BiLSTM+CTC recogniser on the 829 UNB newspaper blocks.

Protocol follows kaggle/utrnet_eval.py: per block, layout_rtl.detect_layout finds text lines,
each line is cropped, mirrored, converted to L, resized to height 32 keeping its aspect, and
padded to one width per block (the widest line's true aspect, capped at 800, never squeezed
unless a line exceeds the cap). Lines are decoded greedily, joined with newlines, and scored
against the human transcript with block_cer (JIWER_COMPAT, the protocol behind every other
number here) and word_error_rate (JIWER_COMPAT).

Outputs:
  --out                       summary JSON: macro_cer and macro_wer (percent), len_ratio
                              (macro mean of hyp/ref length), blocks, s_per_block.
  journal-<ckpt>-<sha12>-<mode>.jsonl  one {"uid", "text", "cer", "seconds"} line per block,
                              written beside --out. <ckpt> is the checkpoint stem, <sha12> the first 12 hex
                              digits of its sha256, <mode> is single, segmented or page. A new checkpoint
                              gets a new journal. Rerunning skips uids already in the journal; --journal PATH
                              overrides the derived name.

Usage (repo src/ on PYTHONPATH):
  python kaggle/owned_eval.py --checkpoint owned_finetune.pt --out logs/eval/owned-829.json
Segmented mode (--segment): each block is cut with layout_rtl.detect_layout(page) (its own
defaults), each line region is decoded, and the lines are joined with single spaces. A block
with no usable regions is decoded as one whole-page line. Default (page mode) is unchanged.
  python kaggle/owned_eval.py --checkpoint owned_finetune.pt --segment --out logs/eval/owned-829-seg.json
Single-line mode (--no-segment): each block image is one text line. detect_layout is skipped and the
whole image goes through the same fit_line + model path; each block records lines=1 and mode "single".
Its journal is separate from page and segmented runs. --segment and --no-segment cannot be combined.
  python kaggle/owned_eval.py --checkpoint hand.pt --references nust-val.jsonl --no-segment --out logs/eval/nust-single.json
Decoder (--decoder greedy|beam|beam_lm, default greedy): beam and beam_lm run ctc_beam.prefix_beam_search over
each line's logits. Settings (alpha, beta, beam) come from --beam-params (default data/lm/beam_params.json);
beam_lm also loads the char LM from --lm (default data/lm/charlm6-clean.json) once. Plain beam has no LM, so
its alpha is 0. Beam journals are named -beam-<hash> / -beam_lm-<hash>, the hash covering the settings and LM files.
  python kaggle/owned_eval.py --checkpoint owned_finetune.pt --no-segment --decoder beam_lm --out logs/eval/owned-beamlm.json
Smoke test (8 random lines, 3 fake blocks; no data, no files written):
  python kaggle/owned_eval.py --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import torch
from PIL import Image

from qalam_ocr.bench.stitch import block_cer, stitch_lines
from qalam_ocr.ctc_beam import prefix_beam_search
from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset, decode_greedy
from qalam_ocr.lm import CharLM
from qalam_ocr.metrics import word_error_rate
from qalam_ocr.normalization import JIWER_COMPAT
from qalam_ocr.preprocess.layout_rtl import TextRegion, crop, detect_layout

LINE_GAP_RATIO = 0.08
LINE_THRESHOLD_RATIO = 0.15
MAX_ASPECT = 150          # wider boxes are rule lines, not text
CROP_PAD = 4
BLOCK_CAP = 800           # widest padded line per block, as in utrnet_eval.block_width
PAD_MULTIPLE = 32         # HRNet downsamples by 32; widths must divide evenly
JOURNAL_HASH_CHARS = 12  # hex digits of the checkpoint sha256 in the journal name
DEFAULT_REFERENCES = Path("data/eval/unb-829/references.jsonl")
SMOKE_TEXTS = ("ہمارے دفاتر اور حجرے", "عوام کیلئے ہر وقت کھلے", "پشاور این این آئی")
SMOKE_BLOCK_SIZES = (3, 3, 2)
DECODERS = ("greedy", "beam", "beam_lm")
DEFAULT_BEAM_PARAMS = Path("data/lm/beam_params.json")
DEFAULT_LM = Path("data/lm/charlm6-clean.json")


def _sibling(name: str) -> Any:
    """Load a kaggle/ sibling script by path (kaggle/ is not a package)."""
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look the module up by name
        spec.loader.exec_module(module)
    return module


op = _sibling("owned_pretrain")
ft = _sibling("owned_finetune")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="owned checkpoint: {model, charset, step, val_cer}")
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES,
                        help="UNB references.jsonl with uid, image and reference")
    parser.add_argument("--limit", type=int, default=0, help="first N blocks; 0 = all")
    parser.add_argument("--batch", type=int, default=16, help="lines per forward pass")
    parser.add_argument("--out", type=Path, default=Path("logs/eval/owned-829.json"),
                        help="summary JSON path; the journal is written beside it")
    parser.add_argument("--journal", type=Path, default=None,
                        help="resume journal path (default: journal-<ckpt>-<sha12>-<mode>.jsonl beside --out)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--segment", action="store_true",
                        help="decode detect_layout line regions and join them with spaces")
    parser.add_argument("--no-segment", action="store_true",
                        help="treat each block image as exactly one line (no layout detection)")
    parser.add_argument("--decoder", choices=DECODERS, default="greedy",
                        help="greedy (default), beam (CTC prefix beam search) or beam_lm (beam + char LM)")
    parser.add_argument("--beam-params", type=Path, default=DEFAULT_BEAM_PARAMS,
                        help="beam settings JSON with alpha, beta, beam (beam and beam_lm)")
    parser.add_argument("--lm", type=Path, default=DEFAULT_LM,
                        help="char LM JSON (beam_lm only)")
    parser.add_argument("--img-h", dest="img_h", type=int, default=op.IMG_H,
                        help="line height in pixels fed to the model (default 32)")
    parser.add_argument("--smoke", action="store_true",
                        help="8 random lines, 3 fake references, one decode and score")
    args = parser.parse_args(argv)
    if args.segment and args.no_segment:
        parser.error("--segment and --no-segment are mutually exclusive; pass only one")
    return args


def block_width(pieces: Sequence[Image.Image], img_h: int = op.IMG_H) -> int:
    """One pad width for the whole block: the widest line's true aspect (copied from utrnet_eval)."""
    widest = max(math.ceil(img_h * p.width / max(1, p.height)) for p in pieces)
    widest = min(widest, BLOCK_CAP)
    return max(PAD_MULTIPLE, math.ceil(widest / PAD_MULTIPLE) * PAD_MULTIPLE)


def fit_line(piece: Image.Image, width: int, img_h: int = op.IMG_H) -> torch.Tensor:
    """Mirror, L, height IMG_H keeping aspect, padded to width.

    A line wider than the block width is shrunk to fit first (as utrnet_eval.prepare_at does),
    so the padded tensor is never dropped.
    """
    w, h = piece.size
    if round(img_h * w / max(1, h)) > width:
        piece = piece.resize((max(1, int(width * h / img_h)), h), Image.Resampling.BICUBIC)
    tensor = op.preprocess(piece, width, img_h)
    if tensor is None:
        raise RuntimeError("line still wider than its block width after fitting")
    return tensor


def _usable(regions: Sequence[TextRegion]) -> list[TextRegion]:
    return [r for r in regions if r.height > 0 and r.width / r.height <= MAX_ASPECT]


def line_regions(page: Image.Image) -> list[TextRegion]:
    """Page-mode line regions: detect_layout with the eval's tuned gap and threshold."""
    layout = detect_layout(page, line_gap_ratio=LINE_GAP_RATIO,
                           line_threshold_ratio=LINE_THRESHOLD_RATIO)
    return _usable(layout.regions)


def segment_regions(page: Image.Image) -> list[TextRegion]:
    """Segmented-mode line regions: detect_layout with its own defaults, reading order kept."""
    return _usable(detect_layout(page).regions)


def segment_lines(page: Image.Image) -> list[Image.Image]:
    """Padded crops of the segmented line regions, in the order detect_layout returns them."""
    return [crop(page, region, pad=CROP_PAD) for region in segment_regions(page)]


def block_line_images(page: Image.Image, no_segment: bool) -> list[Image.Image]:
    """Line images for one block: the whole page as one line when no_segment, else the segmented crops."""
    if no_segment:
        return [page]
    return segment_lines(page)


def _fail(message: str) -> NoReturn:
    print(f"owned_eval: error: {message}", file=sys.stderr)
    raise SystemExit(2)


@dataclass(frozen=True)
class Decoder:
    """How per-line logits become text. kind: greedy, beam (prefix search, no LM) or beam_lm."""

    kind: str = "greedy"
    alpha: float = 0.0          # char LM weight; 0 for beam (no LM)
    beta: float = 0.0           # per-character insertion bonus
    beam: int = 0
    params: Path | None = None  # beam params JSON the values came from
    lm_path: Path | None = None
    lm: Any = None              # loaded CharLM, beam_lm only

    def describe(self) -> dict[str, Any]:
        if self.kind == "greedy":
            return {"type": "greedy"}
        return {"type": self.kind, "alpha": self.alpha, "beta": self.beta, "beam": self.beam,
                "lm": None if self.lm_path is None else str(self.lm_path),
                "params": None if self.params is None else str(self.params)}


GREEDY = Decoder()


def build_decoder(args: argparse.Namespace) -> Decoder:
    """Resolve --decoder once per run: beam settings from --beam-params; for beam_lm, the char LM from --lm.

    Missing files exit 2 with a message, before any checkpoint is loaded.
    """
    if args.decoder == "greedy":
        return GREEDY
    if not args.beam_params.exists():
        _fail(f"--decoder {args.decoder} needs beam settings, but --beam-params {args.beam_params} does not exist")
    params = json.loads(args.beam_params.read_text(encoding="utf-8"))
    missing = [key for key in ("alpha", "beta", "beam") if key not in params]
    if missing:
        _fail(f"--beam-params {args.beam_params} lacks {', '.join(missing)}")
    beam = int(params["beam"])
    if beam < 1:
        _fail(f"--beam-params {args.beam_params}: beam must be >= 1")
    if args.decoder == "beam":
        return Decoder("beam", alpha=0.0, beta=float(params["beta"]), beam=beam, params=args.beam_params)
    if not args.lm.exists():
        _fail(f"--decoder beam_lm needs the char LM, but --lm {args.lm} does not exist")
    return Decoder("beam_lm", alpha=float(params["alpha"]), beta=float(params["beta"]), beam=beam,
                   params=args.beam_params, lm_path=args.lm, lm=CharLM.load(args.lm))


def decode_logits(logits: torch.Tensor, charset: Sequence[str], decoder: Decoder = GREEDY) -> list[str]:
    """[B, T, C] logits to one string per item: greedy via decode_greedy, else prefix_beam_search per item."""
    if decoder.kind == "greedy":
        return decode_greedy(logits, charset)
    lm = decoder.lm if decoder.kind == "beam_lm" else None
    texts: list[str] = []
    for row in logits.detach().float().cpu().numpy():
        prefix, _score = prefix_beam_search(row, blank=0, lm=lm, alpha=decoder.alpha, beta=decoder.beta,
                                            beam=decoder.beam, chars=charset)
        texts.append("".join(charset[idx] for idx in prefix))
    return texts


def decode_pieces(pieces: Sequence[Image.Image], model: torch.nn.Module, charset: list[str],
                  device: torch.device, batch: int, decoder: Decoder = GREEDY,
                  img_h: int = op.IMG_H) -> list[str]:
    if not pieces:
        return []
    width = block_width(pieces, img_h)
    lines: list[str] = []
    with torch.no_grad():
        for start in range(0, len(pieces), batch):
            chunk = pieces[start:start + batch]
            images = torch.stack([fit_line(p, width, img_h) for p in chunk]).to(device)
            lines.extend(decode_logits(model(images), charset, decoder))
    return lines


def decode_block(page: Image.Image, model: torch.nn.Module, charset: list[str],
                 device: torch.device, batch: int, decoder: Decoder = GREEDY,
                 img_h: int = op.IMG_H) -> list[str]:
    pieces = [crop(page, region, pad=CROP_PAD) for region in line_regions(page)]
    return decode_pieces(pieces, model, charset, device, batch, decoder, img_h)


def join_segments(texts: Sequence[str]) -> str:
    """Segmented transcript: each line normalised to single spaces, lines joined by one space."""
    return " ".join(word for text in texts for word in text.split())


def decode_segmented(page: Image.Image, model: torch.nn.Module, charset: list[str],
                     device: torch.device, batch: int, decoder: Decoder = GREEDY,
                     img_h: int = op.IMG_H) -> tuple[str, int, bool]:
    """Return (text, lines decoded, fell_back). No usable regions: decode the whole page as one line."""
    pieces = segment_lines(page)
    fell_back = not pieces
    if fell_back:
        pieces = [page]
    lines = decode_pieces(pieces, model, charset, device, batch, decoder, img_h)
    return join_segments(lines), len(pieces), fell_back


def decode_single(page: Image.Image, model: torch.nn.Module, charset: list[str],
                  device: torch.device, batch: int, decoder: Decoder = GREEDY,
                  img_h: int = op.IMG_H) -> tuple[str, int, bool]:
    """--no-segment: the whole block image is one line. Returns (text, lines decoded, fell_back=False)."""
    lines = decode_pieces(block_line_images(page, no_segment=True), model, charset, device, batch, decoder, img_h)
    return stitch_lines(lines), len(lines), False


def score_block(reference: str, text: str) -> dict[str, float]:
    score = block_cer(reference, [text])
    return {"cer": score["cer"], "wer": word_error_rate(reference, text, config=JIWER_COMPAT),
            "len_ratio": score["len_ratio"]}


def load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model, charset = ft.model_from_payload(payload, device)
    model.eval()
    return model, charset


def checkpoint_digest(path: Path) -> str:
    """First JOURNAL_HASH_CHARS hex digits of the sha256 of the checkpoint bytes (streamed)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:JOURNAL_HASH_CHARS]


def decoder_digest(args: argparse.Namespace) -> str:
    """Digest of the beam settings: params bytes, plus LM bytes for beam_lm (JOURNAL_HASH_CHARS hex digits).

    Changing --beam-params or --lm, or editing either file, gives a new journal, so old hypotheses never resume.
    """
    paths = [args.beam_params] + ([args.lm] if args.decoder == "beam_lm" else [])
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes() if path.exists() else b"")
    return digest.hexdigest()[:JOURNAL_HASH_CHARS]


def journal_mode(args: argparse.Namespace) -> str:
    mode = "single" if args.no_segment else ("segmented" if args.segment else "page")
    if args.decoder == "greedy":
        return mode
    return f"{mode}-{args.decoder}-{decoder_digest(args)}"


def resolve_journal(args: argparse.Namespace) -> Path | None:
    """Journal path: --journal if given, else journal-<ckpt stem>-<sha12>-<mode>.jsonl beside --out.

    Keyed on the checkpoint bytes, so evaluating a new checkpoint never resumes an old one's hypotheses.
    None when there is neither --journal nor --checkpoint (smoke).
    """
    if args.journal is not None:
        return args.journal
    if args.checkpoint is None:
        return None
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", args.checkpoint.stem) or "checkpoint"
    name = f"journal-{stem}-{checkpoint_digest(args.checkpoint)}-{journal_mode(args)}.jsonl"
    return args.out.with_name(name)


def load_journal(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["uid"]] = record
    return done


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required (or pass --smoke)")
    decoder = build_decoder(args)
    device = op.resolve_device(args.device)
    model, charset = load_model(args.checkpoint, device)
    root = args.references.parent
    rows = [json.loads(line) for line in
            args.references.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    journal = resolve_journal(args)
    done = load_journal(journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    print(f"blocks={len(rows)} resumed={sum(r['uid'] in done for r in rows)} device={device} "
          f"journal={journal}", flush=True)

    scores: list[dict[str, float]] = []
    line_counts: list[int] = []
    fallback_blocks = 0
    started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        uid = row["uid"]
        if uid in done:
            record = done[uid]
            text = record["text"]
            scores.append(score_block(row["reference"], text))
            if "lines" in record:  # journals written before --segment carry no line count
                line_counts.append(int(record["lines"]))
            fallback_blocks += int(bool(record.get("fallback", False)))
        else:
            with Image.open(root / row["image"]) as handle:
                page = handle.convert("RGB")
            t0 = time.perf_counter()
            if args.no_segment:
                text, lines, fallback = decode_single(page, model, charset, device, args.batch, decoder,
                                                      img_h=args.img_h)
            elif args.segment:
                text, lines, fallback = decode_segmented(page, model, charset, device, args.batch, decoder,
                                                         img_h=args.img_h)
            else:
                line_texts = decode_block(page, model, charset, device, args.batch, decoder,
                                          img_h=args.img_h)
                text, lines, fallback = stitch_lines(line_texts), len(line_texts), False
            seconds = time.perf_counter() - t0
            score = score_block(row["reference"], text)
            scores.append(score)
            line_counts.append(lines)
            fallback_blocks += int(fallback)
            record = {"uid": uid, "text": text, "cer": score["cer"], "seconds": round(seconds, 3),
                      "lines": lines, "fallback": fallback}
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if index % 10 == 0:
            print(f"  {index}/{len(rows)} macro CER {100 * _mean(s['cer'] for s in scores):.2f}%",
                  flush=True)

    elapsed = time.perf_counter() - started
    summary = {
        "checkpoint": str(args.checkpoint),
        "blocks": len(scores),
        "macro_cer": round(100 * _mean(s["cer"] for s in scores), 2),
        "macro_wer": round(100 * _mean(s["wer"] for s in scores), 2),
        "len_ratio": round(_mean(s["len_ratio"] for s in scores), 3),
        "s_per_block": round(elapsed / max(1, len(scores)), 2),
        "mode": "single" if args.no_segment else ("segmented" if args.segment else "page"),
        "mean_lines": round(_mean(line_counts), 2),
        "fallback_blocks": fallback_blocks,
        "decoder": decoder.describe(),
        "journal": str(journal),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def _mean(values: Any) -> float:
    items = list(values)
    return sum(items) / max(1, len(items))


def run_smoke(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    journal = resolve_journal(args)
    print(f"journal={journal if journal is not None else 'none (smoke has no checkpoint; pass --checkpoint or --journal)'}",
          flush=True)
    torch.manual_seed(0)
    device = torch.device("cpu")
    charset = build_charset()
    model = HrnetCtcRecogniser(len(charset), pretrained=False).eval()
    rng = np.random.default_rng(0)
    pieces: list[Image.Image] = []
    for _ in range(sum(SMOKE_BLOCK_SIZES)):
        width = int(rng.integers(60, 181))
        pixels = rng.integers(0, 256, size=(40, width), dtype=np.uint8)
        pieces.append(Image.fromarray(pixels))

    blocks: list[list[Image.Image]] = []
    cursor = 0
    for size in SMOKE_BLOCK_SIZES:
        blocks.append(pieces[cursor:cursor + size])
        cursor += size
    scores: list[dict[str, float]] = []
    for block, reference in zip(blocks, SMOKE_TEXTS, strict=True):
        width = block_width(block, img_h=args.img_h)
        with torch.no_grad():
            images = torch.stack([fit_line(p, width, img_h=args.img_h) for p in block]).to(device)
            text = stitch_lines(decode_greedy(model(images), charset))
        scores.append(score_block(reference, text))

    cers = [s["cer"] for s in scores]
    wers = [s["wer"] for s in scores]
    lens = [s["len_ratio"] for s in scores]
    for value in (*cers, *wers, *lens):
        if not (math.isfinite(value) and value >= 0):
            raise RuntimeError(f"smoke score is not valid: {value}")
    seconds = time.perf_counter() - started
    print(f"smoke blocks={len(blocks)} lines={len(pieces)} macro_cer={_mean(cers):.4f} "
          f"macro_wer={_mean(wers):.4f} len_ratio={_mean(lens):.3f} seconds={seconds:.2f}",
          flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        run_smoke(args)
        return 0
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
