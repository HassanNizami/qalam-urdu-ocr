"""Score UTRNet-Large on our newspaper blocks - the SOTA Urdu recogniser, on CPU.

Why this exists: every self-trained model has regressed, and the published 15.9%
reference comes from the UTRNet family (UTRSet-Real / UrduDoc are the same authors).
Rather than keep fine-tuning, this measures the released UTRNet-Large checkpoint
against our own benchmark, through our own segmenter, with our own scoring.

UTRNet is a 32x400 HRNet + DBiLSTM + CTC recogniser: 47M parameters, cheap enough to
evaluate on CPU, which matters because every accelerator is currently blocked.

Pipeline per block: detect text lines -> crop each -> resize to height 32 keeping the
aspect ratio -> CTC decode -> join with newlines -> score against the human transcript
with the same protocol used for every other number in this project.

Two old-repo incompatibilities are shimmed below (`np.sctypes`, `torch._utils.
_accumulate`); they are the reason a plain `pip install -r requirements.txt` no longer
works on modern NumPy/PyTorch. The repo itself must be on PYTHONPATH via
`QALAM_UTRNET_REPO`, and the checkpoint via `QALAM_UTRNET_CKPT`.
"""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch._utils
from PIL import Image

from qalam_ocr.bench.stitch import block_cer, segmentation_report
from qalam_ocr.ctc_beam import prefix_beam_search
from qalam_ocr.lm import CharLM
from qalam_ocr.preprocess.layout_rtl import crop, detect_layout

# --- shims for a 2023 repo on NumPy 2 / PyTorch 2 -------------------------
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [np.bool_, np.object_, np.bytes_, np.str_],
    }

if not hasattr(torch._utils, "_accumulate"):
    torch._utils._accumulate = lambda iterable: itertools.accumulate(iterable)


REPO = Path(os.environ.get("QALAM_UTRNET_REPO", "/tmp/utrnet/repo"))
CKPT = Path(os.environ.get("QALAM_UTRNET_CKPT", "/tmp/utrnet/UTRNet-Large.pth"))
sys.path.insert(0, str(REPO))

# Per-block layout variants for --variants. Each one is a full detect_layout pass;
# the kept variant is the one that decodes the most characters (no reference used).
VARIANTS = {
    "gap08": {"line_gap_ratio": 0.08},
    "thr15": {"line_gap_ratio": 0.08, "line_threshold_ratio": 0.15},
    "thr10": {"line_gap_ratio": 0.08, "line_threshold_ratio": 0.10},
}


class Opt:
    """The exact configuration UTRNet-Large was released with."""

    imgH = 32
    imgW = 400
    rgb = False
    num_fiducial = 20
    input_channel = 1
    output_channel = 32
    hidden_size = 256
    FeatureExtraction = "HRNet"
    SequenceModeling = "DBiLSTM"
    Prediction = "CTC"
    batch_max_length = 200


def load_model(device):
    from model import Model
    from utils import CTCLabelConverter

    opt = Opt()
    glyphs = "".join(line.strip("\n") for line in
                     (REPO / "UrduGlyphs.txt").read_text(encoding="utf-8").splitlines(True))
    opt.character = glyphs + " "
    converter = CTCLabelConverter(opt.character)
    opt.num_class = len(converter.character)
    opt.device = device
    model = Model(opt)
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, converter, opt


def prepare_at(image, opt, width):
    """Reproduce the released preprocessing: RGB->L, aspect-preserving height 32, pad to 400."""
    from dataset import NormalizePAD

    gray = image.convert("L")
    # read.py (the author's own inference script) mirrors the crop horizontally
    # before resizing. Omitting this produced fluent-looking garbage: the model
    # expects the flipped orientation its training data used.
    gray = gray.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = gray.size
    resized_w = max(1, min(width, int(np.ceil(opt.imgH * w / h))))
    gray = gray.resize((resized_w, opt.imgH), Image.BICUBIC)
    return NormalizePAD((1, opt.imgH, width))(gray)


def block_width(pieces, opt, cap=800, multiple=8):
    """One pad width for the whole block: the widest line's true aspect, not a squeeze.

    Splitting wide lines into 400 px chunks was cutting characters at the seams, which
    is where the 7.5% net character deletions came from. HRNet and the BiLSTM are
    width-agnostic, so padding to the real width removes the seams entirely.
    """
    widest = 0
    for piece in pieces:
        w, h = piece.size
        widest = max(widest, int(np.ceil(opt.imgH * w / h)))
    widest = min(widest, cap)
    return max(multiple, int(np.ceil(widest / multiple) * multiple))


def prepare(image, opt):
    """Fixed-width variant, used when lines are split into 400 px chunks."""
    return prepare_at(image, opt, opt.imgW)


def split_native(image, opt, overlap_ratio: float = 0.04):
    """Cut a line crop into pieces whose 32-px-wide rendering fits the 400-px pad.

    UTRNet pads by repeating the last column and cannot accept a width above
    `imgW`, so a newspaper line of aspect ~16 (needed width ~525 at height 32) is
    otherwise squeezed by ~25 %, which is what made an earlier run drop 39 % of the
    text. Pieces are returned right-to-left, matching Urdu reading order.
    """
    w, h = image.size
    need = int(np.ceil(opt.imgH * w / h))
    if need <= opt.imgW:
        return [image]
    pieces = int(np.ceil(need / opt.imgW))
    step = w / pieces
    overlap = int(step * overlap_ratio)
    out = []
    for index in reversed(range(pieces)):
        right = min(w, int(round((index + 1) * step)))
        left = max(0, int(round(index * step)) - overlap)
        out.append(image.crop((left, 0, right, h)))
    return out


def decode_block(page, model, converter, opt, device, args, beam=None, **layout_kwargs):
    """Detect lines with the given layout settings, crop, decode, return stripped lines."""
    layout = detect_layout(page, **layout_kwargs)
    pieces = []
    for region in layout.regions:
        if region.height <= 0 or region.width / region.height > 150:
            continue
        line = crop(page, region, pad=4)
        if args.split_wide:
            pieces.extend(split_native(line, opt))
        else:
            pieces.append(line)
    lines = []
    for start in range(0, len(pieces), args.batch):
        chunk = pieces[start:start + args.batch]
        width = block_width(chunk, opt) if not args.split_wide else opt.imgW
        batch = torch.stack([prepare_at(p, opt, width) for p in chunk]).to(device)
        with torch.no_grad():
            preds = model(batch)
        if beam is not None:
            for row in preds:
                prefix, _score = prefix_beam_search(
                    row.detach().cpu().numpy(), blank=0, lm=beam["lm"], alpha=beam["alpha"],
                    beta=beam["beta"], beam=beam["beam"], chars=converter.character)
                lines.append("".join(converter.character[c] for c in prefix).strip())
            continue
        _, pred_index = preds.max(2)
        decoded = converter.decode(
            pred_index.data, torch.IntTensor([preds.size(1)] * len(chunk)))
        lines.extend(text.strip() for text in decoded)
    return lines


def load_beam_config(path):
    """Frozen CTC beam+LM settings. The LM path is resolved beside the params file when
    the declared path is not present (on Kaggle only the file name survives)."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    declared = Path(cfg["lm"])
    lm_path = declared if declared.exists() else path.parent / declared.name
    if not lm_path.exists():
        raise SystemExit(f"beam config {path}: LM {cfg['lm']} not found")
    return {"alpha": float(cfg["alpha"]), "beta": float(cfg["beta"]), "beam": int(cfg["beam"]),
            "frozen_at": cfg.get("frozen_at"), "params": str(path), "lm_path": str(lm_path),
            "lm": CharLM.load(lm_path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="UTRNet-Large evaluation on newspaper blocks")
    ap.add_argument("--references", type=Path,
                    default=Path("data/eval/unb-829/references.jsonl"))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split-wide", action="store_true",
                    help="split lines wider than 400 px instead of padding to their true width")
    ap.add_argument("--out", type=Path, default=Path("logs/utrnet-eval.json"))
    ap.add_argument("--uids", type=Path, default=None,
                    help="JSON with a 'uids' list to evaluate (e.g. stratified-60)")
    ap.add_argument("--journal", type=Path, default=Path("logs/utrnet-journal.jsonl"))
    ap.add_argument("--line-gap-ratio", type=float, default=0.15,
                    help="merge line bands closer than this fraction of the median line height")
    ap.add_argument("--line-threshold-ratio", type=float, default=0.25, help="relative ink threshold for line bands")
    ap.add_argument("--variants", default="",
                    help="comma separated variant names; empty keeps today's single-pass behaviour")
    ap.add_argument("--beam-config", type=Path, default=None,
                    help="frozen beam_params.json: CTC prefix beam search with the char LM; "
                         "absent keeps greedy decoding")
    ap.add_argument("--save-text", action="store_true",
                    help="store the joined decoded transcript under 'text' in each journal record")
    args = ap.parse_args(argv)

    variant_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    for name in variant_names:
        if name not in VARIANTS:
            ap.error(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")

    device = torch.device(args.device)
    model, converter, opt = load_model(device)
    print(f"UTRNet-Large loaded on {device}: "
          f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params, "
          f"{opt.num_class} classes", flush=True)

    beam = load_beam_config(args.beam_config) if args.beam_config else None
    root = args.references.parent
    rows = [json.loads(line) for line in
            args.references.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.uids is not None:
        wanted = set(json.loads(args.uids.read_text(encoding="utf-8"))["uids"])
        rows = [r for r in rows if r["uid"] in wanted]
    rows = rows[: args.limit]
    done = {}
    if args.journal.exists():
        for line in args.journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["uid"]] = rec
        print(f"resuming: {len(done)} blocks already scored", flush=True)
    print(f"blocks: {len(rows)} from {root}", flush=True)

    cers, lens, seg = [], [], []
    started = time.time()
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, 1):
        if row["uid"] in done:
            cers.append(done[row["uid"]]["cer"])
            lens.append(done[row["uid"]]["len_ratio"])
            seg.append(done[row["uid"]]["seg"])
            continue
        with Image.open(root / row["image"]) as handle:
            page = handle.convert("RGB")
        record = {"uid": row["uid"]}
        if variant_names:
            decoded = {name: decode_block(page, model, converter, opt, device, args, beam=beam, **VARIANTS[name])
                       for name in variant_names}
            chars = {name: sum(len(line.strip()) for line in decoded[name]) for name in variant_names}
            kept = variant_names[0]
            for name in variant_names[1:]:
                if chars[name] > chars[kept]:
                    kept = name
            lines = decoded[kept]
            record["variant"] = kept
            record["cer_by_variant"] = {name: block_cer(row["reference"], decoded[name])["cer"]
                                        for name in variant_names}
        else:
            lines = decode_block(page, model, converter, opt, device, args, beam=beam,
                                 line_gap_ratio=args.line_gap_ratio,
                                 line_threshold_ratio=args.line_threshold_ratio)
        score = block_cer(row["reference"], lines)
        cers.append(score["cer"])
        lens.append(score["len_ratio"])
        seg.append(segmentation_report(row["reference"], lines))
        record.update({"cer": score["cer"], "len_ratio": score["len_ratio"], "seg": seg[-1]})
        if beam is not None:
            record["lines"] = len(lines)
        if args.save_text:
            record["text"] = "\n".join(lines)
        with args.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if index % 5 == 0:
            print(f"  {index}/{len(rows)} macro CER {100*sum(cers)/len(cers):.2f}% "
                  f"({(time.time()-started)/index:.2f}s/block)", flush=True)

    n = max(1, len(cers))
    report = {
        "checkpoint": str(CKPT),
        "blocks": len(cers),
        "macro_cer": round(100 * sum(cers) / n, 2),
        "len_ratio": round(sum(lens) / n, 3),
        "line_count_ratio": round(sum(s["line_count_ratio"] for s in seg) / n, 3),
        "suspect_dropped": sum(1 for s in seg if s["suspect_dropped_content"]),
        "s_per_block": round((time.time() - started) / n, 2),
        "baseline_zero_shot_macro_cer": 26.21,
        "published_reference_macro_cer": 15.9,
    }
    if beam is not None:
        report["decoder"] = {"type": "ctc_beam_lm", "alpha": beam["alpha"], "beta": beam["beta"],
                             "beam": beam["beam"], "lm": beam["lm_path"],
                             "frozen_at": beam["frozen_at"], "params": beam["params"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("UTRNET EVAL COMPLETE", flush=True)
    return report


if __name__ == "__main__":
    main()
