"""Attribute the smoke run's 46.28 % validation line CER - four measurements, one pass.

Why this exists: the stage 9a smoke (3 steps from the released UTRNet-Large checkpoint)
reported 46.28 % line CER on the held-out newspaper lines, while the same checkpoint
scored 11.47 % on the 829 newspaper blocks through the full pipeline. Three explanations
survive, and they need different fixes:

  * label noise - mined qaari transcriptions are wrong, so a correct decode is scored wrong;
  * wide-line trimming - `LineDataset` falls back to cropping a line (and the label with it)
    whenever the aspect ratio needs more pixels than `imgW` allows, which at 400 px is most
    newspaper blocks;
  * an eval-path defect - decoder, converter or scoring disagree with the reference.

A clean-source control separates them. UTRSet-Real is human-labelled and in-domain for the
released checkpoint, so its CER at 400 px and 800 px is the floor this eval path can reach;
the mined newspaper lines at the same two widths give the delta from labels and from trim
width. Every cell also reports `trimmed k/n`, the number of scored lines that hit the trim
fallback, so a CER jump can be read against the lines that actually lost pixels.

Read-only: nothing is written to disk and nothing is trained. `kaggle/qalam_utrnet_ft.py` is
imported unchanged and its `evaluate()` scores every cell, so this measures the exact path
the smoke run used rather than a re-implementation of it.

Usage:
    QALAM_UTRNET_REPO=$PWD/data/external/utrnet/repo \\
    QALAM_UTRNET_CKPT=$PWD/data/external/utrnet/UTRNet-Large.pth \\
    PYTHONPATH=src python kaggle/utrnet_val_diagnostic.py --limit 50 --widths 400,800
"""

import argparse
import hashlib
import math
import random
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qalam_utrnet_ft as ft
from model import Model  # ft already put ft.REPO on sys.path

SUBSETS = ("utrset", "newspaper")


def sample(rows, limit):
    """Deterministic sample: collect() returns a stable order, so a fixed seed fixes it."""
    rows = list(rows)
    random.Random(0).shuffle(rows)
    return rows[:limit]


def fingerprint(rows):
    """sha1 over the sampled basenames, so a silently changed sample cannot pass unnoticed."""
    names = sorted(Path(path).name for path, _text in rows)
    return hashlib.sha1("\n".join(names).encode("utf-8")).hexdigest()


def trimmed_count(rows, width, img_h):
    """Lines whose scaled width exceeds `width`: the ones LineDataset crops instead of pads."""
    trimmed = 0
    for path, _text in rows:
        with Image.open(path) as image:
            w, h = image.size
        if math.ceil(img_h * w / h) > width:
            trimmed += 1
    return trimmed


def main(argv=None):
    ap = argparse.ArgumentParser(description="Attribute the smoke val line CER (released ckpt)")
    ap.add_argument("--limit", type=int, default=50, help="lines per subset")
    ap.add_argument("--widths", default="400,800", help="input widths in px, comma separated")
    ap.add_argument("--batch", type=int, default=4, help="evaluate() batch size")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    widths = [int(part) for part in args.widths.split(",") if part.strip()]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    converter, character = ft.build_converter()
    opt = ft.Opt()
    opt.character = character
    opt.num_class = len(converter.character)
    opt.device = device
    opt.imgW = widths[0]  # evaluate() saves and restores this; it needs a starting value

    model = Model(opt).to(device)
    model.load_state_dict(torch.load(ft.CKPT, map_location=device, weights_only=False))

    sources = ft.collect(ft.PROJECT)
    for name in SUBSETS:
        rows = sample(sources.get(name, []), args.limit)
        if not rows:
            raise SystemExit(f"no {name} lines available")
        print(f"{name} sha1: {fingerprint(rows)}", flush=True)
        for width in widths:
            score, ratio, n = ft.evaluate(model, rows, converter, opt, device,
                                          limit=args.limit, width=width,
                                          batch_size=args.batch)
            trimmed = trimmed_count(rows, width, opt.imgH)
            print(f"CELL {name}@{width}: CER {score:.2f} % | len_ratio {ratio:.3f} | "
                  f"n {n} | trimmed {trimmed}/{n}", flush=True)
    print("DIAG COMPLETE", flush=True)


if __name__ == "__main__":
    main()
