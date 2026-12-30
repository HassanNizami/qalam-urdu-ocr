"""Pretrain the clean-room HRNet+BiLSTM+CTC recogniser on the MIT urdu-ocr-1M Nastaliq renders.

Data: PuristanLabs1/urdu-ocr-1M, config `nastaliq`, columns (image, text). Read with
`datasets` in streaming mode when it is installed; otherwise pass `--data` as a local
parquet file, directory or glob and it is read with pyarrow. Every 50th row (by stream
index) is held out for validation and never trained on.

Per line: L mode, mirrored horizontally (as in the utrnet pipeline), height 32 keeping the
aspect ratio, padded to --imgW with white. Characters outside build_charset() are dropped
from the CTC target. Lines wider than --imgW are skipped, not truncated.

Validation: corpus character error rate, sum(edit distance) / sum(reference length), on the
held-out lines. The best checkpoint is written to --out whenever validation improves, so
--max-hours or a killed session still leaves the best model on disk.

Usage (Kaggle GPU; repo src/ on PYTHONPATH):
  PYTHONPATH=src python kaggle/owned_pretrain.py --steps 30000 --batch 16 \
      --out /kaggle/working/owned_pretrain.pt --max-hours 8

Smoke test (no network, no GPU, no data files written):
  PYTHONPATH=src python kaggle/owned_pretrain.py --smoke
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import io
import math
import random
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from qalam_ocr.engine.hrnet_ctc import (
    HrnetCtcRecogniser,
    build_charset,
    charset_extras,
    decode_greedy,
)

IMG_H = 32
VAL_STRIDE = 50          # stream rows with index % VAL_STRIDE == 0 are held out
SHUFFLE_BUFFER = 1024
SEED = 0
SMOKE_BATCH = 32
DEFAULT_DATA = "PuristanLabs1/urdu-ocr-1M"
BACKBONES = ("hrnet_w32", "hrnet_w40", "hrnet_w48", "hrnet_w64")
DEFAULT_BACKBONE = "hrnet_w32"
DEFAULT_BATCH = 16
LARGE_BACKBONE_BATCH = {"hrnet_w48": 12, "hrnet_w64": 8}


def resolve_batch(batch: int | None, backbone: str) -> int:
    """An explicit --batch wins; otherwise the larger backbones get a smaller micro-batch."""
    if batch is not None:
        return batch
    return LARGE_BACKBONE_BATCH.get(backbone, DEFAULT_BATCH)


@dataclass(frozen=True)
class Sample:
    image: torch.Tensor   # [1, IMG_H, imgW] in [0, 1], white padding
    target: list[int]     # CTC class indices (blank excluded), charset-filtered
    ref: str              # stripped source text, used as the CER reference


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--steps", type=int, default=30000, help="optimizer steps")
    parser.add_argument("--batch", type=int, default=None,
                        help="micro-batch size; default 16 (hrnet_w48: 12, hrnet_w64: 8)")
    parser.add_argument("--backbone", choices=BACKBONES, default=DEFAULT_BACKBONE)
    parser.add_argument("--accum", type=int, default=1, help="gradient accumulation micro-batches")
    parser.add_argument("--imgW", type=int, default=800, help="padded line width in pixels")
    parser.add_argument("--imgH", dest="imgH", type=int, default=IMG_H,
                        help="line height in pixels (multiple of 32; default 32)")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--subset", type=int, default=0,
                        help="stop after this many training rows (0 = whole stream)")
    parser.add_argument("--out", default="owned_pretrain.pt", help="best checkpoint path")
    parser.add_argument("--log", default="owned_pretrain.log", help="appended run log")
    parser.add_argument("--val-every", dest="val_every", type=int, default=1000)
    parser.add_argument("--val-size", dest="val_size", type=int, default=200)
    parser.add_argument("--val-skip", dest="val_skip", type=int, default=1,
                        help="keep every Nth every-50th-row holdout line (stream index %% (50*N) == 0)")
    parser.add_argument("--shuffle", choices=("stream", "global"), default="stream",
                        help="stream: 1024-row reservoir in file order; global: resample all "
                             "local parquet rows each pass across font blocks")
    parser.add_argument("--max-hours", dest="max_hours", type=float, default=0.0,
                        help="wall-clock budget; 0 = no limit")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--data", default=DEFAULT_DATA,
                        help="HF dataset name, or local parquet file/dir/glob")
    parser.add_argument("--charset-extra-file", dest="charset_extra_file", type=Path,
                        default=None,
                        help="UTF-8 file of extra single-character classes appended to build_charset()")
    parser.add_argument("--init", type=Path, default=None,
                        help="clean-room checkpoint to warm-start from; its charset must prefix the "
                             "target charset, and the head is expanded for appended classes")
    parser.add_argument("--exclude-text-file", dest="exclude_text_file", type=Path, default=None,
                        help="UTF-8 file of one stripped reference text per line; every training "
                             "row whose stripped text matches is excluded (for text-disjoint dev)")
    parser.add_argument("--digit-oversample", dest="digit_oversample", type=int, default=1,
                        help="repeat training rows containing a digit N times (1 = unchanged)")
    parser.add_argument("--config", default="nastaliq")
    parser.add_argument("--smoke", action="store_true",
                        help="2 steps on 32 random images, one decode; no network or GPU")
    return parser.parse_args(argv)


def log(path: Path | None, message: str) -> None:
    print(message, flush=True)
    if path is not None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")


def load_charset(extra_file: Path | None) -> list[str]:
    """Return build_charset() plus non-whitespace characters from extra_file, if given."""
    if extra_file is None:
        return build_charset()
    text = extra_file.read_text(encoding="utf-8").lstrip("\ufeff")
    extras = [ch for ch in text if not ch.isspace()]
    return build_charset(extras)


def load_excluded_texts(path: Path | None) -> set[str]:
    """Return stripped reference texts whose training rows must be excluded."""
    if path is None:
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()}


# ---- data -------------------------------------------------------------------

def to_pil(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes") is not None:
        value = value["bytes"]
    if isinstance(value, bytes | bytearray):
        return Image.open(io.BytesIO(value))
    raise TypeError(f"unsupported image value: {type(value).__name__}")


def preprocess(image: Image.Image, img_w: int, img_h: int = IMG_H) -> torch.Tensor | None:
    """L, mirror, height img_h keeping aspect, pad right with white. None if too wide."""
    gray = image.convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = gray.size
    new_w = max(1, round(img_h * w / h))
    if new_w > img_w:
        return None
    gray = gray.resize((new_w, img_h), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (img_w, img_h), 255)
    canvas.paste(gray, (0, 0))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0)


def make_sample(
    image: Any, text: str, img_w: int, index: dict[str, int], img_h: int = IMG_H
) -> Sample | None:
    tensor = preprocess(to_pil(image), img_w, img_h)
    if tensor is None:
        return None
    ref = str(text).strip()
    target = [index[ch] for ch in ref if ch in index]
    return Sample(image=tensor, target=target, ref=ref)


def _local_files(data: str, config: str) -> list[Path] | None:
    path = Path(data)
    if path.is_dir():
        files = sorted(path.rglob("*.parquet"))
        matching = [f for f in files if config in str(f)]
        files = matching or files
        if not files:
            raise FileNotFoundError(f"no parquet files under {data}")
        return files
    if any(ch in data for ch in "*?["):
        files = sorted(Path(p) for p in glob.glob(data, recursive=True))
        if not files:
            raise FileNotFoundError(f"no files match {data}")
        return files
    if path.is_file():
        return [path]
    return None


def _parquet_rows(files: Iterable[Path]) -> Iterator[tuple[Any, str]]:
    import pyarrow.parquet as pq

    for file in files:
        handle = pq.ParquetFile(file)
        for batch in handle.iter_batches(batch_size=64, columns=["image", "text"]):
            images = batch.column("image").to_pylist()
            texts = batch.column("text").to_pylist()
            yield from zip(images, texts, strict=True)


def _hf_rows(name: str, config: str) -> Iterator[tuple[Any, str]]:
    from datasets import load_dataset

    ds = load_dataset(name, config, split="train", streaming=True)
    for row in ds:
        yield row["image"], row["text"]


def _local_records(data: str, config: str) -> list[tuple[int, Any, str]] | None:
    """Materialize local parquet rows as (original stream index, image, text)."""
    files = _local_files(data, config)
    if files is None:
        return None
    import pyarrow.parquet as pq

    records: list[tuple[int, Any, str]] = []
    idx = 0
    for file in files:
        handle = pq.ParquetFile(file)
        for batch in handle.iter_batches(batch_size=256, columns=["image", "text"]):
            images = batch.column("image").to_pylist()
            texts = batch.column("text").to_pylist()
            for image, text in zip(images, texts, strict=True):
                if isinstance(image, dict) and image.get("bytes") is not None:
                    image = image["bytes"]
                records.append((idx, image, text))
                idx += 1
    return records


def raw_rows(data: str, config: str) -> Iterator[tuple[Any, str]]:
    files = _local_files(data, config)
    if files is not None:
        yield from _parquet_rows(files)
        return
    if importlib.util.find_spec("datasets") is None:
        raise RuntimeError(
            "datasets is not installed; pass --data as a local parquet file, directory or glob")
    yield from _hf_rows(data, config)


def load_validation(args: argparse.Namespace, index: dict[str, int]) -> list[Sample]:
    val: list[Sample] = []
    for idx, (image, text) in enumerate(raw_rows(args.data, args.config)):
        if idx % VAL_STRIDE:
            continue
        if (idx // VAL_STRIDE) % args.val_skip:
            continue
        sample = make_sample(image, text, args.imgW, index, args.imgH)
        if sample is not None:
            val.append(sample)
        if len(val) >= args.val_size:
            break
    return val


def shuffled(rows: Iterable[Sample], buffer: int, rng: random.Random) -> Iterator[Sample]:
    pool: list[Sample] = []
    for row in rows:
        if len(pool) < buffer:
            pool.append(row)
            continue
        slot = rng.randrange(buffer)
        yield pool[slot]
        pool[slot] = row
    rng.shuffle(pool)
    yield from pool


def train_samples(args: argparse.Namespace, index: dict[str, int]) -> Iterator[Sample]:
    rng = random.Random(SEED)
    order_rng = random.Random(SEED)
    records = _local_records(args.data, args.config) if args.shuffle == "global" else None
    if args.shuffle == "global" and records is None:
        raise RuntimeError("--shuffle global requires a local parquet --data file, dir or glob")
    excluded = load_excluded_texts(args.exclude_text_file)
    factor = max(1, int(args.digit_oversample))

    def passes() -> Iterator[Sample]:
        while True:
            produced = 0
            if records is None:
                source = (
                    (idx, image, text)
                    for idx, (image, text) in enumerate(raw_rows(args.data, args.config))
                )
            else:
                order = list(range(len(records)))
                order_rng.shuffle(order)
                source = (records[i] for i in order)
            for idx, image, text in source:
                if idx % VAL_STRIDE == 0:
                    continue
                if excluded and str(text).strip() in excluded:
                    continue
                sample = make_sample(image, text, args.imgW, index, args.imgH)
                if sample is None:
                    continue
                repeat = factor if factor > 1 and any(ch.isdigit() for ch in str(text)) else 1
                for _ in range(repeat):
                    produced += 1
                    yield sample
            if produced == 0:
                raise RuntimeError("no usable training rows in the stream")

    rows = passes()
    if args.subset > 0:
        rows = (s for _, s in zip(range(args.subset), rows, strict=False))
    yield from shuffled(rows, SHUFFLE_BUFFER, rng)


def batch_iter(samples: Iterator[Sample], size: int) -> Iterator[list[Sample]]:
    batch: list[Sample] = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == size:
            yield batch
            batch = []


def cycling_batches(make_batches: Callable[[], Iterator[list[Sample]]]) -> Iterator[list[Sample]]:
    """Yield batches forever, rebuilding the source each time one pass runs out.

    --subset caps a pass over the stream, so a long run outlasts a single pass. Caching the
    pass with itertools.cycle would hold every sample in memory, so the pass is rebuilt.
    """
    while True:
        produced = 0
        for batch in make_batches():
            produced += 1
            yield batch
        if produced == 0:
            raise RuntimeError("training batch source produced no batches")


def collate(batch: list[Sample]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = torch.stack([s.image for s in batch])
    targets = torch.tensor([i for s in batch for i in s.target], dtype=torch.long)
    lengths = torch.tensor([len(s.target) for s in batch], dtype=torch.long)
    return images, targets, lengths


# ---- training ---------------------------------------------------------------

def edit_distance(ref: str, hyp: str) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def lr_factor(step: int, total: int) -> float:
    warmup = min(500, max(1, total // 20))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(model: nn.Module, val: list[Sample], charset: list[str], device: torch.device,
             use_amp: bool, batch: int) -> float:
    model.eval()
    edits = 0
    total = 0
    for start in range(0, len(val), batch):
        chunk = val[start:start + batch]
        images = torch.stack([s.image for s in chunk]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        for hyp, sample in zip(decode_greedy(logits.float(), charset), chunk, strict=True):
            edits += edit_distance(sample.ref, hyp)
            total += len(sample.ref)
    model.train()
    return edits / max(total, 1)


def warm_start_state(state: dict[str, torch.Tensor], old_classes: int,
                     new_classes: int) -> dict[str, torch.Tensor]:
    """Copy an init state dict and expand the CTC head for appended charset classes.

    Shared head rows keep their learned weights and biases. New rows start at zero
    weight with a bias one unit below the smallest existing bias, so they stay quiet
    initially and are learned from gradients on rows that contain those characters.
    """
    if old_classes < 1 or new_classes < old_classes:
        raise ValueError("invalid warm-start class counts")
    weight = state.get("head.weight")
    bias = state.get("head.bias")
    if (weight is None or bias is None or weight.shape[0] != old_classes
            or bias.shape[0] != old_classes):
        raise ValueError("--init checkpoint head shape does not match its charset")
    expanded = {key: value.detach().cpu().clone() for key, value in state.items()}
    new_weight = torch.zeros(new_classes, weight.shape[1], dtype=weight.dtype)
    new_weight[:old_classes] = weight
    new_bias = torch.full((new_classes,), float(bias.min()) - 1.0, dtype=bias.dtype)
    new_bias[:old_classes] = bias
    expanded["head.weight"] = new_weight
    expanded["head.bias"] = new_bias
    return expanded


def load_init_state(path: Path, charset: list[str], backbone: str) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    init_charset = list(payload["charset"])
    charset_extras(init_charset)
    if len(init_charset) > len(charset) or charset[:len(init_charset)] != init_charset:
        raise ValueError("--init checkpoint charset is not a prefix of the target charset")
    if payload.get("backbone") != backbone:
        raise ValueError(f"--init backbone {payload.get('backbone')!r} differs from {backbone!r}")
    return warm_start_state(payload["model"], len(init_charset), len(charset))


def save_checkpoint(path: Path, model: HrnetCtcRecogniser, charset: list[str], step: int,
                    val_cer: float, img_h: int = IMG_H, img_w: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {"model": state, "charset": charset, "step": step, "val_cer": val_cer,
               "backbone": model.backbone_name, "img_h": img_h}
    if img_w is not None:
        payload["img_w"] = img_w
    torch.save(payload, path)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    charset = load_charset(args.charset_extra_file)
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    log_path = Path(args.log)
    out_path = Path(args.out)
    log(log_path, f"start data={args.data} config={args.config} device={device} "
                  f"backbone={args.backbone} steps={args.steps} batch={args.batch} accum={args.accum} "
                  f"imgW={args.imgW} imgH={args.imgH} lr={args.lr} amp={use_amp} "
                  f"charset_classes={len(charset)} digit_oversample={args.digit_oversample} "
                  f"exclude_text_file={args.exclude_text_file or '-'}")

    val = load_validation(args, index)
    if not val:
        raise RuntimeError("held-out validation slice is empty; check --data and --config")
    log(log_path, f"validation lines={len(val)}")

    model = HrnetCtcRecogniser(len(charset), pretrained=False, backbone=args.backbone)
    if args.init is not None:
        model.load_state_dict(load_init_state(args.init, charset, args.backbone), strict=True)
        log(log_path, f"warm-start init={args.init} init_classes verified classes={len(charset)}")
    model = model.to(device)
    model.train()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, args.steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batches = cycling_batches(lambda: batch_iter(train_samples(args, index), args.batch))

    started = time.monotonic()
    best = math.inf
    best_step = -1
    last_eval = -1
    step = 0
    skipped = 0
    window: list[float] = []

    def evaluate(at: int) -> None:
        nonlocal best, best_step, last_eval
        last_eval = at
        cer = validate(model, val, charset, device, use_amp, args.batch)
        improved = cer < best
        if improved:
            best, best_step = cer, at
            save_checkpoint(out_path, model, charset, at, cer,
                            img_h=args.imgH, img_w=args.imgW)
        log(log_path, f"val step={at} line_cer={cer:.4f} best={best:.4f}@{best_step}"
                      f"{' saved' if improved else ''}")

    while step < args.steps:
        if args.max_hours > 0 and time.monotonic() - started > args.max_hours * 3600:
            log(log_path, f"max-hours {args.max_hours} reached at step {step}")
            break
        opt.zero_grad(set_to_none=True)
        micro: list[float] = []
        finite = True
        for _ in range(args.accum):
            images, targets, lengths = collate(next(batches))
            images = images.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            log_probs = logits.float().log_softmax(-1).transpose(0, 1)   # [T, B, C]
            input_lengths = torch.full((log_probs.size(1),), log_probs.size(0),
                                       dtype=torch.long, device=device)
            loss = ctc(log_probs, targets.to(device), input_lengths, lengths.to(device))
            if not torch.isfinite(loss):
                finite = False
                break
            scaler.scale(loss / args.accum).backward()
            micro.append(loss.item())
        if not finite:
            skipped += 1
            if skipped > 200:
                raise RuntimeError("too many non-finite losses; stopping")
            opt.zero_grad(set_to_none=True)
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        window.append(sum(micro) / len(micro))
        if step % 50 == 0:
            mean = sum(window) / len(window)
            window.clear()
            log(log_path, f"step={step} loss={mean:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                          f"skipped={skipped}")
        if step % args.val_every == 0:
            evaluate(step)

    if last_eval != step:
        evaluate(step)
    log(log_path, f"done steps={step} best_val_line_cer={best:.4f}@{best_step} "
                  f"checkpoint={out_path}")


# ---- smoke ------------------------------------------------------------------

def run_smoke(img_w: int) -> None:
    started = time.perf_counter()
    torch.manual_seed(0)
    charset = build_charset()
    images = torch.rand(SMOKE_BATCH, 1, IMG_H, img_w)
    alef, beh = charset.index("\u0627"), charset.index("\u0628")
    targets = torch.tensor([alef, beh] * SMOKE_BATCH, dtype=torch.long)
    target_lengths = torch.full((SMOKE_BATCH,), 2, dtype=torch.long)
    model = HrnetCtcRecogniser(len(charset), pretrained=False)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    losses: list[float] = []
    for _ in range(2):
        log_probs = model(images).log_softmax(-1).transpose(0, 1)
        input_lengths = torch.full((SMOKE_BATCH,), log_probs.size(0), dtype=torch.long)
        loss = ctc(log_probs, targets, input_lengths, target_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError(f"smoke loss is not finite: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        decoded = decode_greedy(model(images[:1]), charset)[0]
    seconds = time.perf_counter() - started
    print(f"smoke losses=[{losses[0]:.4f}, {losses[1]:.4f}] decoded={decoded!r} "
          f"imgW={img_w} seconds={seconds:.2f}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        run_smoke(args.imgW)
        return 0
    args.batch = resolve_batch(args.batch, args.backbone)
    if args.accum < 1 or args.batch < 1 or args.steps < 1:
        raise SystemExit("--batch, --accum and --steps must be >= 1")
    if args.val_skip < 1 or args.val_size < 1:
        raise SystemExit("--val-skip and --val-size must be >= 1")
    if args.imgH < 1 or args.imgH % 32:
        raise SystemExit("--imgH must be a positive multiple of 32")
    if args.digit_oversample < 1:
        raise SystemExit("--digit-oversample must be >= 1")
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
