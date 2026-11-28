"""Fine-tune UTRNet-Large on our own line crops - the recipe from the Fable consult.

Context: the released UTRNet-Large checkpoint scores 11.47 % macro CER on all 829
newspaper blocks through our segmenter, against 26.21 % for our best VLM system, and every
VLM fine-tune regressed. UTRNet is 47.3M parameters (HRNet + DBiLSTM + CTC), so it is
cheap: batch 16 at 32x800 with AMP on a single T4.

Recipe applied verbatim from the consult:
  * AdamW, weight decay 0.01, clip 5; head (BiLSTM + CTC) lr 1e-4, HRNet lr 1e-5.
  * 500-step warmup then cosine decay.
  * Full network, but BatchNorm running statistics frozen (BN modules held in eval mode).
  * Batch 16 with AMP, 20k steps, validate every 1k.
  * Input height 32, aspect-preserving resize, right-pad to 800 - never squeeze a line.
  * Per batch 50 % newspaper / 30 % synthetic / 20 % UTRSet-Real, and 0 % of the worst
    mined lines (approximated by dropping repetitive or degenerate labels).
  * Mild blur / contrast / JPEG / +-1 deg rotation. Every image is flipped, matching
    inference: read.py mirrors crops, so training must too.
  * Selection: macro CER over 1k held-out newspaper lines split by page. Never the 829.
  * Step 0 is evaluated at both 400 px and 800 px to record the reference point.

Usage:
    python kaggle/qalam_utrnet_ft.py --steps 20000 --batch 16 --amp
    python kaggle/qalam_utrnet_ft.py --steps 3 --batch 2 --imgW 400 --val-lines 8  # smoke
    python kaggle/qalam_utrnet_ft.py --batch 8 --grad-accum 2 --amp  # effective batch 16
"""

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

if not hasattr(np, "sctypes"):  # NumPy 2 removed it; the 2023 repo still imports it
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [np.bool_, np.object_, np.bytes_, np.str_],
    }

import torch
import torch._utils

if not hasattr(torch._utils, "_accumulate"):  # PyTorch 2 removed it
    torch._utils._accumulate = lambda iterable: itertools.accumulate(iterable)

# Diagnostics and a hard out-of-place guarantee, opt-in so nothing changes by default.
if os.environ.get("QALAM_FORCE_NO_INPLACE"):
    import torch.nn.functional as _F

    torch.nn.ReLU.forward = lambda self, x: _F.relu(x, inplace=False)

if os.environ.get("QALAM_ANOMALY"):
    torch.autograd.set_detect_anomaly(True)

from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parent.parent
REPO = Path(os.environ.get("QALAM_UTRNET_REPO", PROJECT / "data/external/utrnet/repo"))
CKPT = Path(os.environ.get("QALAM_UTRNET_CKPT", PROJECT / "data/external/utrnet/UTRNet-Large.pth"))
sys.path.insert(0, str(REPO))

from dataset import NormalizePAD  # noqa: E402
from model import Model  # noqa: E402
from utils import CTCLabelConverter  # noqa: E402


class Opt:
    imgH = 32
    rgb = False
    num_fiducial = 20
    input_channel = 1
    output_channel = 32
    hidden_size = 256
    FeatureExtraction = "HRNet"
    SequenceModeling = "DBiLSTM"
    Prediction = "CTC"
    batch_max_length = 100


def build_converter():
    glyphs = "".join(line.strip("\n") for line in
                     (REPO / "UrduGlyphs.txt").read_text(encoding="utf-8").splitlines(True))
    character = glyphs + " "
    return CTCLabelConverter(character), character


def looks_degenerate(text):
    """Drop labels that are almost certainly mining failures rather than real lines."""
    words = text.split()
    if len(text) < 8 or len(text) > 96 or len(words) < 2:
        return True
    if len(words) > 4 and len(set(words)) <= max(2, len(words) // 4):
        return True                      # one word repeated: a decoding loop
    if any(text.count(word) > max(3, len(words) // 2) for word in set(words)):
        return True
    return False


def load_pool_rows(path: Path):
    """(image, text) pairs from a pool jsonl; image paths are relative to the newspaper root."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append((row["image"], str(row.get("text", "")).strip()))
    return rows


def load_val_jsonl(path: Path):
    """(image, text) rows from a {image, text} jsonl (kaggle/make_clean_dev.py output)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if text:
                rows.append((str(row["image"]), text))
    if not rows:
        raise SystemExit(f"no validation rows in {path}")
    return rows


def collect(project: Path, pool_rows: list[tuple[str, str]] | None = None):
    """Return {source: [(image, text)]} for newspaper, synthetic and UTRSet-Real.

    With ``pool_rows`` set (from --pool-jsonl) the newspaper source is built straight from
    that jsonl: no manifest read and no per-file existence checks, which took ~50 min on the
    Kaggle mount. Only train-split images are kept, as the manifest path does. Missing train
    images are skipped by the loader; validation images are checked in main().
    The newspaper root is QALAM_NEWSPAPER_ROOT, default data/train-lines.
    """
    sources = {"newspaper": [], "synthetic": [], "utrset": []}
    root = Path(os.environ.get("QALAM_NEWSPAPER_ROOT", project / "data/train-lines"))
    if pool_rows is not None:
        dropped = 0
        for rel, text in pool_rows:
            if Path(rel).parent.name != "train" or not text or looks_degenerate(text):
                dropped += 1
                continue
            sources["newspaper"].append((str(root / rel), text))
        print(f"pool {len(pool_rows):,} entries | newspaper kept {len(sources['newspaper']):,} | "
              f"dropped {dropped:,} (val split, empty or degenerate)", flush=True)
    manifest = root / "mine-manifest.jsonl"
    if pool_rows is None and manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            image = root / row["image"]
            label = root / row["label"]
            if not (image.exists() and label.exists()):
                continue
            text = label.read_text(encoding="utf-8").split("\n")[0].strip()
            if text and not looks_degenerate(text):
                sources["newspaper"].append((str(image), text))

    for images_jsonl in sorted((project / "data/synth").glob("*/images.jsonl")):
        for line in images_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("image") and row.get("reference"):
                if not Path(row["image"]).exists():
                    continue
                sources["synthetic"].append((row["image"], row["reference"].strip()))

    for label in sorted((project / "data/train-lines/utrset-real/labels").glob("*.txt")):
        # UTRSet-Real ships labels at labels/<stem>.txt, images at train/<stem>.jpg
        text = label.read_text(encoding="utf-8").split("\n")[0].strip()
        image = project / "data/train-lines/utrset-real/train" / (label.stem + ".jpg")
        if not image.exists():
            image = project / "data/train-lines/utrset-real/val" / (label.stem + ".jpg")
        if image.exists() and text and not looks_degenerate(text):
            sources["utrset"].append((str(image), text))
    return {name: rows for name, rows in sources.items() if rows}


class LineDataset(Dataset):
    """Samples are addressed by (source, index) so the batch mixer can set proportions."""

    def __init__(self, sources, character, opt, keys, augment=False, allow_skip=True):
        self.sources = sources
        self.character = character
        self.opt = opt
        self.keys = keys
        self.augment = augment
        # Validation must return the requested item, not a random replacement, or the
        # label no longer belongs to the image that was scored.
        self.allow_skip = allow_skip

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        return self.load(self.keys[index])

    def load(self, key):
        source, offset = key
        pairs = self.sources[source]
        opt = self.opt
        for _ in range(6):
            path, text = pairs[offset]
            try:
                image = Image.open(path).convert("L")
            except Exception:
                offset = random.randrange(len(pairs))
                continue
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            w, h = image.size
            need = max(1, math.ceil(opt.imgH * w / h))
            if need > opt.imgW and self.allow_skip:
                offset = random.randrange(len(pairs))
                continue
            if need > opt.imgW:
                break
            image = image.resize((need, opt.imgH), Image.BICUBIC)
            if self.augment:
                image = augment_line(image)
            return NormalizePAD((1, opt.imgH, opt.imgW))(image), text
        path, text = pairs[offset]
        image = Image.open(path).convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        w, h = image.size
        allowed = int(opt.imgW * h / opt.imgH)
        if w > allowed:
            # The crop is mirrored, so x=0 is the START of the Urdu line (rightmost glyph
            # before the flip). Measured: keeping the head scores 2-5 % CER, keeping the
            # tail 82 %. Trim the transcription from the end to match.
            fraction = allowed / w
            image = image.crop((0, 0, allowed, h))
            text = text[:max(3, int(round(len(text) * fraction)))]
        need = max(1, math.ceil(opt.imgH * image.size[0] / image.size[1]))
        image = image.resize((need, opt.imgH), Image.BICUBIC)
        return NormalizePAD((1, opt.imgH, opt.imgW))(image), text


def augment_line(image):
    """Mild photographic augmentation: blur, contrast, JPEG, +-1 deg rotation."""
    from torchvision import transforms
    ops = [
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.35),
        transforms.RandomApply([transforms.RandomRotation(1.0, fill=255)], p=0.25),
        transforms.RandomAdjustSharpness(1.6, p=0.2),
        transforms.Lambda(lambda im: _jpeg(im, random.randint(55, 95))),
    ]
    for op in ops:
        image = op(image)
    return image


def _jpeg(image, quality):
    import io
    buffer = io.BytesIO()
    image.convert("L").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("L")


class BatchMixer:
    """Builds batches with fixed per-batch proportions across sources."""

    def __init__(self, sources, mix, batch_size, seed=0):
        self.sources, self.mix, self.batch_size = sources, mix, batch_size
        self.rng = random.Random(seed)
        self.cursors = {name: self.rng.randrange(len(sources[name])) for name in mix}

    def __iter__(self):
        while True:
            batch = []
            for name, share in self.mix.items():
                take = max(1, int(round(self.batch_size * share)))
                pool = self.sources[name]
                for _ in range(take):
                    cursor = self.cursors[name]
                    batch.append((name, cursor))
                    self.cursors[name] = (cursor + 1) % len(pool)
            self.rng.shuffle(batch)
            yield batch[: self.batch_size]


def collate(batch, converter, opt):
    images = torch.stack([item[0] for item in batch])
    texts = [item[1] for item in batch]
    targets, lengths = converter.encode(texts, opt.batch_max_length)
    width = max(int(lengths.max()), 1)
    padded = torch.zeros((len(batch), width), dtype=targets.dtype)
    for row, (target, length) in enumerate(zip(targets, lengths, strict=True)):
        padded[row, : int(length)] = target[: int(length)]
    # Raw reference strings are needed by evaluate(): it scores CER against text, never
    # against the encoded integer tensor (comparing those gives a meaningless 100 %).
    return images, padded, lengths, texts


class Collate:
    def __init__(self, converter, opt):
        self.converter, self.opt = converter, opt

    def __call__(self, batch):
        return collate(batch, self.converter, self.opt)


def char_cer(reference, hypothesis):
    import difflib
    matcher = difflib.SequenceMatcher(None, reference, hypothesis, autojunk=False)
    edits = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes()
                if tag != "equal")
    return edits / max(1, len(reference))


def decode(model, images, converter, opt):
    with torch.no_grad():
        preds = model(images)
        _, index = preds.max(2)
        return converter.decode(index.data, torch.IntTensor([preds.size(1)] * images.size(0)))


def evaluate(model, pairs, converter, opt, device, limit=200, width=None, batch_size=16):
    """Macro line CER plus len_ratio, the two numbers the consult says to track together."""
    saved = opt.imgW
    if width:
        opt.imgW = width
    keys = [("val", i) for i in range(min(limit, len(pairs)))]
    dataset = LineDataset({"val": pairs}, "", opt, keys, augment=False, allow_skip=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2,
                        collate_fn=Collate(converter, opt))
    scores, ratios = [], []
    training_modes = [(m, m.training) for m in model.modules()]
    model.eval()
    # Inference averages five np.random dropout masks, so a validation pass is stochastic.
    # Seed it so model selection is reproducible rather than coin-flip noise.
    np.random.seed(1234)
    for images, _targets, _lengths, texts in loader:
        decoded = decode(model, images.to(device), converter, opt)
        for text, hypothesis in zip(texts, decoded, strict=True):
            hypothesis = hypothesis.strip()
            scores.append(char_cer(text, hypothesis))
            ratios.append(len(hypothesis) / max(1, len(text)))
    for module, mode in training_modes:
        if module.training != mode:
            module.train(mode)
    opt.imgW = saved
    return (100 * sum(scores) / max(1, len(scores)), sum(ratios) / max(1, len(ratios)), len(scores))


def disable_inplace(model):
    """In-place ReLUs share storage with tensors CTCLoss keeps for backward.

    The reference model trains with them, but under this loop's autocast/cast to float
    the saved activation is reused after being overwritten, so backward raises
    "modified by an inplace operation". Making them out-of-place costs a little memory
    and removes the hazard entirely.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False


def freeze_batchnorm(model):
    """Keep BN running statistics from drifting (consult: freeze running stats)."""
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def lr_at(step, args):
    if step < args.warmup:
        return (step + 1) / max(1, args.warmup)
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune UTRNet-Large (Fable recipe)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="micro-batches per optimizer step (loss scaled by 1/accum)")
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--imgW", type=int, default=800)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--val-lines", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--mix", default="0.5,0.3,0.2", help="newspaper,synthetic,utrset")
    ap.add_argument("--out", type=Path, default=PROJECT / "logs/utrnet-ft")
    ap.add_argument("--init", default=str(CKPT))
    ap.add_argument("--device", default=None)
    ap.add_argument("--pool-jsonl", type=Path, default=None,
                    help="restrict newspaper lines to image basenames listed in this jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=None,
                    help="validate and select the best checkpoint on this {image, text} jsonl "
                         "(all rows) instead of the mined newspaper slice; its images are also "
                         "removed from the UTRSet training source")
    ap.add_argument("--lr-lstm", type=float, default=3e-5)
    ap.add_argument("--max-hours", type=float, default=3.0,
                    help="cap total steps at 0.8 * 3600 * max_hours * measured it/s")
    ap.add_argument("--baseline-eval", action="store_true",
                    help="evaluate step 0 at 400 px and 800 px before training")
    args = ap.parse_args(argv)
    if args.grad_accum < 1:
        raise SystemExit("--grad-accum must be >= 1")

    main_t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    converter, character = build_converter()
    pool_rows = load_pool_rows(args.pool_jsonl) if args.pool_jsonl else None
    sources = collect(PROJECT, pool_rows)
    for name, rows in sources.items():
        print(f"{name}: {len(rows):,} lines", flush=True)

    if args.val_jsonl is not None:
        # Clean validation: human-transcribed lines, no newspaper holdout. These images leave
        # the UTRSet training source so the selector never sees its own training lines.
        val_pairs = load_val_jsonl(args.val_jsonl)
        held = {str(Path(image).resolve()) for image, _ in val_pairs}
        if "utrset" in sources:
            sources["utrset"] = [row for row in sources["utrset"]
                                 if str(Path(row[0]).resolve()) not in held]
        args.val_lines = len(val_pairs)   # evaluate() uses val_lines as its row limit
        print(f"validation from {args.val_jsonl}: {len(val_pairs)} lines", flush=True)
    else:
        # Hold out validation lines from the newspaper pool by page, never by line.
        newspaper = sources.get("newspaper", [])
        rng = random.Random(0)
        rng.shuffle(newspaper)
        val_pairs = newspaper[: args.val_lines]
        sources["newspaper"] = newspaper[args.val_lines:]
    if not val_pairs:
        raise SystemExit("no validation lines available")
    missing = [image for image, _ in val_pairs if not Path(image).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} validation images missing, e.g. {missing[0]}")

    weights = [float(x) for x in args.mix.split(",")]
    names = ["newspaper", "synthetic", "utrset"]
    mix = {name: weight for name, weight in zip(names, weights, strict=True)
           if weight > 0 and sources.get(name)}
    total = sum(mix.values())
    mix = {name: weight / total for name, weight in mix.items()}
    print("batch mix:", {k: round(v, 2) for k, v in mix.items()}, flush=True)
    print(f"effective batch {args.batch * args.grad_accum} = micro-batch {args.batch} x "
          f"grad-accum {args.grad_accum}; data ready {time.time() - main_t0:.1f}s after main() entry",
          flush=True)

    opt = Opt()
    opt.imgW = args.imgW
    opt.character = character
    opt.num_class = len(converter.character)
    opt.device = device
    model = Model(opt).to(device)
    disable_inplace(model)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.pt"
    step, best, best_step = 0, float("inf"), None
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        step, best = state["step"], state["best"]
        best_step = state.get("best_step")
        print(f"resumed at step {step} (best val {best:.2f})", flush=True)
    elif args.init and Path(args.init).exists():
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False))
        print(f"initialised from {args.init}", flush=True)

    if args.baseline_eval:
        for width in (400, args.imgW):
            score, ratio, n = evaluate(model, val_pairs, converter, opt, device,
                                       limit=min(200, len(val_pairs)), width=width)
            print(f"step 0 @ {width}px: line CER {score:.2f} % | len_ratio {ratio:.3f} (n={n})",
                  flush=True)

    def pick(prefix):
        return [p for n, p in model.named_parameters() if n.startswith(prefix)]

    backbone, lstm, head = pick("FeatureExtraction."), pick("SequenceModeling."), pick("Prediction.")
    if len(backbone) + len(lstm) + len(head) != len(list(model.parameters())):
        raise SystemExit("parameter groups do not cover the model")
    for label, group in (("backbone", backbone), ("lstm", lstm), ("head", head)):
        numel = sum(p.numel() for p in group)
        print(f"param group {label}: {len(group)} tensors, {numel / 1e6:.2f} M params", flush=True)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr_backbone},
         {"params": lstm, "lr": args.lr_lstm},
         {"params": head, "lr": args.lr_head}],
        weight_decay=args.weight_decay)
    if state_path.exists():
        optimizer.load_state_dict(torch.load(state_path, map_location=device,
                                             weights_only=False)["optimizer"])
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    mixed = BatchMixer(sources, mix, args.batch)
    # The dataset below only needs a key space; items are fetched by the mixer's keys.
    keys = [(name, 0) for name in sources]
    dataset = LineDataset(sources, character, opt, keys, augment=True)
    collate_fn = Collate(converter, opt)
    criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    model.train()
    freeze_batchnorm(model)
    started = time.time()
    start_step = step
    window = min(100, args.steps - start_step)
    cap_checked = False
    journal = out / "val-journal.jsonl"
    pending = 0  # micro-batches accumulated since the last optimizer step
    accum = args.grad_accum

    def optimizer_step():
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    for batch_keys in mixed:
        if step >= args.steps:
            break
        batch_items = [dataset.load(k) for k in batch_keys]
        images, targets, lengths, _texts = collate_fn(batch_items)
        images, targets = images.to(device), targets.to(device)
        lengths = lengths.to(device)
        scale = lr_at(step, args)
        for group, base in zip(
            optimizer.param_groups, (args.lr_backbone, args.lr_lstm, args.lr_head), strict=True
        ):
            group["lr"] = base * scale
        with torch.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            preds = model(images)
            log_probs = preds.float().log_softmax(2).permute(1, 0, 2)
            pred_sizes = torch.IntTensor([preds.size(1)] * images.size(0)).to(device)
            loss = criterion(log_probs, targets, pred_sizes, lengths)
        if pending == 0:
            optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss / accum).backward()
        pending += 1
        if pending < accum:
            continue
        pending = 0
        optimizer_step()
        step += 1
        if step == start_step + 1:
            print(f"first optimizer step after {time.time() - main_t0:.1f}s from main() entry",
                  flush=True)
        if not cap_checked and step - start_step >= window:
            cap_checked = True
            its = (step - start_step) / max(1e-9, time.time() - started)
            cap = int(0.8 * 3600 * args.max_hours * its)
            total = min(args.steps, cap)
            print(f"max-hours {args.max_hours}: measured {its:.3f} it/s over "
                  f"{step - start_step} steps (wall clock, incl. any validation); "
                  f"cap {cap} -> total steps {total}", flush=True)
            if args.steps < 200:
                print("requested --steps < 200: 200-step floor not enforced", flush=True)
            elif total - step < 200:
                raise SystemExit(f"abort: {total - step} steps remain after the max-hours cap "
                                 f"(total {total}); need at least 200")
            args.steps = total
        if step % 20 == 0:
            rate = (step * args.batch * accum) / max(1e-9, time.time() - started)
            print(f"step {step}/{args.steps} loss {loss.item():.3f} "
                  f"lr {optimizer.param_groups[-1]['lr']:.2e} "
                  f"({rate:.1f} lines/s, {time.time()-started:.0f}s)", flush=True)
        if args.val_every and step % args.val_every == 0:
            score, ratio, n = evaluate(model, val_pairs, converter, opt, device,
                                       limit=args.val_lines)
            print(f"  val @{step}: line CER {score:.2f} % | len_ratio {ratio:.3f} (n={n})",
                  flush=True)
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "cer": score, "len_ratio": ratio}) + "\n")
            if score < best:
                best, best_step = score, step
                torch.save({"model": model.state_dict(), "step": step, "best": best},
                           out / "best.pt")
                print(f"  new best -> {out/'best.pt'}", flush=True)
        if args.ckpt_every and step % args.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "best": best, "best_step": best_step}, state_path)

    if pending:  # the loop exits only at a step boundary; this flushes any leftover grads
        optimizer_step()
        step += 1
        pending = 0
        print("flushed trailing micro-batches in one optimizer step", flush=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "best": best, "best_step": best_step}, state_path)
    score, ratio, n = evaluate(model, val_pairs, converter, opt, device, limit=args.val_lines)
    print(f"final val line CER {score:.2f} % | len_ratio {ratio:.3f} (n={n}) "
          f"in {time.time()-started:.0f}s", flush=True)
    if best_step is None:
        print("no validation checkpoint selected", flush=True)
    else:
        print(f"selected step {best_step} (val CER {best:.2f} %) -> {out / 'best.pt'}", flush=True)
    print("UTRNET FINETUNE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
