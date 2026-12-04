"""Fine-tune the clean-room HRNet+BiLSTM+CTC recogniser on our own line data.

Starts from a checkpoint written by kaggle/owned_pretrain.py ({"model", "charset", "step",
"val_cer"}); the charset must equal build_charset().

Data: newspaper lines from --pool-jsonl (the filtered mined pool; train split only unless
--pool-any-split, degenerate labels dropped) and UTRSet-Real from --utrset-dir (labels/<stem>.txt with train/ or val/
<stem>.jpg). Batches mix the sources in the proportions of --mix (newspaper,utrset), default
0.8,0.2. The pool and mix rules follow kaggle/qalam_utrnet_ft.py; they are re-implemented here
because that script imports the vendored UTRNet repo at import time.

Per line: L, mirrored, height 32 keeping the aspect, padded to --imgW (owned_pretrain.preprocess).
Lines wider than --imgW are fitted, not skipped: resized to --imgW wide (height shrinks below
32, aspect kept) and centred vertically on white at 32.

Validation: corpus line CER on held-out newspaper lines (never the 829 blocks), every
--val-every steps and at the end. The best checkpoint goes to --out whenever it improves.
With --val-jsonl (e.g. kaggle/make_clean_dev.py output, human-transcribed UTRSet lines) the
validation set is that file instead: all rows, no newspaper holdout; its images are also
removed from the UTRSet training source.

Usage (Kaggle GPU; repo src/ on PYTHONPATH):
  PYTHONPATH=src python kaggle/owned_finetune.py --init owned_pretrain.pt \
      --pool-jsonl pool.jsonl --utrset-dir data/train-lines/utrset-real \
      --steps 5000 --batch 16 --lr 1e-4 --max-hours 3 --out /kaggle/working/owned_finetune.pt

Smoke test (no data, no network, no GPU, no files written):
  PYTHONPATH=src python kaggle/owned_finetune.py --smoke
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from PIL import Image
from torch import nn

from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset

PROJECT = Path(__file__).resolve().parents[1]
SEED = 0
SOURCE_NAMES = ("newspaper", "utrset")
DEFAULT_MIX = "0.8,0.2"
CLIP_NORM = 5.0
SMOKE_TEXTS = ("ہمارے دفاتر اور حجرے", "عوام کیلئے ہر وقت کھلے", "پشاور این این آئی")
SMOKE_LINES = 8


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
Sample = op.Sample
LOG_EVERY = 500            # drawn samples between wide_fit counter lines


def fit_preprocess(image: Image.Image, img_w: int, img_h: int = op.IMG_H) -> tuple[torch.Tensor, bool]:
    """(tensor, wide). Narrow lines: owned_pretrain.preprocess (pad right). Wide lines: resize the
    whole line to img_w (height shrinks below IMG_H), then centre it vertically on white."""
    tensor = op.preprocess(image, img_w, img_h)
    if tensor is not None:
        return tensor, False
    gray = image.convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = gray.size
    new_h = min(img_h, max(1, round(h * img_w / w)))
    resized = gray.resize((img_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (img_w, img_h), 255)
    canvas.paste(resized, (0, (img_h - new_h) // 2))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0), True


def make_fit_sample(image: Any, text: str, img_w: int, index: dict[str, int],
                    img_h: int = op.IMG_H) -> tuple[Sample, bool]:
    tensor, wide = fit_preprocess(op.to_pil(image), img_w, img_h)
    ref = str(text).strip()
    target = [index[ch] for ch in ref if ch in index]
    return Sample(image=tensor, target=target, ref=ref), wide


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--init", type=Path, default=None,
                        help="owned_pretrain checkpoint to start from "
                             "(required unless --smoke or --resume)")
    parser.add_argument("--pool-jsonl", dest="pool_jsonl", type=Path, default=None,
                        help="filtered mined line pool: one {image, text} json object per line")
    parser.add_argument("--utrset-dir", dest="utrset_dir", type=Path, default=None,
                        help="UTRSet-Real directory holding labels/, train/ and val/")
    parser.add_argument("--pool-any-split", dest="pool_any_split", action="store_true",
                        help="keep pool rows from any directory, not only train/ "
                             "(for ALTO-style alto-lines/<book>/<name>.png pools)")
    parser.add_argument("--steps", type=int, default=5000, help="optimizer steps")
    parser.add_argument("--batch", type=int, default=None,
                        help="micro-batch size; default 16 (hrnet_w48: 12, hrnet_w64: 8)")
    parser.add_argument("--backbone", choices=op.BACKBONES, default=None,
                        help="optional check: the architecture always comes from --init "
                             "(default: the checkpoint's backbone; hrnet_w32 if absent)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--imgW", type=int, default=800, help="padded line width in pixels")
    parser.add_argument("--img-h", dest="img_h", type=int, default=op.IMG_H,
                        help="line height in pixels fed to the model (default 32)")
    parser.add_argument("--mix", default=DEFAULT_MIX, help="newspaper,utrset batch shares")
    parser.add_argument("--val-jsonl", dest="val_jsonl", type=Path, default=None,
                        help="validation {image, text} jsonl used instead of the mined newspaper "
                             "slice; also excluded from the UTRSet training source")
    parser.add_argument("--val-lines", dest="val_lines", type=int, default=200)
    parser.add_argument("--val-every", dest="val_every", type=int, default=500)
    parser.add_argument("--max-hours", dest="max_hours", type=float, default=0.0,
                        help="wall-clock budget; 0 = no limit")
    parser.add_argument("--out", type=Path, default=Path("owned_finetune.pt"),
                        help="best checkpoint path")
    parser.add_argument("--save-every", dest="save_every", type=int, default=0,
                        help="every N optimizer steps overwrite the <out>.last.pt resume checkpoint; "
                             "0 = off")
    parser.add_argument("--keep-steps", dest="keep_steps", action="store_true",
                        help="with --save-every also keep <out>.step<N>.pt at each save "
                             "(one full payload per save)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="resume checkpoint written by --save-every; continues at its step")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="RNG seed for torch, numpy and every random.Random in this script")
    parser.add_argument("--smoke", action="store_true",
                        help="8 random lines, 3 fake references, 1 optimizer step; no data")
    return parser.parse_args(argv)


def log(message: str) -> None:
    print(message, flush=True)


# ---- data -------------------------------------------------------------------

def looks_degenerate(text: str) -> bool:
    """Drop labels that are almost certainly mining failures rather than real lines."""
    words = text.split()
    if len(text) < 8 or len(text) > 96 or len(words) < 2:
        return True
    if len(words) > 4 and len(set(words)) <= max(2, len(words) // 4):
        return True                      # one word repeated: a decoding loop
    return any(text.count(word) > max(3, len(words) // 2) for word in set(words))


def newspaper_root() -> Path:
    return Path(os.environ.get("QALAM_NEWSPAPER_ROOT", PROJECT / "data/train-lines"))


RESOLVE_BUDGET_S = 20.0
_RESOLVED: dict[tuple[Path, str], Path] = {}
_BASENAMES: dict[Path, dict[str, Path]] = {}


def _root_levels(root: Path) -> list[str]:
    """First two levels of root, for diagnostics."""
    if not root.is_dir():
        return [f"<{root} is not a directory>"]
    lines: list[str] = []
    for child in sorted(root.iterdir())[:40]:
        lines.append(child.name + ("/" if child.is_dir() else ""))
        if child.is_dir():
            lines.extend(f"{child.name}/{grand.name}" + ("/" if grand.is_dir() else "")
                         for grand in sorted(child.iterdir())[:40])
    return lines


def _basename_index(root: Path) -> dict[str, Path]:
    """Map basename -> first file under root; one rglob per root, capped at RESOLVE_BUDGET_S."""
    index = _BASENAMES.get(root)
    if index is None:
        index = {}
        deadline = time.monotonic() + RESOLVE_BUDGET_S
        for path in root.rglob("*"):
            if path.is_file():
                index.setdefault(path.name, path)
            if time.monotonic() > deadline:
                log(f"basename scan of {root} stopped after {RESOLVE_BUDGET_S:.0f}s")
                break
        _BASENAMES[root] = index
    return index


def resolve_pool_image(root: Path, rel: str) -> Path:
    """Resolve a pool-relative image path under root; the first existing candidate wins."""
    key = (root, rel)
    cached = _RESOLVED.get(key)
    if cached is not None:
        return cached
    rel_path = Path(rel)
    for candidate in (root / rel_path, root / "qaari-lines" / rel_path,
                      root / "data" / "train-lines" / rel_path):
        if candidate.is_file():
            _RESOLVED[key] = candidate
            return candidate
    found = _basename_index(root).get(rel_path.name)
    if found is None:
        raise FileNotFoundError(f"{rel} not found under {root}; root levels: {_root_levels(root)}")
    _RESOLVED[key] = found
    return found


class Line(NamedTuple):
    """Training line: absolute image path, transcript, and pool-relative path (newspaper only)."""
    path: str
    text: str
    rel: str = ""


def collect_sources(pool: Path | None, utrset: Path | None,
                    pool_any_split: bool = False) -> dict[str, list[Line]]:
    """Return {source: [Line]} with absolute image paths; sources with no usable rows are omitted."""
    sources: dict[str, list[Line]] = {name: [] for name in SOURCE_NAMES}
    if pool is not None:
        root = newspaper_root()
        dropped, missing, first_rows, last_error = 0, 0, [], ""
        for line in pool.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if len(first_rows) < 3:
                first_rows.append(line.strip())
            row = json.loads(line)
            rel, text = str(row["image"]), str(row.get("text", "")).strip()
            wrong_split = not pool_any_split and Path(rel).parent.name != "train"
            if wrong_split or not text or looks_degenerate(text):
                dropped += 1
                continue
            try:
                path = resolve_pool_image(root, rel).absolute()
            except FileNotFoundError as exc:
                missing += 1
                last_error = str(exc)
                continue
            sources["newspaper"].append(Line(str(path), text, rel))
        if not sources["newspaper"] and missing:
            raise FileNotFoundError(
                f"no pool image resolved; root={root} first pool rows={first_rows} "
                f"last miss: {last_error}")
        log(f"pool kept {len(sources['newspaper']):,} newspaper lines, dropped {dropped:,}, "
            f"unresolved {missing:,}")
    if utrset is not None:
        for label in sorted((utrset / "labels").glob("*.txt")):
            text = label.read_text(encoding="utf-8").split("\n")[0].strip()
            image = utrset / "train" / (label.stem + ".jpg")
            if not image.exists():
                image = utrset / "val" / (label.stem + ".jpg")
            if image.exists() and text and not looks_degenerate(text):
                sources["utrset"].append(Line(str(image.absolute()), text))
    return {name: rows for name, rows in sources.items() if rows}


def load_val_jsonl(path: Path) -> list[tuple[str, str]]:
    """(image, text) rows from a {image, text} jsonl; rows with no text are dropped."""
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


def parse_mix(text: str, sources: dict[str, list]) -> dict[str, float]:
    weights = [float(x) for x in text.split(",")]
    if len(weights) != len(SOURCE_NAMES):
        raise SystemExit(f"--mix needs {len(SOURCE_NAMES)} values: {','.join(SOURCE_NAMES)}")
    mix = {n: w for n, w in zip(SOURCE_NAMES, weights, strict=True) if w > 0 and n in sources}
    total = sum(mix.values())
    if total <= 0:
        raise SystemExit("--mix selects no available source")
    return {name: weight / total for name, weight in mix.items()}


class BatchMixer:
    """Builds batches of (source, offset) keys with fixed per-batch proportions."""

    def __init__(self, sources: dict[str, list], mix: dict[str, float], batch: int) -> None:
        self.sources, self.mix, self.batch = sources, mix, batch
        self.rng = random.Random(SEED)
        self.cursors = {name: 0 for name in mix}

    def next_keys(self) -> list[tuple[str, int]]:
        keys: list[tuple[str, int]] = []
        for name, share in self.mix.items():
            take = max(1, round(self.batch * share))
            size = len(self.sources[name])
            for _ in range(take):
                keys.append((name, self.cursors[name]))
                self.cursors[name] = (self.cursors[name] + 1) % size
        self.rng.shuffle(keys)
        return keys[: self.batch]


def read_sample(path: str, text: str, img_w: int, index: dict[str, int],
                stats: dict[str, int] | None = None, img_h: int = op.IMG_H) -> Sample | None:
    """None only for a genuine read failure or a label with no charset characters.
    stats (optional) counts drawn samples and the wide ones fitted to img_w."""
    try:
        with Image.open(path) as image:
            image.load()
            sample, wide = make_fit_sample(image, text, img_w, index, img_h)
    except OSError:
        return None
    if not sample.target:
        return None
    if stats is not None:
        stats["drawn"] = stats.get("drawn", 0) + 1
        stats["wide_fit"] = stats.get("wide_fit", 0) + int(wide)
    return sample


RESAMPLE_DRAWS = 64        # only genuine read failures consume a draw; wide lines are fitted
_missing_logged = False


def _re_resolve(line: Line) -> str:
    """Stored path unreadable: log the first one once, re-resolve it once, else raise with the path."""
    global _missing_logged
    path = Path(line.path)
    if not _missing_logged:
        _missing_logged = True
        size = path.stat().st_size if path.exists() else "missing"
        log(f"missing training image: file={path} size={size} suffix={path.suffix!r}")
    if not line.rel:
        raise FileNotFoundError(f"training image missing: {path}")
    root = newspaper_root()
    _RESOLVED.pop((root, line.rel), None)
    try:
        return str(resolve_pool_image(root, line.rel).absolute())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"training image missing: {path}; re-resolve failed: {exc}") from exc


def sample_for(sources: dict[str, list[Line]], key: tuple[str, int], img_w: int,
               index: dict[str, int], rng: random.Random,
               stats: dict[str, int] | None = None, img_h: int = op.IMG_H) -> Sample:
    """Load one sample from its stored absolute path; redraw from the same source only on a read failure."""
    name, offset = key
    rows = sources[name]
    path = ""
    for _ in range(RESAMPLE_DRAWS):
        line = rows[offset]
        path = line.path
        if not os.access(path, os.R_OK):
            path = _re_resolve(line)
        sample = read_sample(path, line.text, img_w, index, stats, img_h=img_h)
        if sample is not None:
            if stats is not None and stats["drawn"] % LOG_EVERY == 0:
                log(f"samples={stats['drawn']} wide_fit={stats['wide_fit']}")
            return sample
        offset = rng.randrange(len(rows))
    raise RuntimeError(f"no usable {name} line after {RESAMPLE_DRAWS} draws; last path {path}")


def build_validation(rows: Sequence[Sequence[str]], img_w: int, index: dict[str, int],
                     img_h: int = op.IMG_H) -> list[Sample]:
    val: list[Sample] = []
    for path, text, *_ in rows:
        if not Path(path).exists():
            raise SystemExit(f"validation image missing: {path}")
        sample = read_sample(path, text, img_w, index,
                             img_h=img_h)
        if sample is not None:
            val.append(sample)
    if not val:
        raise SystemExit("no usable validation lines; check --pool-jsonl and --imgW")
    return val


def prepare_data(args: argparse.Namespace, index: dict[str, int]
                 ) -> tuple[dict[str, list], list[Sample]]:
    sources = collect_sources(args.pool_jsonl, args.utrset_dir, args.pool_any_split)
    if not sources:
        raise SystemExit("no training sources; pass --pool-jsonl and/or --utrset-dir")
    rng = random.Random(SEED)
    if args.val_jsonl is not None:
        val_rows = load_val_jsonl(args.val_jsonl)
        held = {str(Path(image).resolve()) for image, _ in val_rows}
        if "utrset" in sources:
            sources["utrset"] = [row for row in sources["utrset"]
                                 if str(Path(row[0]).resolve()) not in held]
        val = build_validation(val_rows, args.imgW, index, img_h=args.img_h)
        log(f"validation from {args.val_jsonl}: {len(val)} lines; "
            f"no newspaper holdout; validation images removed from utrset training")
        sources = {name: rows for name, rows in sources.items() if rows}
    else:
        newspaper = list(sources.get("newspaper", []))
        rng.shuffle(newspaper)
        val = build_validation(newspaper[: args.val_lines], args.imgW, index, img_h=args.img_h)
        sources["newspaper"] = newspaper[args.val_lines:]
        log(f"validation lines={len(val)} (held out from newspaper)")
    for rows in sources.values():
        rng.shuffle(rows)
    sources = {name: rows for name, rows in sources.items() if rows}
    for name, rows in sources.items():
        log(f"{name}: {len(rows):,} train lines")
    return sources, val


# ---- model ------------------------------------------------------------------

def model_from_payload(payload: dict[str, Any], device: torch.device
                       ) -> tuple[nn.Module, list[str]]:
    """Build the recogniser from an owned_pretrain-format payload; charset must match."""
    charset = list(payload["charset"])
    if charset != build_charset():
        raise ValueError("checkpoint charset differs from build_charset()")
    backbone = payload.get("backbone", op.DEFAULT_BACKBONE)
    if backbone not in op.BACKBONES:
        raise ValueError(f"checkpoint backbone {backbone!r} is not one of {op.BACKBONES}")
    model = HrnetCtcRecogniser(len(charset), pretrained=False, backbone=backbone)
    model.load_state_dict(payload["model"])
    return model.to(device), charset


# ---- training ---------------------------------------------------------------

RESUME_KEYS = ("model", "charset", "step", "best", "best_step", "optimizer", "scheduler")


def save_resume(path: Path, model: nn.Module, charset: list[str], step: int, best: float,
                best_step: int, opt: torch.optim.Optimizer, sched: Any) -> None:
    """Write a resume payload atomically: <path>.tmp first, then os.replace onto path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {"model": state, "charset": charset, "step": step, "val_cer": best,
               "best": best, "best_step": best_step,
               "backbone": getattr(model, "backbone_name", op.DEFAULT_BACKBONE),
               "optimizer": opt.state_dict(), "scheduler": sched.state_dict()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def write_resume_files(out: Path, at: int, keep_steps: bool, model: nn.Module, charset: list[str],
                       best: float, best_step: int, opt: torch.optim.Optimizer, sched: Any
                       ) -> list[Path]:
    """Write <out>.last.pt; with keep_steps also <out>.step<at>.pt. Returns the paths written."""
    paths = [out.with_name(out.name + ".last.pt")]
    if keep_steps:
        paths.append(out.with_name(f"{out.name}.step{at}.pt"))
    for path in paths:
        save_resume(path, model, charset, at, best, best_step, opt, sched)
    return paths


def load_resume(path: Path) -> dict[str, Any]:
    """Load a save_resume payload; a checkpoint without optimizer/scheduler is refused."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} is not a resume checkpoint")
    missing = [key for key in RESUME_KEYS if key not in payload]
    if missing:
        raise SystemExit(f"{path} is not a resume checkpoint (missing {', '.join(missing)}); "
                         "--init takes an owned_pretrain checkpoint")
    return payload


def train(args: argparse.Namespace) -> None:
    device = op.resolve_device(args.device)
    use_amp = device.type == "cuda"
    if args.init is None and args.resume is None:
        raise SystemExit("--init <owned_pretrain checkpoint> is required unless --resume is given")
    if args.resume is not None:
        payload = load_resume(args.resume)
        if args.init is not None:  # charset check only: the weights come from --resume
            init_charset = torch.load(args.init, map_location="cpu", weights_only=True)["charset"]
            if list(init_charset) != build_charset():
                raise SystemExit("--init checkpoint charset differs from build_charset()")
    else:
        payload = torch.load(args.init, map_location="cpu", weights_only=True)
    try:
        model, charset = model_from_payload(payload, device)
    except ValueError as exc:
        if args.resume is None:
            raise
        raise SystemExit(f"--resume {args.resume}: {exc}") from None
    if args.backbone is not None and args.backbone != model.backbone_name:
        raise SystemExit(f"--backbone {args.backbone} differs from the --init checkpoint "
                         f"({model.backbone_name}); the architecture comes from --init")
    args.batch = op.resolve_batch(args.batch, model.backbone_name)
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    best, best_step, step = math.inf, -1, 0
    if args.resume is not None:
        best, best_step = float(payload["best"]), int(payload["best_step"])
        step = int(payload["step"])
        log(f"resumed step={step} best={best:.4f} from {args.resume}")
        if step >= args.steps:
            log(f"resumed step={step} already reaches --steps {args.steps}; nothing to do")
            return
    else:
        log(f"init={args.init} backbone={model.backbone_name} step={payload.get('step')} "
            f"device={device} steps={args.steps} batch={args.batch} lr={args.lr} "
            f"imgW={args.imgW} amp={use_amp}")

    if args.save_every > 0:
        suffix = " (keeping per-step files)" if args.keep_steps else ""
        log(f"checkpointing every {args.save_every} steps -> {args.out}.last.pt{suffix}")

    sources, val = prepare_data(args, index)
    mix = parse_mix(args.mix, sources)
    log("batch mix: " + ", ".join(f"{k}={v:.2f}" for k, v in mix.items()))

    model.train()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: op.lr_factor(s, args.steps))
    if args.resume is not None:
        opt.load_state_dict(payload["optimizer"])
        sched.load_state_dict(payload["scheduler"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mixer = BatchMixer(sources, mix, args.batch)
    rng = random.Random(SEED)
    stats: dict[str, int] = {"drawn": 0, "wide_fit": 0}
    out = args.out
    started = time.monotonic()
    last_eval = -1
    skipped = 0
    window: list[float] = []

    def evaluate(at: int) -> None:
        nonlocal best, best_step, last_eval
        last_eval = at
        cer = op.validate(model, val, charset, device, use_amp, args.batch)
        improved = cer < best
        if improved:
            best, best_step = cer, at
            op.save_checkpoint(out, model, charset, at, cer)
        log(f"val step={at} line_cer={cer:.4f} best={best:.4f}@{best_step}"
            f"{' saved' if improved else ''}")

    def save_resumable(at: int) -> None:
        write_resume_files(out, at, args.keep_steps, model, charset, best, best_step, opt, sched)
        log(f"saved resume step={at} best={best:.4f}")

    while step < args.steps:
        if args.max_hours > 0 and time.monotonic() - started > args.max_hours * 3600:
            log(f"max-hours {args.max_hours} reached at step {step}")
            break
        batch = [sample_for(sources, key, args.imgW, index, rng, stats, img_h=args.img_h)
                 for key in mixer.next_keys()]
        images, targets, lengths = op.collate(batch)
        images = images.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)   # [T, B, C]
        input_lengths = torch.full((log_probs.size(1),), log_probs.size(0),
                                   dtype=torch.long, device=device)
        loss = ctc(log_probs, targets.to(device), input_lengths, lengths.to(device))
        if not torch.isfinite(loss):
            skipped += 1
            if skipped > 200:
                raise RuntimeError("too many non-finite losses; stopping")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        window.append(loss.item())
        if step % 50 == 0:
            mean = sum(window) / len(window)
            window.clear()
            log(f"step={step} loss={mean:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                f"skipped={skipped}")
        if step % args.val_every == 0:
            evaluate(step)
        if args.save_every > 0 and step % args.save_every == 0:
            save_resumable(step)

    if last_eval != step:
        evaluate(step)
    log(f"done steps={step} best_val_line_cer={best:.4f}@{best_step} checkpoint={out}")


# ---- smoke ------------------------------------------------------------------

def run_smoke(img_w: int) -> None:
    started = time.perf_counter()
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    charset = build_charset()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    rng = np.random.default_rng(SEED)
    samples: list[Sample] = []
    for i in range(SMOKE_LINES):
        width = int(rng.integers(60, 181))
        pixels = rng.integers(0, 256, size=(40, width), dtype=np.uint8)
        image = Image.fromarray(pixels)
        sample = op.make_sample(image, SMOKE_TEXTS[i % len(SMOKE_TEXTS)], img_w, index)
        if sample is None or not sample.target:
            raise RuntimeError("smoke line rejected; raise --imgW")
        samples.append(sample)

    # Round-trip the load path through an in-memory payload in the pretrain format.
    seed_model = HrnetCtcRecogniser(len(charset), pretrained=False)
    payload = {"model": seed_model.state_dict(), "charset": charset, "step": 0, "val_cer": 1.0}
    model, charset = model_from_payload(payload, device)
    model.train()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    images, targets, lengths = op.collate(samples)
    log_probs = model(images).log_softmax(-1).transpose(0, 1)
    input_lengths = torch.full((log_probs.size(1),), log_probs.size(0), dtype=torch.long)
    loss = ctc(log_probs, targets, input_lengths, lengths)
    if not torch.isfinite(loss):
        raise RuntimeError(f"smoke loss is not finite: {loss.item()}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    cer = op.validate(model, samples, charset, device, use_amp=False, batch=SMOKE_LINES)
    if not (math.isfinite(cer) and cer >= 0):
        raise RuntimeError(f"smoke CER is not valid: {cer}")
    seconds = time.perf_counter() - started
    print(f"smoke loss={loss.item():.4f} cer={cer:.4f} steps=1 lines={len(samples)} "
          f"imgW={img_w} seconds={seconds:.2f}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    global SEED
    args = parse_args(argv)
    SEED = args.seed
    log(f"seed={SEED}")
    if args.smoke:
        run_smoke(args.imgW)
        return 0
    if args.steps < 1 or (args.batch is not None and args.batch < 1):
        raise SystemExit("--steps and --batch must be >= 1")
    if args.save_every < 0:
        raise SystemExit("--save-every must be >= 0")
    if args.imgW % 32:
        raise SystemExit("--imgW must be a multiple of 32 (HRNet downsampling)")
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
