# %% [markdown]
# # Two-arm gate: does synthetic data make the line model transfer to newspapers?
#
# The question this answers, before any 9-hour run: does training on **renderer
# output with scan-like augmentation** produce a line recogniser that reads real
# newspaper lines better than training on the clean corpus alone?
#
# Arm A (`gold`): 11k clean gold line crops, as the current specialist was trained.
# Arm B (`mix`): 80 % synthetic (3 Nastaliq faces, 18/24/32 pt, online scan
#   augmentation) + 20 % gold, per batch.
#
# Both arms: same architecture, same seeds, same number of steps (1,375), then the
# same evaluation on held-out newspaper blocks - segment each block into lines,
# recognise each line, stitch, score macro CER against the human reference. Line
# CER alone would not be comparable to the benchmark, which is scored per block.
#
# Nothing here touches GPU-only APIs: the device is chosen once (xla -> cuda -> cpu)
# so the same file runs on TPU now and on a T4 after the quota refresh.

# %%
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORK = Path(os.environ.get("QALAM_WORK_ROOT", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
say_lines: list[str] = []


def say(message: str) -> None:
    print(message, flush=True)
    say_lines.append(str(message))
    (WORK / "line-gate.log").write_text("\n".join(say_lines), encoding="utf-8")


say("== start " + time.strftime("%H:%M:%SZ", time.gmtime()))
# Overridable so the whole path can be smoke-tested on CPU against a fake mount
INPUT = Path(os.environ.get("QALAM_INPUT_ROOT", "/kaggle/input"))


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
say(f"wheel: {wheel}")
if wheel:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf"], check=False)

_token = next(iter(find_all("hf_token.txt")), None)
if _token:
    os.environ["HF_TOKEN"] = _token.read_text(encoding="utf-8").strip()

import numpy as np  # noqa: E402
from qalam_ocr.bench.manifests import resolve_manifest_image  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer, VisionEncoderDecoderModel  # noqa: E402

CFG = {
    "image_h": 192,
    "image_w": 768,
    "batch": int(os.environ.get("QALAM_GATE_BATCH", "8")),
    "grad_accum": 2,
    "lr": 5e-5,
    "steps_per_arm": int(os.environ.get("QALAM_GATE_STEPS", "5500")),
    "warmup": int(os.environ.get("QALAM_GATE_WARMUP", "200")),
    "max_target_len": 96,
    "eval_blocks": int(os.environ.get("QALAM_GATE_BLOCKS", "400")),
    "synthetic_share": 0.8,
    "time_budget_min": float(os.environ.get("QALAM_GATE_BUDGET_MIN", "300")),
}
say("config: " + json.dumps(CFG))

# %%
# ---- device: xla if a TPU session, else cuda, else cpu ----------------
IS_XLA = False
try:
    import torch_xla.core.xla_model as xm  # noqa: E402

    device = xm.xla_device()
    IS_XLA = True
    say(f"device: {device} (XLA/TPU)")
except Exception:  # noqa: BLE001
    if torch.cuda.is_available():
        device = torch.device("cuda")
        say(f"device: {torch.cuda.get_device_name(0)} (CUDA)")
    else:
        device = torch.device("cpu")
        say("device: cpu")


def step_optimizer(optimizer) -> None:
    if IS_XLA:
        xm.optimizer_step(optimizer, barrier=True)
        xm.mark_step()
    else:
        optimizer.step()


# %%
# ---- data -------------------------------------------------------------
def collect_pairs(pattern_root: str | None = None):
    """Return (gold, synthetic) line pairs discovered on the mount."""
    gold, synthetic = [], []
    for labels_dir in find_all("labels"):
        root = labels_dir.parent
        for sroot in [root] + [p for p in root.iterdir()
                               if p.is_dir() and p.name != "labels"]:
            for split in ("train", "val"):
                split_dir = sroot / split
                if not split_dir.is_dir():
                    continue
                for image_path in (sorted(split_dir.glob("*.jpg"))
                                   + sorted(split_dir.glob("*.png"))):
                    label = labels_dir / f"{image_path.stem}.txt"
                    if not label.exists():
                        label = sroot / "labels" / f"{image_path.stem}.txt"
                    if label.exists():
                        text = label.read_text(encoding="utf-8-sig").strip()
                        if text:
                            gold.append((str(image_path), text, False))
    for manifest in find_all("images.jsonl"):
        if "scale-" not in str(manifest):
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            image = resolve_manifest_image(manifest, str(row.get("image", "")))
            if image is not None and row.get("reference"):
                synthetic.append((str(image), str(row["reference"]), True))
    return gold, synthetic


gold_pairs, synth_pairs = collect_pairs()
say(f"gold lines {len(gold_pairs)} | synthetic lines {len(synth_pairs)}")
if not gold_pairs:
    raise SystemExit("no gold line crops found on the mount")
if not synth_pairs:
    raise SystemExit("no synthetic manifests found (expected scale-*/images.jsonl)")


def build_arm(arm: str, seed: int = 42) -> list[tuple[str, str]]:
    """gold = clean corpus only; mix = 80 % synthetic + 20 % gold per batch."""
    import random as _random

    rng = _random.Random(seed)
    if arm == "gold":
        pairs = list(gold_pairs)
        rng.shuffle(pairs)
        return pairs
    share = CFG["synthetic_share"]
    n_steps = CFG["steps_per_arm"] * CFG["batch"] * CFG["grad_accum"]
    n_synth = int(n_steps * share)
    n_gold = n_steps - n_synth
    # Labels are truncated at max_target_len, so a render longer than that teaches
    # "image of a full line -> half a line". That mismatch produced repetition in
    # the mix arm (443% CER). Keep synthetic lines inside the truncation budget and
    # close to evaluation line lengths (median 46 characters).
    cap = int(os.environ.get("QALAM_SYNTH_MAX_CHARS", "64"))
    usable = [p for p in synth_pairs if len(p[1]) <= cap]
    say(f"[mix] synthetic lines within {cap} chars: {len(usable)}/{len(synth_pairs)}")
    if not usable:
        raise SystemExit("no synthetic line is short enough to fit the label budget")
    synth = [usable[rng.randrange(len(usable))] for _ in range(n_synth)]
    clean = [gold_pairs[rng.randrange(len(gold_pairs))] for _ in range(n_gold)]
    pairs = synth + clean
    rng.shuffle(pairs)
    return pairs


# %%
def make_model():
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    from transformers import AutoModelForCausalLM

    decoder = AutoModelForCausalLM.from_pretrained(
        "xlm-roberta-base", is_decoder=True, add_cross_attention=True)
    H, W = CFG["image_h"], CFG["image_w"]
    patch = model.encoder.config.patch_size
    patch = patch if isinstance(patch, (tuple, list)) else (patch, patch)
    old = model.encoder.config.image_size
    old_h = old if isinstance(old, int) else old[0]
    old_w = old if isinstance(old, int) else old[1]
    pos = model.encoder.embeddings.position_embeddings
    cls_tok, grid = pos[:, :1], pos[:, 1:]
    hidden = grid.shape[-1]
    grid = grid.reshape(1, old_h // patch[0], old_w // patch[1], hidden).permute(0, 3, 1, 2)
    new_h, new_w = H // patch[0], W // patch[1]
    grid = torch.nn.functional.interpolate(grid.float(), size=(new_h, new_w),
                                           mode="bicubic", align_corners=False)
    pos_new = torch.cat([cls_tok, grid.permute(0, 2, 3, 1).reshape(
        1, new_h * new_w, hidden)], dim=1).to(pos.dtype)
    model.encoder.embeddings.position_embeddings = torch.nn.Parameter(pos_new)
    model.encoder.config.image_size = [H, W]
    model.encoder.embeddings.patch_embeddings.image_size = (H, W)
    model.encoder.embeddings.image_size = (H, W)
    model.encoder.embeddings.patch_embeddings.num_patches = new_h * new_w
    out = VisionEncoderDecoderModel(encoder=model.encoder, decoder=decoder)
    out.config.decoder_start_token_id = tok.convert_tokens_to_ids("<s>")
    out.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
    out.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
    out.config.vocab_size = tok.vocab_size
    return out, tok


_H, _W = CFG["image_h"], CFG["image_w"]


def prepare(image: Image.Image) -> torch.Tensor:
    w, h = image.size
    new_w = max(1, min(_W, round(w * _H / h)))
    image = image.resize((new_w, _H), Image.BICUBIC)
    canvas = Image.new("RGB", (_W, _H), (255, 255, 255))
    canvas.paste(image, (_W - new_w, 0))
    array = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255.0
    return (array - 0.5) / 0.5


def batch_of(items, tok, pad_id, augment_synthetic: bool):  # noqa: C901
    from torch.nn.utils.rnn import pad_sequence

    from qalam_ocr.train.scan_augment import scan_augment

    pixels, labels = [], []
    for index, item in enumerate(items):
        image_path, text = item[0], item[1]
        is_synthetic = bool(item[2]) if len(item) > 2 else False
        ids = tok(text, truncation=True, max_length=CFG["max_target_len"] - 1,
                  padding=False, add_special_tokens=False)["input_ids"]
        ids = ids + [tok.convert_tokens_to_ids("</s>")]
        if len(ids) < 2:
            continue
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        # only rendered lines get scan degradation; gold crops are already real
        if augment_synthetic and is_synthetic:
            image, _ = scan_augment(image, seed=abs(hash((image_path, index))) % 100000)
        pixels.append(prepare(image))
        labels.append(ids)
    if not pixels:
        return None
    pix = torch.stack(pixels).to(device)
    labs = pad_sequence([torch.tensor(x) for x in labels], batch_first=True,
                        padding_value=pad_id).to(device)
    labs[labs == pad_id] = -100
    return pix, labs


# %%
def train_arm(arm: str, mid_eval_at: int = 0, mid_eval=None):
    pairs = build_arm(arm)
    say(f"[{arm}] {len(pairs)} training pairs")
    model, tok = make_model()
    model.to(device)
    pad_id = model.config.pad_token_id
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=CFG["lr"], weight_decay=0.01)
    total = CFG["steps_per_arm"]
    warm = max(1, CFG["warmup"])

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, total - warm)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model.train()
    losses: list[float] = []
    step, micro = 0, 0
    started = time.time()
    deadline = started + CFG["time_budget_min"] * 60
    augment = arm == "mix"      # only rendered lines get scan degradation
    try:
        for epoch in range(1000):
            for start in range(0, len(pairs) - CFG["batch"] + 1, CFG["batch"]):
                if step >= total or time.time() > deadline:
                    raise StopIteration
                prepared = batch_of(pairs[start:start + CFG["batch"]], tok, pad_id,
                                    augment)
                if prepared is None:
                    continue
                pix, labs = prepared
                decoder_in = torch.cat([
                    torch.full((labs.size(0), 1), model.config.decoder_start_token_id,
                               dtype=labs.dtype, device=device), labs[:, :-1]], dim=1)
                decoder_in = decoder_in.masked_fill(decoder_in == -100, pad_id)
                if device.type == "cuda" or IS_XLA:
                    context = torch.autocast("xla" if IS_XLA else "cuda",
                                             dtype=torch.bfloat16 if IS_XLA else torch.float16)
                else:
                    context = torch.autocast("cpu", enabled=False)
                with context:
                    logits = model(pixel_values=pix,
                                   decoder_input_ids=decoder_in).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits.transpose(1, 2), labs,
                        ignore_index=-100) / CFG["grad_accum"]
                loss.backward()
                micro += 1
                if micro % CFG["grad_accum"] == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    step_optimizer(optimizer)
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    losses.append(float(loss.detach().float()) * CFG["grad_accum"])
                    if step % 25 == 0:
                        recent = sum(losses[-25:]) / len(losses[-25:])
                        say(f"  [{arm}] step {step}/{total} loss {recent:.4f} "
                            f"lr {scheduler.get_last_lr()[0]:.2e} "
                            f"{(time.time()-started)/60:.1f}min")
                    if step % 500 == 0 and step < total:
                        model.save_pretrained(str(WORK / f"arm-{arm}-ckpt-{step:05d}"))
                        say(f"  [{arm}] checkpoint at {step}")
                    if mid_eval is not None and step == mid_eval_at:
                        say(f"  [{arm}] mid-run evaluation at step {step}")
                        mid_eval(step, model, tok)
    except StopIteration:
        pass
    except Exception:
        say(f"[{arm}] TRAINING FAILED:\n" + traceback.format_exc()[-2000:])
        raise
    model.save_pretrained(str(WORK / f"arm-{arm}"))
    tok.save_pretrained(str(WORK / f"arm-{arm}"))
    mean_loss = sum(losses[-25:]) / max(1, len(losses[-25:]))
    say(f"[{arm}] done: {step} steps, mean loss {mean_loss:.4f}")
    return model, tok, mean_loss


# %%
def evaluate_blocks(model, tok, blocks: Path, rows: list[dict]) -> dict:
    from qalam_ocr.bench.stitch import block_cer, segmentation_report
    from qalam_ocr.preprocess.layout_rtl import crop, detect_layout

    model.eval()
    cers, lens, reports = [], [], []
    started = time.time()
    for index, row in enumerate(rows, 1):
        image_path = blocks / row["image"]
        if not image_path.exists():
            continue
        with Image.open(image_path) as handle:
            page = handle.convert("RGB")
        layout = detect_layout(page)
        from qalam_ocr.preprocess.upscale import ensure_min_line_height

        pieces = []
        for region in layout.regions:
            if region.height <= 0 or region.width / region.height > 150:
                continue
            piece = crop(page, region, pad=4)
            piece, _ = ensure_min_line_height(piece, min_line_height=96, max_factor=6.0)
            pieces.append(piece)
        lines: list[str] = []
        if pieces:
            # one batched generate per block instead of one call per line: all line
            # crops share the same prepared shape, so this is 4-6x faster and the
            # evaluation, not training, was otherwise the wall-clock bottleneck.
            with torch.no_grad():
                batch = torch.stack([prepare(piece) for piece in pieces]).to(device)
                generated = model.generate(batch, max_length=CFG["max_target_len"],
                                           num_beams=1)
                for decoded in generated:      # nb: do not reuse `row`, it holds the dict
                    lines.append(tok.decode(decoded, skip_special_tokens=True).strip())
            if IS_XLA:
                xm.mark_step()
        score = block_cer(row["reference"], lines)
        cers.append(score["cer"])
        lens.append(score["len_ratio"])
        reports.append(segmentation_report(row["reference"], lines))
        if index % 25 == 0:
            say(f"  eval {index}/{len(rows)} {100*sum(cers)/len(cers):.2f}% CER "
                f"({(time.time()-started)/index:.1f}s/block)")
    n = max(1, len(cers))
    return {
        "blocks": len(cers),
        "per_block_cer": cers,
        "macro_cer": 100 * sum(cers) / n,
        "median_cer": 100 * sorted(cers)[len(cers) // 2] if cers else 0.0,
        "len_ratio": sum(lens) / n,
        "line_count_ratio": sum(r["line_count_ratio"] for r in reports) / n,
        "suspect_dropped": sum(1 for r in reports if r["suspect_dropped_content"]),
        "s_per_block": (time.time() - started) / n,
    }


# %%
def persist(name: str, payload: dict) -> None:
    """Save a small result off-box so a recycled VM does not lose it."""
    (WORK / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    token = os.environ.get("HF_TOKEN")
    if not token:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id="has-niz/qalam-urdu-ocr-linegate", private=True,
                        exist_ok=True, repo_type="model")
        api.upload_file(path_or_fileobj=str(WORK / name), path_in_repo=name,
                        repo_id="has-niz/qalam-urdu-ocr-linegate")
        say(f"persisted {name} to the Hub")
    except Exception as exc:  # noqa: BLE001
        say(f"persist failed (non-fatal): {type(exc).__name__}: {str(exc)[:120]}")


def restore(name: str) -> dict | None:
    """Fetch a previously persisted result, if one exists."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("has-niz/qalam-urdu-ocr-linegate", name, token=token)
        data = json.loads(Path(path).read_text())
        (WORK / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
        say(f"restored {name} from the Hub")
        return data
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    blocks = None
    refs = None
    for candidate in find_all("references.jsonl"):
        if "unb" in str(candidate).lower():
            refs = candidate
            blocks = candidate.parent
            break
    if refs is None:
        raise SystemExit("unb references not found on the mount")
    rows = [json.loads(l) for l in refs.read_text(encoding="utf-8").splitlines()
            if l.strip()][: CFG["eval_blocks"]]
    say(f"eval blocks: {len(rows)} from {blocks}")

    results: dict[str, dict] = {}
    def _arrive(step, model, tok):
        model.eval()
        results["mix_mid"] = evaluate_blocks(model, tok, blocks, rows)
        (WORK / "arm-mix-mid-metrics.json").write_text(
            json.dumps(results["mix_mid"], indent=2))
        say(f"[mix] mid-run CER at {step}: {results['mix_mid']['macro_cer']:.2f}%")
        model.train()

    def _cached_metrics(arm: str):
        path = WORK / f"arm-{arm}-metrics.json"
        if path.exists():
            say(f"[{arm}] reusing cached metrics")
            return json.loads(path.read_text())
        remote = restore(f"arm-{arm}-metrics.json")
        if remote is not None:
            return remote
        return None

    for arm in ("gold", "mix"):
        cached = _cached_metrics(arm)
        if cached is not None:
            results[arm] = cached
            if arm == "mix":
                mid = WORK / "arm-mix-mid-metrics.json"
                if mid.exists():
                    results["mix_mid"] = json.loads(mid.read_text())
            continue
        # an arm directory without metrics means training finished but evaluation
        # did not: reload the weights instead of burning another 20 minutes
        arm_dir = WORK / f"arm-{arm}"
        if arm_dir.is_dir():
            say(f"[{arm}] found a trained arm on disk; evaluating it instead of retraining")
            model = VisionEncoderDecoderModel.from_pretrained(str(arm_dir))
            tok = AutoTokenizer.from_pretrained(str(arm_dir))
            model.config.decoder_start_token_id = tok.convert_tokens_to_ids("<s>")
            model.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
            model.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
            model.to(device)
            metrics = evaluate_blocks(model, tok, blocks, rows)
            metrics["train_loss"] = None
            results[arm] = metrics
            persist(f"arm-{arm}-metrics.json", metrics)
            say(f"[{arm}] eval: macro CER {metrics['macro_cer']:.2f}% "
                f"median {metrics['median_cer']:.2f}% len {metrics['len_ratio']:.3f}")
            del model
            if IS_XLA:
                xm.mark_step()
            continue
        if arm == "mix":
            model, tok, mean_loss = train_arm(arm, mid_eval_at=1000, mid_eval=_arrive)
        else:
            model, tok, mean_loss = train_arm(arm)
        metrics = evaluate_blocks(model, tok, blocks, rows)
        metrics["train_loss"] = round(mean_loss, 4)
        results[arm] = metrics
        persist(f"arm-{arm}-metrics.json", metrics)
        say(f"[{arm}] eval: macro CER {metrics['macro_cer']:.2f}% "
            f"median {metrics['median_cer']:.2f}% len {metrics['len_ratio']:.3f} "
            f"lines {metrics['line_count_ratio']:.2f}")
        del model
        if IS_XLA:
            xm.mark_step()

    from qalam_ocr.metrics import paired_bootstrap

    gold = results["gold"]["macro_cer"]
    mix = results["mix"]["macro_cer"]
    delta = gold - mix          # positive = mix arm better
    gold_errors = results["gold"].get("per_block_cer", [])
    mix_errors = results["mix"].get("per_block_cer", [])
    comparison = None
    wins = 0
    if gold_errors and len(gold_errors) == len(mix_errors):
        # paired: same blocks, same order in both arms
        cmp = paired_bootstrap(mix_errors, gold_errors)
        comparison = {"diff_points": round(100 * cmp.diff, 2),
                      "ci_points": [round(100 * cmp.ci[0], 2), round(100 * cmp.ci[1], 2)],
                      "significant": bool(cmp.significant), "n": int(cmp.n)}
        wins = sum(1 for g, m in zip(gold_errors, mix_errors, strict=True) if m < g)
    win_rate = wins / max(1, len(gold_errors))
    improving = None
    if "mix_mid" in results and results["mix_mid"].get("blocks"):
        improving = results["mix"]["macro_cer"] < results["mix_mid"]["macro_cer"] - 0.5
    # seed noise is unmeasured, so anything under 2 points is treated as a tie
    passed = (delta >= 2.0 and comparison is not None
              and comparison["ci_points"][1] < 0 and win_rate >= 0.60)
    verdict = ("MIX_WINS" if passed else
               ("GOLD_WINS" if delta <= -2.0 else "INCONCLUSIVE"))
    summary = {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_block_cer"}
                        for k, v in results.items()},
               "paired": comparison, "win_rate": round(win_rate, 3),
               "still_improving": improving,
               "delta_cer_points": round(delta, 2),
               "criteria": {"gap_ge_2pt": delta >= 2.0,
                            "ci_excludes_zero": bool(comparison and comparison["ci_points"][1] < 0),
                            "win_rate_ge_60pct": win_rate >= 0.60},
               "verdict": verdict, "config": CFG}
    (WORK / "line-gate-report.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    say("")
    say(f"RESULT gold {gold:.2f}% vs mix {mix:.2f}% -> delta {delta:+.2f} points "
        f"(positive favours synthetic) -> {verdict}")
    say("LINE GATE COMPLETE")


if __name__ == "__main__":
    main()
