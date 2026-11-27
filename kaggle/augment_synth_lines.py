# %% [markdown]
# # Scan-like augmentation for synthetic Urdu line renders
#
# Clean renders are not the domain we are scored on: real newspaper lines carry
# skew, ink bleed, blur, JPEG artefacts, paper texture, show-through and uneven
# crops. Training on clean glyphs alone overfits to them, so this turns each
# rendered line into several degraded variants.
#
# Deterministic: the variant of (uid, k) depends only on a hash of the two, so
# regenerating gives byte-identical output and a dataset can be rebuilt exactly.
#
# CPU only. Usage:
#   python kaggle/augment_synth_lines.py --manifest /home/hassan/.deepai-code/scratch/qalam-urdu-ocr/data/synth/scale-noto/images.jsonl \
#       --out-root /tmp/qalam-synth-aug --variants 6

# %%
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def seeded(uid: str, variant: int) -> random.Random:
    digest = hashlib.sha256(f"{uid}:{variant}".encode()).hexdigest()[:16]
    return random.Random(int(digest, 16))


def ink_box(image: Image.Image) -> tuple[int, int, int, int]:
    array = np.asarray(image.convert("L"))
    mask = array < 200
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return (0, 0, image.width, image.height)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def add_show_through(image: Image.Image, other: Image.Image, alpha: float) -> Image.Image:
    """Faint mirrored bleed of another line, as seen through thin newsprint."""
    ghost = other.convert("L").transpose(Image.FLIP_LEFT_RIGHT)
    ghost = ghost.resize(image.size, Image.BILINEAR)
    ghost = ghost.filter(ImageFilter.GaussianBlur(radius=2.0))
    base = np.asarray(image.convert("L"), dtype=np.float32)
    over = np.asarray(ghost, dtype=np.float32)
    mixed = np.clip(base * (1.0 - alpha) + over * alpha, 0, 255)
    return Image.fromarray(mixed.astype(np.uint8), mode="L")


def add_paper_texture(image: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    """Low-frequency shading so the background is not a flat 255."""
    small = rng.randint(4, 10)
    noise = np.array([[rng.uniform(-1, 1) for _ in range(small)] for _ in range(small)],
                     dtype=np.float32)
    field = Image.fromarray(((noise * 0.5 + 0.5) * 255).astype(np.uint8), mode="L")
    field = field.resize(image.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.2))
    base = np.asarray(image.convert("L"), dtype=np.float32)
    shading = (np.asarray(field, dtype=np.float32) - 128.0) / 128.0
    out = np.clip(base - shading * 255.0 * strength, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="L")


def add_speckle(image: Image.Image, rng: random.Random, density: float) -> Image.Image:
    base = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    count = int(density * base.size)
    for _ in range(count):
        y = rng.randrange(base.shape[0])
        x = rng.randrange(base.shape[1])
        base[y, x] = 0 if rng.random() < 0.6 else 255
    return Image.fromarray(base, mode="L")


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("L").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("L")


def augment(image: Image.Image, rng: random.Random,
            other: Image.Image | None) -> tuple[Image.Image, dict]:
    params: dict[str, float | int] = {}
    out = image.convert("L")

    # ink gain: photocopied newsprint thickens or thins strokes
    if rng.random() < 0.45:
        out = out.filter(ImageFilter.MaxFilter(3))
        params["bleed"] = 1
    elif rng.random() < 0.35:
        out = out.filter(ImageFilter.MinFilter(3))
        params["erode"] = 1

    skew = rng.uniform(-2.0, 2.0)
    if abs(skew) > 0.05:
        out = out.rotate(skew, resample=Image.BICUBIC, fillcolor=255)
        params["skew_deg"] = round(skew, 2)

    sigma = rng.uniform(0.0, 1.5)
    if sigma > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(radius=sigma))
        params["blur_sigma"] = round(sigma, 2)

    if other is not None and rng.random() < 0.35:
        alpha = rng.uniform(0.05, 0.12)
        out = add_show_through(out, other, alpha)
        params["show_through"] = round(alpha, 3)

    if rng.random() < 0.7:
        strength = rng.uniform(0.02, 0.08)
        out = add_paper_texture(out, rng, strength)
        params["texture"] = round(strength, 3)

    if rng.random() < 0.5:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.2))
        params["contrast"] = 1
    if rng.random() < 0.4:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.9, 1.08))
        params["brightness"] = 1

    if rng.random() < 0.25:
        density = rng.uniform(0.00005, 0.00035)
        out = add_speckle(out, rng, density)
        params["speckle"] = round(density, 6)

    # crop jitter: keep the ink, vary the margin, as a detector would
    box = ink_box(out)
    margin = rng.choice([2, 4, 6, 8, 10, 14, 18])
    left = max(0, box[0] - margin)
    top = max(0, box[1] - margin)
    right = min(out.width, box[2] + margin)
    bottom = min(out.height, box[3] + margin)
    out = out.crop((left, top, right, bottom))
    params["crop_margin"] = margin

    quality = rng.randint(30, 90)
    out = jpeg_roundtrip(out, quality)
    params["jpeg_quality"] = quality
    return out, params


# %%
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Augment synthetic Urdu line renders")
    parser.add_argument("--manifest", type=Path,
                        default=Path("/home/hassan/.deepai-code/scratch/qalam-urdu-ocr/data/synth/scale-noto/images.jsonl"))
    parser.add_argument("--out-root", type=Path, default=Path("/tmp/qalam-synth-aug"))
    parser.add_argument("--variants", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in
            args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out_root = args.out_root.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"manifest: {len(rows)} lines; {args.variants} variants each")

    manifest_rows: list[dict] = []
    skipped = 0
    for index, row in enumerate(rows):
        source = Path(row["image"])
        if not source.exists():
            skipped += 1
            continue
        with Image.open(source) as handle:
            base = handle.convert("L")
        # a different line from the set, used for show-through
        other_source = Path(rows[(index + 1) % len(rows)]["image"])
        other = None
        if other_source.exists():
            with Image.open(other_source) as handle:
                other = handle.convert("L").copy()

        for variant in range(args.variants):
            uid = f"{row['uid']}-a{variant}"
            target = out_root / f"{uid}.png"
            if target.exists() and not args.force:
                manifest_rows.append({**row, "uid": uid, "image": str(target),
                                      "variant": variant, "cached": True})
                continue
            rng = seeded(row["uid"], variant)
            image, params = augment(base, rng, other)
            image.save(target, format="PNG")
            manifest_rows.append({
                "uid": uid, "reference": row["reference"],
                "image": str(target), "size": row.get("size"),
                "variant": variant, "params": params,
            })
        if (index + 1) % 100 == 0:
            print(f"  {index + 1}/{len(rows)} lines", flush=True)

    manifest_out = out_root / "augmented.jsonl"
    with manifest_out.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    widths = []
    heights = []
    ink = []
    for row in manifest_rows[:400]:
        with Image.open(row["image"]) as handle:
            array = np.asarray(handle.convert("L"))
        widths.append(handle.width)
        heights.append(handle.height)
        ink.append(float((array < 200).mean()))
    print(f"wrote {len(manifest_rows)} images to {out_root}")
    print(f"skipped missing sources: {skipped}")
    if widths:
        print(f"width  median {int(np.median(widths))} range {min(widths)}-{max(widths)}")
        print(f"height median {int(np.median(heights))} range {min(heights)}-{max(heights)}")
        print(f"ink fraction median {np.median(ink):.3f} "
              f"p10 {np.percentile(ink, 10):.3f} p90 {np.percentile(ink, 90):.3f}")
    print(f"manifest: {manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
