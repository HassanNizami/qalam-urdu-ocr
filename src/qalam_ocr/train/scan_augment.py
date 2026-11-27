"""Deterministic scan-domain augmentation for line crops.

Clean renders are not the target domain: real newspaper lines carry skew, ink
bleed, blur, JPEG artefacts, paper shading and uneven crops. Training on clean
glyphs alone overfits to them, so synthetic lines are degraded on the fly.

Determinism matters for reproducibility: the same ``(seed)`` always produces the
same image, so a run can be replayed exactly and a dataset rebuilt byte for byte.
"""

from __future__ import annotations

import hashlib
import io
import random
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _rng_for(seed: int) -> random.Random:
    digest = hashlib.sha256(str(seed).encode()).hexdigest()[:16]
    return random.Random(int(digest, 16))


def _ink_box(image: Image.Image) -> tuple[int, int, int, int]:
    array = np.asarray(image.convert("L"))
    mask = array < 200
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return (0, 0, image.width, image.height)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def _paper_texture(image: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    small = rng.randint(4, 10)
    noise = np.array([[rng.uniform(-1, 1) for _ in range(small)] for _ in range(small)],
                     dtype=np.float32)
    field = Image.fromarray(((noise * 0.5 + 0.5) * 255).astype(np.uint8), mode="L")
    field = field.resize(image.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.2))
    base = np.asarray(image.convert("L"), dtype=np.float32)
    shading = (np.asarray(field, dtype=np.float32) - 128.0) / 128.0
    out = np.clip(base - shading * 255.0 * strength, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="L")


def _speckle(image: Image.Image, rng: random.Random, density: float) -> Image.Image:
    base = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    for _ in range(int(density * base.size)):
        y = rng.randrange(base.shape[0])
        x = rng.randrange(base.shape[1])
        base[y, x] = 0 if rng.random() < 0.6 else 255
    return Image.fromarray(base, mode="L")


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("L").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("L")


def scan_augment(image: Image.Image, seed: int) -> tuple[Image.Image, dict[str, Any]]:
    """Apply one random scan-like degradation; returns the image and its params."""
    rng = _rng_for(seed)
    out = image.convert("L")
    params: dict[str, Any] = {}

    if rng.random() < 0.45:
        out = out.filter(ImageFilter.MaxFilter(3))
        params["bleed"] = True
    elif rng.random() < 0.35:
        out = out.filter(ImageFilter.MinFilter(3))
        params["erode"] = True

    skew = rng.uniform(-3.0, 3.0)
    if abs(skew) > 0.05:
        out = out.rotate(skew, resample=Image.BICUBIC, fillcolor=255)
        params["skew_deg"] = round(skew, 2)

    sigma = rng.uniform(0.0, 1.5)
    if sigma > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(radius=sigma))
        params["blur_sigma"] = round(sigma, 2)

    if rng.random() < 0.7:
        strength = rng.uniform(0.02, 0.08)
        out = _paper_texture(out, rng, strength)
        params["texture"] = round(strength, 3)

    if rng.random() < 0.5:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.2))
        params["contrast"] = True
    if rng.random() < 0.4:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.9, 1.08))
        params["brightness"] = True

    if rng.random() < 0.25:
        density = rng.uniform(0.00005, 0.00035)
        out = _speckle(out, rng, density)
        params["speckle"] = round(density, 6)

    box = _ink_box(out)
    margin = rng.choice([2, 4, 6, 8, 10, 14, 18])
    out = out.crop((max(0, box[0] - margin), max(0, box[1] - margin),
                    min(out.width, box[2] + margin), min(out.height, box[3] + margin)))
    params["crop_margin"] = margin

    quality = rng.randint(30, 90)
    out = _jpeg(out, quality)
    params["jpeg_quality"] = quality
    return out.convert("RGB"), params
