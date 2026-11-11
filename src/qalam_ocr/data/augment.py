"""Scan and camera degradations for synthetic Urdu data.

Every transform is deterministic given an integer seed, so a dataset can be
rebuilt byte-for-byte and a manifest stays valid. The transforms mirror the
failures documented for real Urdu sources: low-DPI newspaper scans, JPEG
artifacts, ink bleed-through, uneven lighting and slight rotation.

Deliberately not included: elastic warps and heavy noise. Nastaliq dots (nuqtas)
are already the hardest feature at this resolution, and destroying them creates
data that is unreadable even to a human annotator.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

__all__ = [
    "DegradeSpec",
    "degrade",
    "random_degrade_spec",
    "jpeg_compress",
    "downsample",
    "add_blur",
    "add_noise",
    "rotate",
    "ink_bleed",
    "lighting_gradient",
]


@dataclass(frozen=True)
class DegradeSpec:
    """One concrete degradation recipe (all steps optional)."""

    downscale: float = 1.0            # 1.0 = unchanged; 0.5 = half resolution
    jpeg_quality: int | None = None
    blur_radius: float = 0.0
    noise_sigma: float = 0.0
    rotation: float = 0.0
    bleed: float = 0.0                # 0..0.25 show-through from the reverse side
    light_gradient: float = 0.0       # 0..0.4 uneven illumination
    contrast: float = 1.0

    @property
    def is_identity(self) -> bool:
        return (self.downscale == 1.0 and self.jpeg_quality is None
                and self.blur_radius == 0.0 and self.noise_sigma == 0.0
                and self.rotation == 0.0 and self.bleed == 0.0
                and self.light_gradient == 0.0 and self.contrast == 1.0)


def jpeg_compress(image: Image.Image, quality: int) -> Image.Image:
    """Round-trip through JPEG to introduce realistic ringing artifacts."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=int(quality), optimize=False)
    buffer.seek(0)
    return Image.open(buffer).convert(image.mode)


def downsample(image: Image.Image, factor: float) -> Image.Image:
    """Simulate a low-DPI capture: shrink, then let the decoder upscale later."""
    if factor >= 0.999:
        return image
    small = (max(1, int(image.width * factor)), max(1, int(image.height * factor)))
    return image.resize(small, Image.BILINEAR)


def add_blur(image: Image.Image, radius: float) -> Image.Image:
    return image if radius <= 0 else image.filter(ImageFilter.GaussianBlur(radius))


def add_noise(image: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    if sigma <= 0:
        return image
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    arr += rng.normal(0.0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def rotate(image: Image.Image, degrees: float) -> Image.Image:
    if abs(degrees) < 1e-6:
        return image
    return image.convert("RGB").rotate(degrees, resample=Image.BICUBIC,
                                       expand=True, fillcolor="white")


def ink_bleed(image: Image.Image, amount: float, rng: np.random.Generator) -> Image.Image:
    """Show-through from the reverse side: a faint mirrored ghost of the page."""
    if amount <= 0:
        return image
    base = image.convert("RGB")
    ghost = base.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(1.4))
    ghost = ImageEnhance.Brightness(ghost).enhance(0.55)
    shifted = Image.new("RGB", base.size, "white")
    dx = rng.integers(-6, 7)
    dy = rng.integers(-4, 5)
    shifted.paste(ghost, (int(dx), int(dy)))
    return Image.blend(base, shifted, alpha=float(min(0.25, amount)))


def lighting_gradient(image: Image.Image, strength: float) -> Image.Image:
    """Uneven illumination, as from a phone photo of a book page."""
    if strength <= 0:
        return image
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = arr.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    diagonal = (xx / max(1, width - 1)) * 0.6 + (yy / max(1, height - 1)) * 0.4
    ramp = 1.0 - strength * (0.35 + 0.65 * diagonal)
    arr *= ramp[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def degrade(image: Image.Image, spec: DegradeSpec, seed: int = 0) -> Image.Image:
    """Apply *spec* in a fixed, physical order: geometry, lighting, optics, codec."""
    if spec.is_identity:
        return image
    rng = np.random.default_rng(seed)
    out = image.convert("RGB")
    out = rotate(out, spec.rotation)
    out = downsample(out, spec.downscale)
    out = lighting_gradient(out, spec.light_gradient)
    out = ink_bleed(out, spec.bleed, rng)
    out = add_blur(out, spec.blur_radius)
    if spec.contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(spec.contrast)
    out = add_noise(out, spec.noise_sigma, rng)
    if spec.jpeg_quality is not None:
        out = jpeg_compress(out, spec.jpeg_quality)
    return out


def random_degrade_spec(rng: random.Random, severity: float = 1.0) -> DegradeSpec:
    """Sample a plausible degradation recipe.

    ``severity`` scales everything; use ~0.35 for "clean digital" replicates and
    1.0 for "1990s newspaper microfilm".
    """
    sev = max(0.0, min(1.5, severity))
    return DegradeSpec(
        downscale=round(1.0 - rng.uniform(0.0, 0.55) * sev, 3) if rng.random() < 0.7 else 1.0,
        jpeg_quality=rng.randint(28, 90) if rng.random() < 0.75 else None,
        blur_radius=round(rng.uniform(0.0, 1.1) * sev, 2) if rng.random() < 0.6 else 0.0,
        noise_sigma=round(rng.uniform(0.0, 7.0) * sev, 2) if rng.random() < 0.5 else 0.0,
        rotation=round(rng.uniform(-2.2, 2.2) * sev, 2) if rng.random() < 0.7 else 0.0,
        bleed=round(rng.uniform(0.0, 0.18) * sev, 3) if rng.random() < 0.35 else 0.0,
        light_gradient=round(rng.uniform(0.0, 0.35) * sev, 3) if rng.random() < 0.5 else 0.0,
        contrast=round(rng.uniform(0.82, 1.18), 3) if rng.random() < 0.4 else 1.0,
    )
