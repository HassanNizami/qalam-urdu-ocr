"""Grayscale, binarization and skew correction.

Kept in its own module because the data pipeline (Phase 2) uses only this part:
isotropic, dependency-light primitives that also run on cropped training images.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

__all__ = ["to_gray", "otsu_threshold", "ink_mask", "estimate_skew_angle", "deskew",
           "trim_dark_border"]


def to_gray(image: Image.Image) -> np.ndarray:
    """Return an 8-bit luminance array of shape (H, W)."""
    if image.mode != "L":
        image = image.convert("L")
    return np.asarray(image, dtype=np.uint8)


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's threshold for an 8-bit luminance array (numpy only)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 127
    levels = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = float((levels * hist).sum())
    sum_bg = np.cumsum(levels * hist)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_bg = np.where(weight_bg > 0, sum_bg / weight_bg, 0.0)
        mean_fg = np.where(weight_fg > 0, (sum_total - sum_bg) / weight_fg, 0.0)
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    between = np.nan_to_num(between, nan=0.0, posinf=0.0, neginf=0.0)

    # A perfectly bimodal image makes the between-class variance constant across the
    # whole empty valley, so argmax would land on the first index and exclude ink
    # sitting exactly at the lower mode. Use the middle of the maximizing plateau.
    best = between.max()
    plateau = np.flatnonzero(between >= best - max(1e-9, abs(best) * 1e-12))
    return int(round(float(plateau.mean()))) if plateau.size else 127


def ink_mask(gray: np.ndarray, threshold: int | None = None) -> np.ndarray:
    """Boolean array where True means "ink" (dark pixels on a light page)."""
    if threshold is None:
        threshold = otsu_threshold(gray)
    return gray < threshold


def _profile_score(ink: np.ndarray) -> float:
    """Variance of the horizontal projection profile.

    Levelled text produces sharp rows separated by clean gaps, so the row-sum
    profile has high variance. A tilted page smears ink across rows and flattens
    it, which makes this a cheap, orientation-sensitive objective.
    """
    rows = ink.sum(axis=1).astype(np.float64)
    if rows.size == 0:
        return 0.0
    return float(rows.var())


def estimate_skew_angle(
    image: Image.Image,
    max_angle: float = 6.0,
    coarse_step: float = 0.5,
    fine_step: float = 0.1,
    max_dim: int = 900,
) -> float:
    """Estimate the rotation (degrees) that levels the page.

    Returns the angle to *apply*: ``image.rotate(returned_angle)`` straightens it.
    Positive is counter-clockwise, matching :meth:`PIL.Image.Image.rotate`.
    Angles smaller than ``fine_step`` are reported as 0 to avoid pointless
    resampling of already-level scans.
    """
    gray = to_gray(image)
    mask = ink_mask(gray).astype(np.uint8) * 255
    probe = Image.fromarray(mask, mode="L")

    # Skew is a global property; downscale to keep the search cheap.
    if max(probe.size) > max_dim:
        scale = max_dim / max(probe.size)
        probe = probe.resize(
            (max(1, int(probe.width * scale)), max(1, int(probe.height * scale))),
            Image.BILINEAR,
        )

    def score(angle: float) -> float:
        rotated = probe.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)
        return _profile_score(np.asarray(rotated) > 127)

    def pick(candidates: list[float]) -> float:
        scored = [(score(a), a) for a in candidates]
        best_score = max(s for s, _ in scored)
        # Near-ties are common on synthetic or very regular pages; prefer the
        # smallest rotation so a level scan stays untouched instead of being
        # resampled for a fraction of a degree of noise.
        tolerance = best_score * 0.999
        tied = [a for s, a in scored if s >= tolerance]
        return min(tied, key=abs)

    coarse = [round(float(a), 2) for a in np.arange(-max_angle, max_angle + 1e-9, coarse_step)]
    best_coarse = pick(coarse)
    fine = [round(float(a), 2)
            for a in np.arange(best_coarse - coarse_step, best_coarse + coarse_step + 1e-9, fine_step)]
    best = pick(fine)
    return 0.0 if abs(best) < fine_step else float(best)


def deskew(image: Image.Image, max_angle: float = 6.0) -> tuple[Image.Image, float]:
    """Return ``(deskewed_image, applied_angle_degrees)``."""
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if angle == 0.0:
        return image, 0.0
    mode = image.mode if image.mode in {"L", "RGB", "RGBA"} else "RGB"
    fixed = image.convert(mode).rotate(
        angle, resample=Image.BICUBIC, expand=True, fillcolor="white")
    return fixed, angle


def trim_dark_border(
    image: Image.Image,
    threshold: int = 55,
    min_fraction: float = 0.01,
    margin: int = 4,
) -> Image.Image:
    """Crop the black surround from a photographed clipping.

    Qaari pages are camera captures: a beige clipping on a black background. The
    black surround becomes one huge ink component, so the column profile sees a
    single full-width column and line segmentation returns nothing. The paper is
    the largest bright region; crop to its bounding box before deskewing. A
    normal white scan has bright pixels everywhere and is returned unchanged.
    """
    gray = to_gray(image)
    bright = gray > threshold
    height, width = bright.shape
    if height == 0 or width == 0 or bright.mean() < 0.2:
        return image
    row_floor = max(3, int(min_fraction * width))
    col_floor = max(3, int(min_fraction * height))
    rows = np.flatnonzero(bright.sum(axis=1) >= row_floor)
    cols = np.flatnonzero(bright.sum(axis=0) >= col_floor)
    if rows.size == 0 or cols.size == 0:
        return image
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    if (x1 - x0) * (y1 - y0) >= 0.98 * width * height:
        return image
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(width, x1 + margin)
    y1 = min(height, y1 + margin)
    return image.crop((x0, y0, x1, y1))
