"""Resolution handling: upscale crops that are too small for the vision encoder."""

from __future__ import annotations

from PIL import Image

from .deskew import deskew

__all__ = ["ensure_min_line_height", "prepare_direct"]


def ensure_min_line_height(
    image: Image.Image,
    min_line_height: int = 28,
    max_factor: float = 4.0,
) -> tuple[Image.Image, float]:
    """Upscale a crop so its text height is at least *min_line_height* pixels.

    Used as a proxy for "this text is below the encoder's useful resolution".
    Only upscales (never shrinks) and caps at *max_factor* to avoid turning a
    blurry 60 px line into a 1 MB blurry 240 px line.
    """
    if image.height <= 0 or image.width <= 0:
        return image, 1.0
    factor = min(max_factor, max(1.0, min_line_height / image.height))
    if factor <= 1.05:
        return image, 1.0
    size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
    return image.resize(size, Image.LANCZOS), factor


# Skew estimation needs many text rows to be meaningful. A single line crop is
# only ~32-64 px tall, so the projection-profile objective has almost no signal
# and can return spurious 1-3 degree rotations that visibly damage the line.
DESKEW_MIN_HEIGHT = 64
DESKEW_MAX_ASPECT = 8.0


def should_deskew(image: Image.Image) -> bool:
    """True when the image looks like a page/region worth skew-correcting.

    Line-like crops (short and/or very wide strips) return False: estimating
    skew on one text line is unreliable and rotating the crop destroys the
    horizontal baseline the recogniser was trained on.
    """
    height = image.height
    if height < DESKEW_MIN_HEIGHT:
        return False
    return image.width / max(1, height) <= DESKEW_MAX_ASPECT


def prepare_direct(
    image: Image.Image,
    do_deskew: bool = True,
    min_line_height: int = 24,
) -> tuple[Image.Image, dict[str, object]]:
    """Light preparation for a single line, paragraph or screenshot.

    Returns ``(image, metadata)`` where metadata records what was applied, so an
    OCR response can explain its own preprocessing. Deskew is applied only to
    page-like images (see :func:`should_deskew`); line crops are never rotated.
    """
    meta: dict[str, object] = {"deskew_angle": 0.0, "upscale_factor": 1.0}
    out = image
    if out.mode not in {"RGB", "L"}:
        out = out.convert("RGB")
    if do_deskew and should_deskew(out):
        out, angle = deskew(out)
        meta["deskew_angle"] = angle
    if out.height < min_line_height:
        out, factor = ensure_min_line_height(out, min_line_height=min_line_height)
        meta["upscale_factor"] = factor
    return out, meta
