"""Resolve image paths recorded on a different machine.

Synthetic datasets are rendered locally and then published, so their manifests
carry absolute paths from the rendering host ("/home/x/.../scale-noto/18pt/a.png").
On Kaggle or Colab those paths do not exist, and a naive ``Path(recorded).exists()``
silently drops every row - the dataset looks empty rather than broken.

The tail after the ``scale-<font>`` component is stable across hosts, so it is
re-rooted at the manifest's own directory.
"""

from __future__ import annotations

from pathlib import Path


def resolve_manifest_image(manifest: Path, recorded: str) -> Path | None:
    """Return an existing image path for *recorded*, or ``None`` if unresolvable.

    Resolution order:
    1. the recorded absolute path, if it exists (same machine);
    2. the same path re-rooted at the manifest's directory, using the tail after
       the first ``scale-*`` component;
    3. the bare filename next to the manifest or one directory below it.
    """
    direct = Path(recorded)
    if direct.exists():
        return direct

    parts = direct.parts
    for index, part in enumerate(parts):
        if part.startswith("scale-"):
            candidate = manifest.parent.joinpath(*parts[index + 1:])
            if candidate.exists():
                return candidate
            break

    name = direct.name
    local = manifest.parent / name
    if local.exists():
        return local
    for child in sorted(p for p in manifest.parent.iterdir() if p.is_dir()):
        candidate = child / name
        if candidate.exists():
            return candidate
    return None
