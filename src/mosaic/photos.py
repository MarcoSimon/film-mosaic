"""The photo folder: the user's own photos as one more source of tiles.

Photos are read from one folder only, ``paths.photos_dir`` in the config, with
every subfolder below it. Links are not followed, neither to folders nor to
files: what is used is what was copied into that folder, nothing it points to.
The photos themselves are only ever read; ``prepare`` cuts tiles from them
directly, so there is no ``extract`` step and no copy in ``work/frames/``.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import imaging  # noqa: F401  (registers the HEIC opener)

SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
# EXIF orientations that turn the picture by 90 degrees: width and height swap.
_TURNED = {5, 6, 7, 8}


@dataclass(frozen=True)
class Photo:
    rel: str  # path below the photo folder, with "/"; what tiles.csv shows
    path: Path
    size: tuple[int, int]  # upright, after the EXIF orientation


def scan(folder: Path) -> list[tuple[str, Path]]:
    """Every photo file below ``folder``, sorted by relative path.

    Hidden files and folders (``.`` prefix, which includes macOS ``._`` files)
    and links are skipped.
    """
    if not folder.is_dir():
        return []
    found = []
    for root, dirs, files in os.walk(folder):  # followlinks=False: linked folders stay out
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            p = Path(root) / name
            if name.startswith(".") or p.suffix.lower() not in SUFFIXES or p.is_symlink():
                continue
            found.append((p.relative_to(folder).as_posix(), p))
    return sorted(found)


def fingerprint(files: list[tuple[str, Path]]) -> str:
    """Changes when a photo is added, removed, renamed or edited."""
    h = hashlib.sha256()
    for rel, path in files:
        st = path.stat()
        h.update(f"{rel}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def read_photos(files: list[tuple[str, Path]]) -> tuple[list[Photo], list[str]]:
    """The readable photos with their upright size, and the paths that could not be read.

    Only the file headers are read, so this stays fast for thousands of photos.
    """
    photos, bad = [], []
    for rel, path in files:
        try:
            with Image.open(path) as im:
                w, h = im.size
                if im.getexif().get(0x0112) in _TURNED:
                    w, h = h, w
        except Exception:  # noqa: BLE001  (any unreadable file is skipped, not fatal)
            bad.append(rel)
            continue
        photos.append(Photo(rel, path, (w, h)))
    return photos, bad
