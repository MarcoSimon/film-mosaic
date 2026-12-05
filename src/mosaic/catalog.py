"""``mosaic catalog``: the colours of every film in the folders of ``paths.catalog_dirs``.

Sampling a film is the slow part (a few seconds each) and does not depend on the
target, so it is done once and kept: every film is sampled through
``scout.sample_film``, the same frames, crop and filters ``scout`` and
``profile`` use, and its usable samples are stored in ``work/catalog/`` with
their colour features and mean Lab colour. A later run samples only what is new
or changed: a film whose size or mtime differs, a run that asks for more samples
than an entry holds, or settings that change the samples (grid, tile shape, crop
and filters). Each entry is written on its own and renamed into place, so an
interrupted run keeps what it has done.

The stored samples then answer both questions without opening a film again:
``profile``'s colour ranges per film, and with ``--match`` ``scout``'s gain over
the poorly covered cells of the project's target, through ``scout.compare``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from . import fileops
from .config import Config, Layout, slugify
from .index import mean_lab
from .profile import Profile, profile
from .scout import TILE_WIDTH, Sample, Scouting, sample_film

CATALOG_SAMPLES = 60
VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mkv", ".mov", ".avi", ".wmv", ".mpg", ".mpeg", ".ts", ".m2ts", ".webm",
}  # fmt: skip


@dataclass
class Entry:
    """One film of a catalog folder and its stored samples."""

    path: Path
    name: str  # the path below its catalog folder
    duration: float
    taken: int  # samples asked for when it was sampled
    times: np.ndarray  # (k,) seconds of the usable samples
    features: np.ndarray  # (k, grid*grid*3) as ``index`` computes them
    mean_lab: np.ndarray  # (k, 3)
    seconds: float  # how long the sampling took
    error: str | None = None
    in_library: bool = False


def videos(folder: Path) -> list[tuple[str, Path]]:
    """Every video file below ``folder``, sorted by relative path.

    Hidden files and folders (``.`` prefix, which includes macOS ``._`` files) are
    skipped, and linked folders are not followed.
    """
    found = []
    for root, dirs, files in os.walk(folder):  # followlinks=False
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            p = Path(root) / name
            if not name.startswith(".") and p.suffix.lower() in VIDEO_SUFFIXES:
                found.append((p.relative_to(folder).as_posix(), p))
    return sorted(found)


def settings(cfg: Config, layout: Layout) -> dict[str, Any]:
    """What shapes the samples: an entry taken with other settings is sampled again."""
    aspect = layout.tile_w_px / layout.tile_h_px
    return json.loads(
        json.dumps(
            {
                "grid": int(cfg["index"]["grid"]),
                "tile": [TILE_WIDTH, max(1, round(TILE_WIDTH / aspect))],
                "crop": cfg["prepare"]["crop"],
                "filters": cfg["prepare"]["filters"],
                "skip": [cfg["extract"].get(k) for k in ("skip_start_s", "skip_end_s")],
                "deinterlace": bool(cfg["extract"].get("deinterlace")),
            },
            sort_keys=True,
        )
    )


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def store_dir(cfg: Config, folder: Path) -> Path:
    """The entries of one catalog folder, apart from those of every other."""
    return cfg.work_dir / "catalog" / f"{slugify(folder.name)[:40]}-{_hash(str(folder))}"


def entry_file(store: Path, name: str) -> Path:
    """Named after the film, with a hash so two names that slugify alike stay apart."""
    return store / f"{slugify(Path(name).stem)[:60]}-{_hash(name)}.npz"


def read_entry(path: Path, folder: Path) -> tuple[dict[str, Any], Entry] | None:
    """An entry and its metadata, or None if it cannot be read (it is sampled again)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            entry = Entry(
                folder / meta["name"], meta["name"], float(meta["duration"]),
                int(meta["taken"]), z["times"], z["features"], z["mean_lab"],
                float(meta["seconds"]), meta.get("error"),
            )  # fmt: skip
    except (OSError, ValueError, KeyError):
        return None
    return meta, entry


def write_entry(path: Path, entry: Entry, stat: os.stat_result, sett: dict[str, Any]) -> None:
    meta = {
        "name": entry.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "settings": sett, "taken": entry.taken, "duration": entry.duration,
        "seconds": entry.seconds, "error": entry.error,
    }  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part.npz")
    np.savez(
        part, meta=np.array(json.dumps(meta)), times=entry.times,
        features=entry.features, mean_lab=entry.mean_lab,
    )  # fmt: skip
    fileops.replace(part, path)


def current(meta: dict[str, Any], stat: os.stat_result, sett: dict[str, Any], n: int) -> bool:
    """Whether a stored entry still stands for this file at these settings."""
    return (
        meta.get("size") == stat.st_size
        and meta.get("mtime_ns") == stat.st_mtime_ns
        and meta.get("settings") == sett
        and int(meta.get("taken", 0)) >= n
    )


def sample(cfg: Config, path: Path, name: str, layout: Layout, n: int) -> Entry:
    """Sample one film like ``scout`` and keep what the catalog needs of it."""
    t0 = time.monotonic()
    r = sample_film(cfg, path, layout, n, (None, None), False)
    usable = r.usable
    dim = 3 * int(cfg["index"]["grid"]) ** 2
    return Entry(
        path, name, r.duration, n,
        np.array([s.time for s in usable], dtype=np.float64),
        np.array([s.features for s in usable], dtype=np.float32).reshape(-1, dim),
        np.array([mean_lab(np.asarray(s.tile)) for s in usable], dtype=np.float32).reshape(-1, 3),
        time.monotonic() - t0, r.error,
    )  # fmt: skip


@dataclass
class Scan:
    entries: list[Entry]
    sampled: int = 0  # films sampled in this run
    missing: int = 0  # films not sampled yet, with update=False
    unreachable: list[Path] = field(default_factory=list)  # folders listed from the catalog


def scan(cfg: Config, n: int = CATALOG_SAMPLES, update: bool = True) -> Scan:
    """Every film of the catalog folders, sampled now where the catalog lacks it.

    A folder that cannot be reached (a drive not attached) is listed from what the
    catalog holds. Entries of films no longer in a reachable folder are deleted.
    With ``update=False`` nothing is sampled: films without an entry are left out
    and counted, and entries that are no longer current are used as they are.
    """
    layout = cfg.layout()
    sett = settings(cfg, layout)
    library = {s.path for s in cfg.sources() if not s.is_photos}
    out = Scan([])
    for folder in cfg.catalog_dirs:
        store = store_dir(cfg, folder)
        if not folder.is_dir():
            out.unreachable.append(folder)
            for f in sorted(store.glob("*.npz")) if store.is_dir() else []:
                got = None if f.name.endswith(".part.npz") else read_entry(f, folder)
                if got is not None:
                    out.entries.append(got[1])
            continue
        keep = set()
        for name, path in tqdm(videos(folder), desc=f"catalog {folder.name[:30]}", unit="film"):
            f = entry_file(store, name)
            keep.add(f.name)
            stat = path.stat()
            got = read_entry(f, folder) if f.exists() else None
            if got is not None and (not update or current(got[0], stat, sett, n)):
                out.entries.append(got[1])
                continue
            if not update:
                out.missing += 1
                continue
            entry = sample(cfg, path, name, layout, n)
            write_entry(f, entry, stat, sett)
            out.entries.append(entry)
            out.sampled += 1
        for f in store.glob("*.npz") if store.is_dir() else []:
            if f.name not in keep:
                f.unlink()
    for e in out.entries:
        e.in_library = e.path.resolve() in library
    return out


def to_profile(e: Entry) -> Profile:
    note = "in the library" if e.in_library else ""
    if e.error:
        return Profile(e.name, 0, estimate=True, note=note, error=e.error)
    return profile(e.name, e.mean_lab, estimate=True, note=note)


def to_scouting(e: Entry) -> Scouting:
    """The entry as ``scout`` would have sampled it, for ``scout.compare``."""
    samples = [Sample(float(t), None, "", f) for t, f in zip(e.times, e.features, strict=True)]
    r = Scouting(Path(e.name), e.duration, samples, e.seconds, error=e.error, taken=e.taken)
    if not e.error and not samples:
        r.error = "no usable samples"
    return r
