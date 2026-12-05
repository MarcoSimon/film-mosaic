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

The stored samples then answer two questions without opening a film again:
``profile``'s colour ranges per film, and ``candidates``: which films would make
cells of a target better than the mosaic fills them now (``--match``, and the
settings page on a click on a colour range).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm

from . import fileops
from .config import PHOTOS_SLUG, Config, Layout, slugify
from .index import mean_lab
from .matching import delta_e
from .profile import Profile, profile
from .scout import MIN_GAIN, TILE_WIDTH, bar_label, grab_frame, sample_film

CATALOG_SAMPLES = 60
# Tiles a film yields, to scale its samples to tiles while the library has no film.
DEFAULT_TILES_PER_FILM = 1000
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
    library_slug: str | None = None  # the source in config.yaml that names this file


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
    out = Scan([])
    for folder in cfg.catalog_dirs:
        store = store_dir(cfg, folder)
        if not folder.is_dir():
            out.unreachable.append(folder)
            out.entries += stored(cfg, folder)
            continue
        keep = set()
        for name, path in tqdm(
            videos(folder), desc=f"catalog {bar_label(folder.name)}", unit="film"
        ):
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
    _mark_library(cfg, out.entries)
    return out


def stored(cfg: Config, folder: Path) -> list[Entry]:
    """The entries the catalog holds for a folder, without looking at the folder."""
    store = store_dir(cfg, folder)
    out = []
    for f in sorted(store.glob("*.npz")) if store.is_dir() else []:
        got = None if f.name.endswith(".part.npz") else read_entry(f, folder)
        if got is not None:
            out.append(got[1])
    return out


def load(cfg: Config) -> list[Entry]:
    """Every entry of every catalog folder, read only: nothing sampled or deleted."""
    entries = [e for folder in cfg.catalog_dirs for e in stored(cfg, folder)]
    _mark_library(cfg, entries)
    return entries


def _mark_library(cfg: Config, entries: list[Entry]) -> None:
    library = {s.path: s.slug for s in cfg.sources() if not s.is_photos}
    for e in entries:
        e.library_slug = library.get(e.path.resolve())
        e.in_library = e.library_slug is not None


def to_profile(e: Entry) -> Profile:
    note = "in the library" if e.in_library else ""
    if e.error:
        return Profile(e.name, 0, estimate=True, note=note, error=e.error)
    return profile(e.name, e.mean_lab, estimate=True, note=note)


@dataclass
class Pool:
    """The samples of every usable entry in one array, for ``candidates``."""

    entries: list[Entry]  # films with usable samples of the current grid
    features: np.ndarray  # (n, grid*grid*3)
    film: np.ndarray  # (n,) position in ``entries``
    times: np.ndarray  # (n,) seconds into its film
    tree: cKDTree  # over each sample's mean colour, the raster's mean Lab
    other_grid: int = 0  # entries sampled for another index.grid: sample them again


def pool(entries: list[Entry], grid: int) -> Pool:
    dim = 3 * grid * grid
    films = [e for e in entries if not e.error and len(e.features)]
    usable = [e for e in films if e.features.shape[1] == dim]
    features = (
        np.concatenate([e.features for e in usable]).astype(np.float32)
        if usable
        else np.zeros((0, dim), np.float32)
    )
    film = np.repeat(np.arange(len(usable)), [len(e.features) for e in usable])
    times = np.concatenate([e.times for e in usable]) if usable else np.zeros(0)
    tree = cKDTree(features.reshape(-1, grid * grid, 3).mean(axis=1))
    return Pool(usable, features, film, times, tree, len(films) - len(usable))


@dataclass
class Candidate:
    entry: Entry
    value: int  # cells it would make better, at most what its matching samples yield
    cells: np.ndarray  # positions (in the cells given) of every cell a sample improves
    samples: int  # its samples that improve at least one cell
    before: float  # mean ΔE the mosaic places in ``cells`` now
    after: float  # mean ΔE of the film's best sample there
    # (seconds into the film, cells it improves) of each such sample, most cells first
    scenes: list[tuple[float, int]] = field(default_factory=list)


def candidates(
    p: Pool,
    cells: np.ndarray,
    current: np.ndarray,
    max_uses: int | None,
    tiles_per_film: float,
    chunk: int = 32,
) -> list[Candidate]:
    """The films whose samples beat what the mosaic places in these cells, best first.

    ``cells`` are target features (m, grid*grid*3), ``current`` the ΔE the mosaic
    has there now, after the repetition rules. A sample improves a cell when it is
    at least ``scout.MIN_GAIN`` better. A film's value is the number of cells its
    samples improve, but no more than its matching samples can fill: each stands
    for ``tiles_per_film / usable samples`` tiles, used at most ``max_uses`` times.

    ΔE is a mean of distances over the raster, so it is never below the distance
    of the raster means: a KD tree over those finds every sample that can be close
    enough, and ΔE is computed for those alone.
    """
    m = len(cells)
    radius = np.asarray(current, dtype=np.float64) - MIN_GAIN
    todo = np.nonzero(radius > 0)[0]
    if not len(p.entries) or not len(todo):
        return []
    means = cells.reshape(m, -1, 3).mean(axis=1)
    keys, dists, hits = [], [], []
    per_sample = np.zeros(len(p.film), dtype=np.int64)  # cells each sample improves
    for start in range(0, len(todo), chunk):
        idx = todo[start : start + chunk]
        near = p.tree.query_ball_point(means[idx], radius[idx])
        sizes = [len(n) for n in near]
        if not sum(sizes):
            continue
        ci = np.repeat(idx, sizes)
        si = np.concatenate([np.asarray(n, dtype=np.int64) for n in near if n])
        d = delta_e(cells[ci], p.features[si])
        keep = d <= radius[ci]
        ci, si, d = ci[keep], si[keep], d[keep]
        if not len(ci):
            continue
        hits.append(si)
        per_sample += np.bincount(si, minlength=len(p.film))  # a cell is in one chunk only
        # The best sample of each film for each cell: one row per (film, cell).
        key = p.film[si].astype(np.int64) * m + ci
        order = np.lexsort((d, key))
        key, d = key[order], d[order]
        first = np.r_[True, key[1:] != key[:-1]]
        keys.append(key[first])
        dists.append(d[first])
    if not keys:
        return []
    key, d = np.concatenate(keys), np.concatenate(dists)
    film, cell = key // m, key % m
    n = len(p.entries)
    improved = np.bincount(film, minlength=n)
    samples = np.bincount(p.film[np.unique(np.concatenate(hits))], minlength=n)
    before = np.bincount(film, weights=np.asarray(current)[cell], minlength=n)
    after = np.bincount(film, weights=d, minlength=n)
    out = []
    for f in np.nonzero(improved)[0]:
        e = p.entries[f]
        value = int(improved[f])
        if max_uses is not None:
            tiles = samples[f] * tiles_per_film / len(e.features)
            value = min(value, max(1, round(max_uses * tiles)))
        mine = np.nonzero((p.film == f) & (per_sample > 0))[0]
        mine = mine[np.argsort(-per_sample[mine], kind="stable")]
        out.append(
            Candidate(
                e,
                value,
                cell[film == f],
                int(samples[f]),
                float(before[f] / improved[f]),
                float(after[f] / improved[f]),
                [(float(p.times[i]), int(per_sample[i])) for i in mine],
            )  # fmt: skip
        )
    out.sort(key=lambda c: (-c.value, c.after - c.before, c.entry.name))
    return out


def suggest_name(name: str) -> str:
    """A source name for a catalog file: its stem without a trailing " HD" tag."""
    stem = Path(name).stem
    return re.sub(r"\s+HD$", "", stem, flags=re.IGNORECASE).strip() or stem


SCENE_WIDTH = 320  # px of a scene shown for a candidate
SCENE_PICTURES = 12  # pictures a candidate's scenes are filled up to with neighbours
NEIGHBOUR_STEP = 2.0  # s between a sample and the frames shown beside it
NEIGHBOURS_MOST = 2  # neighbours on each side of a sample, at most


def neighbours(
    times: list[float],
    duration: float,
    pictures: int = SCENE_PICTURES,
    step: float = NEIGHBOUR_STEP,
    most: int = NEIGHBOURS_MOST,
) -> list[list[float]]:
    """Frames beside each sample, so a film with few matching samples shows more.

    With 60 samples a film is seen once every minute or two, and most candidates
    match with one to three of them. The frames a few seconds before and after
    a sample are mostly the same shot, so they show what the film has there
    without sampling it again; they are not measured, only shown. As many per
    side as keep the total near ``pictures``: none once the samples fill it.
    A neighbour outside the film, or as close to another sample as half a
    step, is left out, so no frame is shown twice.
    """
    if not times:
        return []
    k = min(most, max(0, (pictures - len(times)) // (2 * len(times))))
    out = []
    for t in times:
        near = []
        for i in [*range(-k, 0), *range(1, k + 1)]:
            n = t + i * step
            if 0 <= n < duration and all(abs(n - s) >= step / 2 for s in times):
                near.append(n)
        out.append(near)
    return out


def scenes(e: Entry, times: list[float], width: int = SCENE_WIDTH) -> list[Image.Image | None]:
    """The frames at these times, read from the film again; None where none came.

    One ffmpeg seek each, a few at a time, as ``scout`` samples: the catalog
    keeps no pictures, so its folder must be reachable.
    """
    workers = min(8, os.cpu_count() or 1, max(1, len(times)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda t: grab_frame(e.path, t, False, width), times))


def tiles_per_film(slugs: list[str]) -> float:
    """Mean tiles of the library's films (the photos left out), to scale samples."""
    counts = [n for slug, n in Counter(slugs).items() if slug != PHOTOS_SLUG]
    return float(np.mean(counts)) if counts else float(DEFAULT_TILES_PER_FILM)


def report_candidates(found: list[Candidate], names: list[str], top: int) -> str:
    """One line per film, best first, and the colour ranges its cells belong to."""
    width = max((len(c.entry.name) for c in found), default=0) + 2
    lines = []
    for c in found:
        note = "   (in the library, switched off)" if c.entry.in_library else ""
        lines.append(
            f"{c.entry.name:<{width}}{c.value:>6,} cells better   ΔE {c.before:3.0f} → "
            f"{c.after:3.0f}   {c.samples} of {len(c.entry.features)} samples · "
            f"{_hours(c.entry.duration)}{note}"
        )
        ranges = Counter(names[i] for i in c.cells).most_common()
        shown = " · ".join(f"{n} {k}" for n, k in ranges[:top])
        lines.append(f"    {shown}{' · …' if len(ranges) > top else ''}")
    return "\n".join(lines)


def _hours(seconds: float) -> str:
    h, m = divmod(round(seconds / 60), 60)
    return f"{h}:{m:02d} h"
