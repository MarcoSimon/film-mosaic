"""``mosaic ui``: a local web page to tune the matching and filter settings.

A deliberately small stack: the standard library's HTTP server, one static HTML
page with plain JavaScript, and a JSON API. The index, the target and the tile
thumbnails stay in memory, so a change of a setting re-runs only ``assign`` and
the preview, which takes about a second for the full grid.

The server binds to 127.0.0.1 only. Because it can write ``config.yaml``, it also
refuses requests whose ``Host`` is not the loopback address (DNS rebinding) and
POSTs that are not ``application/json`` (a cross-site form or ``text/plain``
fetch cannot send that without a CORS preflight, which is never answered).

**Save and apply** runs ``prepare`` + ``index`` (when the saved change needs
them) and ``render`` as subprocesses through ``jobs.JobRunner``. While
``prepare`` or ``index`` runs, the tiles on disk and the index in memory do not
match, so everything that reads tiles answers 409 until the session has reloaded.

The page works on one **project** at a time (``config.Config.load``): switching
loads its values and matches again, but keeps the library, which every project
shares. A save writes a project's values into its file and the library's (the
filters) into config.yaml.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import re
import shutil
import sys
import threading
import time
import webbrowser
import zipfile
from collections import Counter
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image
from send2trash import send2trash
from yaml import YAMLError

from . import catalog, coverage, fileops, version
from . import photos as photo_folder
from .config import (
    DEFAULTS,
    PHOTOS_SLUG,
    Config,
    Layout,
    Source,
    TargetCrop,
    add_sources,
    compute_layout,
    edit_films_off,
    list_projects,
    project_path,
    project_slug,
    remove_sources,
    save_films_off,
    save_project_choice,
    save_settings,
    save_target_crops,
    slugify,
)
from .extract import timecode
from .imaging import lab_to_rgb
from .index import TileIndex, index_path, load_index
from .jobs import JobBusy, JobRunner
from .matching import Assignment, Target, assign, load_target
from .prepare import (
    META_JSON,
    TILES_CSV,
    UPSCALE_TOLERANCE,
    max_tile_size,
    read_tiles,
    reject_reasons,
    row_metrics,
    tile_file,
    upscale_factor,
)
from .preview import Thumbnails, render_preview, thumb_size

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
SAMPLES_PER_REASON = 8
MAX_BODY = 64 * 1024
CANDIDATES_SHOWN = 15  # films listed for a colour range, best first
ADD_AT_ONCE = 10  # catalog films one job adds to the library
FILM_MB = 200  # disk a film takes as frames and tiles, about: what the page warns of
SCENES_SHOWN = 12  # pictures of a candidate's scenes, those improving the most cells first
MAX_UPLOAD = 200 * 1024 * 1024
MAX_UPLOAD_PIXELS = 400_000_000  # Pillow's own bomb check is off (imaging.py)
# Upload content types and the suffix a saved target gets; Pillow's format must match.
UPLOAD_TYPES = {
    "image/jpeg": ("JPEG", ".jpg"),
    "image/png": ("PNG", ".png"),
    "image/tiff": ("TIFF", ".tif"),
    "image/webp": ("WEBP", ".webp"),
}
TARGET_THUMB_WIDTH = 320
# The page offers these print resolutions; the server accepts any value in range,
# so a config.yaml with another one still loads and saves unchanged.
DPI_CHOICES = [72, 100, 150, 300]
MIN_DPI, MAX_DPI = 25, 600
MAX_CELLS = 50_000  # a preview and a match within seconds; the real wall has ~5000

# The settings the page can change: name -> (config key, parser).
RENDER_KEYS = {
    "max_uses_per_tile": "render.max_uses_per_tile",
    "min_distance_cells": "render.min_distance_cells",
    "same_shot_s": "render.same_shot_s",
    "candidates": "render.candidates",
    "tint": "render.tint",
    "seed": "render.seed",
    "target": "render.target",
}
FILTER_KEYS = {
    "min_mean_luma": "prepare.filters.min_mean_luma",
    "max_mean_luma": "prepare.filters.max_mean_luma",
    "max_dark_fraction": "prepare.filters.max_dark_fraction",
    "min_luma_std": "prepare.filters.min_luma_std",
    "min_sharpness": "prepare.filters.min_sharpness",
    "dedupe_enabled": "prepare.dedupe.enabled",
    "dedupe_max_distance": "prepare.dedupe.max_distance",
}


class Conflict(Exception):
    """A request that cannot be served right now (HTTP 409)."""


def _int(v: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v):
        raise ValueError(f"{name} must be a whole number")
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return int(v)


def _float(v: Any, lo: float, hi: float, name: str) -> int | float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return v  # an int stays an int, so config.yaml gets "23", not "23.0"


def _bool(v: Any, name: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name} must be true or false")
    return v


def _jpeg(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _hex(rgb: np.ndarray) -> str:
    return "#" + "".join(f"{int(v):02x}" for v in rgb)


class Session:
    """Everything the page works on, loaded once and shared by all requests."""

    def __init__(self, config_path: Path, preview_width: int = 2400, heatmap_width: int = 1200):
        self.config_path = config_path.resolve()
        self.preview_width = preview_width
        self.heatmap_width = heatmap_width
        self.lock = threading.Lock()
        self.images: dict[str, bytes] = {}
        self.build = version.current()  # the code this server runs, read once
        self.version = 0
        self._target_thumbs: dict[tuple[str, float], bytes] = {}
        self._load()
        # Pipeline steps started by Save and apply, and what they left behind:
        # ``broken`` says why the tiles on disk no longer match the loaded index.
        self.jobs = JobRunner(self.config_path, self._after_step)
        self.jobs.project = self.cfg.project
        self._apply_lock = threading.Lock()
        # One catalog search at a time: a second is refused, never queued.
        self._catalog_lock = threading.Lock()
        self._catalog: tuple[tuple[Any, ...], catalog.Pool] | None = None
        # Films a running job adds: source names, and per project the films_off names
        # written for them, to take back if the job does not get them into the index.
        self._adding: tuple[list[str], dict[Path, list[str]]] | None = None
        self.broken: str | None = None
        self.generation = 0  # counts reloads, so the page knows to refresh
        # Counts loads of the project's values from outside the page (another
        # project named in config.yaml, its file edited), so the page takes them.
        self.project_generation = 0
        self._index_stamp = self.index_stamp()
        # The library and the project on disk as the session last saw them, to
        # notice what the command line or an editor changes behind its back (``refresh``).
        self._seen = self._stamp()

    def _load(self) -> None:
        """Config, index and tiles.csv from disk, with empty caches."""
        self.cfg = Config.load(self.config_path)
        self.cfg.target_crops  # noqa: B018 - a broken entry stops here, with its reason
        # The active project's layout. Another project, or another size tried on the
        # page, may need tiles of another pixel size: matching and the preview only
        # need the tiles' colours and aspect, so that works live; only the full
        # render needs tiles at the new pixel size (``describe``'s needs_prepare).
        self.layout = self.cfg.layout()
        # Every source, switched-off films and prepared photos included: the page
        # switches them on and off live, by matching on a subset of this index.
        self.index = load_index(self.cfg, None, self.cfg.sources())
        self.photos_loaded = PHOTOS_SLUG in set(self.index.slugs)
        self._subsets: dict[tuple[frozenset[str], bool], tuple[TileIndex, np.ndarray]] = {}
        self._thumbs: dict[tuple[int, int], Thumbnails] = {}
        self._targets: dict[tuple[tuple[str, int], Layout, TargetCrop], Target] = {}
        self._last: tuple[tuple, Assignment] | None = None
        # tiles.csv of every prepared film: rows, their metrics, and the tiles folder
        self.films: dict[str, tuple[list[dict[str, str]], list[dict[str, Any]], Path]] = {}
        # Picture area (black bars cropped) of every prepared film: what limits the dpi.
        self.pictures: dict[str, tuple[str, list[int]]] = {}
        # The sources the library was loaded with; the photo switch changes them.
        self.sources = tuple(src.slug for src in self.cfg.sources())
        for src in self.cfg.sources():
            if (self.cfg.tiles_dir(src.slug) / TILES_CSV).exists():
                rows, meta = read_tiles(self.cfg, src.slug)
                if meta.get("crop"):
                    typical = f" ({meta['picture']})" if meta.get("picture") else ""
                    self.pictures[src.slug] = (src.name + typical, meta["crop"])
                self.films[src.slug] = (
                    rows,
                    [row_metrics(r) for r in rows],
                    self.cfg.tiles_dir(src.slug),
                )

    def reload(self) -> None:
        """Load the library again after ``prepare``/``index`` changed it."""
        with self.lock:
            try:
                self._load()
            # SystemExit is load_index's way to say what is wrong; the others are an
            # index file that is damaged, e.g. by a disk that ran full.
            except (SystemExit, OSError, ValueError, zipfile.BadZipFile) as exc:
                self.broken = f"the library could not be loaded: {exc}"
                raise RuntimeError(self.broken) from exc
            self.broken = None
            self.generation += 1
            self._index_stamp = self.index_stamp()
            self.jobs.project = self.cfg.project
            self._seen = self._stamp()

    def _load_project(self, cfg: Config) -> None:
        """Take another project's values (or the same one's, changed); the library stays."""
        cfg.target_crops  # noqa: B018 - a broken entry stops here, with its reason
        with self.lock:
            self.cfg = cfg
            self.layout = cfg.layout()
            self._last = None
            self.jobs.project = cfg.project

    def _project_stamp(self, cfg: Config) -> tuple[str | None, int]:
        path = cfg.project_path
        return cfg.project, path.stat().st_mtime_ns if path.exists() else 0

    def _stamp(self, cfg: Config | None = None) -> tuple[Any, ...]:
        """What ``refresh`` compares: the library's sources and index files, and the
        project config.yaml names with its file's time."""
        cfg = cfg or self.cfg
        return (
            tuple(src.slug for src in cfg.sources()),
            self.index_stamp(cfg),
            self._project_stamp(cfg),
        )

    def index_stamp(self, cfg: Config | None = None) -> tuple[tuple[str, int], ...]:
        """The modification times of the index files, to tell whether ``index`` wrote any."""
        cfg = cfg or self.cfg
        stamps = []
        for src in cfg.sources():
            p = index_path(cfg, src.slug)
            stamps.append((src.slug, p.stat().st_mtime_ns if p.exists() else 0))
        return tuple(stamps)

    def disk_stamp(self) -> tuple[Any, ...] | None:
        """``_stamp`` of the config on disk now.

        None while it cannot be read, e.g. an editor halfway through saving it.
        """
        try:
            return self._stamp(Config.load(self.config_path))
        except (OSError, YAMLError, SystemExit):
            return None

    def refresh(self) -> bool:
        """Load what changed outside the page; whether anything did.

        A new film goes through ``mosaic extract``, ``prepare`` and ``index`` on the
        command line, which the page's jobs never see. Its new source in config.yaml
        or the index file ``index`` writes tells the session to reload the library.
        A project file edited by hand, or another project named in config.yaml,
        only loads the project's values. Skipped while a job runs: ``_after_step``
        keeps up with those.
        """
        if not self._apply_lock.acquire(blocking=False):
            return False  # a job is being started
        try:
            if self.jobs.running:
                return False
            stamp = self.disk_stamp()
            if stamp is None or stamp == self._seen:
                return False
            library = stamp[:2] != self._seen[:2]
            self._seen = stamp  # a library that does not load is not tried again
            if library:
                with contextlib.suppress(RuntimeError):  # ``broken`` says why; the page shows it
                    self.reload()
            else:
                with contextlib.suppress(OSError, YAMLError, SystemExit):
                    self._load_project(Config.load(self.config_path))
                    self.project_generation += 1
            return True
        finally:
            self._apply_lock.release()

    # ----------------------------------------------------------------- projects

    def projects(self) -> list[str]:
        return list_projects(self.cfg.base_dir)

    def _known_project(self, name: Any) -> str:
        if not isinstance(name, str) or name not in self.projects():
            raise ValueError(f"unknown project {name!r}")
        return name

    def _new_name(self, name: Any) -> str:
        slug = project_slug(name) if isinstance(name, str) else ""
        if not slug:
            raise ValueError("give the project a name with letters or digits")
        if slug in self.projects():
            raise ValueError(f"there is a project named {slug} already")
        return slug

    def _idle(self, what: str) -> None:
        if self.jobs.running:
            raise Conflict(f"a job is running: {what} once it has finished or been cancelled")

    def _activate(self, slug: str) -> None:
        """Make a project the page's and config.yaml's; refused if its file is broken."""
        try:
            cfg = Config.load(self.config_path, slug)
            cfg.target_crops  # noqa: B018
        except SystemExit as exc:
            raise ValueError(f"project {slug} cannot be read: {exc}") from exc
        save_project_choice(self.config_path, slug)
        cfg.active = slug
        self._load_project(cfg)
        self._seen = self.disk_stamp() or self._seen

    def switch_project(self, body: dict[str, Any]) -> dict[str, Any]:
        """Work on another project: its values, matched again; the library stays loaded."""
        name = self._known_project(body.get("name"))
        with self._apply_lock:
            self._idle("switch projects")
            self._activate(name)
        return self.state()

    def new_project(self, body: dict[str, Any]) -> dict[str, Any]:
        """Save as: a new project with the page's values, which becomes the active one.

        It starts as a copy of the active project's file as last saved, so the
        values the page does not show (strips, proof, ...) come along; then the
        page's values (``values``, a save request) are written into it. The old
        project stays as it was saved.
        """
        slug = self._new_name(body.get("name"))
        values = body.get("values")
        with self._apply_lock:
            self._idle("create a project")
            parsed = self._parse_save(values) if values is not None else None
            path = project_path(self.cfg.base_dir, slug)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as fh:  # never over a file that appeared meanwhile
                fh.write(self.cfg.project_path.read_bytes())
            self._activate(slug)
            if parsed is not None:
                self._write_save(parsed)
        return self.state()

    def rename_project(self, body: dict[str, Any]) -> dict[str, Any]:
        """Rename a project's file, and its output folder when the new name is free."""
        old = self._known_project(body.get("name"))
        new = self._new_name(body.get("new_name"))
        with self._apply_lock:
            self._idle("rename a project")
            src, dst = project_path(self.cfg.base_dir, old), project_path(self.cfg.base_dir, new)
            fileops.move_new(src, dst)  # fails rather than replace a file that appeared meanwhile
            root = self.cfg.output_root
            if (root / old).is_dir() and not (root / new).exists():
                (root / old).rename(root / new)
            if old == self.cfg.project:
                self._activate(new)
        return self.state()

    def delete_project(self, body: dict[str, Any]) -> dict[str, Any]:
        """Move a project's file to the system trash; its output folder stays.

        The last project is refused: config.yaml must name one. Deleting the active
        project makes the first of the others active.
        """
        name = self._known_project(body.get("name"))
        with self._apply_lock:
            self._idle("delete a project")
            names = self.projects()
            if len(names) < 2:
                raise ValueError("the last project cannot be deleted")
            send2trash(project_path(self.cfg.base_dir, name))
            if name == self.cfg.project:
                self._activate(next(n for n in names if n != name))
        return self.state()

    # ------------------------------------------------------------------ targets

    @property
    def target_dir(self) -> Path:
        return self.cfg.target_dir

    def target_choices(self) -> dict[str, Path]:
        d = self.target_dir
        if not d.is_dir():
            return {}
        return {
            p.name: p
            for p in sorted(d.iterdir())
            if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
        }

    def target_thumb(self, name: str) -> bytes:
        """A small JPEG of a target image for the picker, cached per file version."""
        path = self.target_choices().get(name)
        if path is None:
            raise FileNotFoundError(name)
        key = (name, path.stat().st_mtime)
        data = self._target_thumbs.get(key)
        if data is None:
            with Image.open(path) as im:
                im.draft("RGB", (TARGET_THUMB_WIDTH, TARGET_THUMB_WIDTH))
                im = im.convert("RGB")
                im.thumbnail((TARGET_THUMB_WIDTH, TARGET_THUMB_WIDTH * 2))
            data = self._target_thumbs[key] = _jpeg(im, 80)
        return data

    def upload_target(self, data: bytes, ctype: str, filename: str) -> dict[str, Any]:
        """Store an uploaded image next to the other targets and return its name.

        The file is checked by decoding it, named after a cleaned-up version of
        the browser's file name, and never overwrites another target: the same
        bytes again reuse the existing file, different bytes get a numbered name.
        """
        if ctype not in UPLOAD_TYPES:
            raise ValueError("only JPEG, PNG, TIFF or WebP images can be uploaded")
        try:
            with Image.open(io.BytesIO(data)) as im:
                fmt, (w, h) = im.format, im.size
                if w * h > MAX_UPLOAD_PIXELS:
                    raise ValueError(f"image too large ({w} x {h} px)")
                im.load()
        except ValueError:
            raise
        except Exception as exc:  # anything Pillow cannot decode
            raise ValueError("not a readable image") from exc
        expected, suffix = UPLOAD_TYPES[ctype]
        if fmt != expected:
            raise ValueError(f"file content is {fmt}, not {expected}")
        if min(w, h) < 16:
            raise ValueError(f"image too small ({w} x {h} px)")

        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename).stem).strip("-._") or "target"
        d = self.target_dir
        d.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).digest()
        for n in range(1, 1000):
            path = d / (f"{stem[:80]}{suffix}" if n == 1 else f"{stem[:80]}-{n}{suffix}")
            if not path.exists():
                tmp = path.with_name(path.name + ".part")
                tmp.write_bytes(data)
                fileops.replace(tmp, path)
                break
            if path.is_file() and hashlib.sha256(path.read_bytes()).digest() == digest:
                break  # uploaded before
        else:
            raise ValueError("too many targets with that name")
        return {"name": path.name, "targets": list(self.target_choices()),
                "size": [w, h]}  # fmt: skip

    def _config_value(self, path: Path) -> str:
        """A path as the config should hold it: relative to the config if inside, and
        with forward slashes, which every platform reads (Windows included)."""
        try:
            return path.relative_to(self.cfg.base_dir).as_posix()
        except ValueError:
            return path.as_posix()

    def _target_key(self, name: str) -> tuple[str, int]:
        """Name plus modification time: a file deleted and replaced under the same
        name must not be answered from the caches of the old one."""
        path = self.target_choices().get(name)
        if path is None:
            raise ValueError(f"unknown target image {name!r}")
        return (name, path.stat().st_mtime_ns)

    def target(self, name: str, layout: Layout, crop: TargetCrop | None = None) -> Target:
        crop = crop or TargetCrop()
        key = (self._target_key(name), layout, crop)
        if key not in self._targets:
            if len(self._targets) >= 8:  # each holds the full-resolution target image
                self._targets.pop(next(iter(self._targets)))
            self._targets[key] = load_target(self.target_dir / name, layout, self.index.grid, crop)
        return self._targets[key]

    def target_crops(self) -> dict[str, dict[str, Any]]:
        """The saved crop of every target in the folder that has one."""
        names = self.target_choices()
        return {n: c.to_dict() for n, c in self.cfg.target_crops.items() if n in names}

    def parse_crops(self, body: Any) -> dict[str, TargetCrop | None]:
        """The crops a save request holds for the target folder: every target in it,
        None for those without one. Names no longer in the folder are left out."""
        if not isinstance(body, dict):
            raise ValueError("crops must map a target image to its crop")
        names = self.target_choices()
        crops: dict[str, TargetCrop | None] = dict.fromkeys(names)
        for name, value in body.items():
            if name in names and value is not None:
                crops[name] = TargetCrop.parse(value, name)
        return crops

    def thumbs(self, layout: Layout) -> Thumbnails:
        size = thumb_size(layout, self.preview_width)
        if size not in self._thumbs:
            if len(self._thumbs) >= 3:
                self._thumbs.pop(next(iter(self._thumbs)))
            self._thumbs[size] = Thumbnails(self.index, size)
        return self._thumbs[size]

    # ---------------------------------------------------------------- wallpaper

    def parse_wallpaper(self, body: dict[str, Any] | None) -> dict[str, Any]:
        """The wallpaper size and resolution of a request; without one, the config's.

        A request without ``dpi`` keeps the config's: the page always sends one,
        but the resolution is optional so a size-only request means what it says.
        """
        w = self.cfg["wallpaper"]
        if body is None:
            return {"width_mm": w["width_mm"], "height_mm": w["height_mm"], "dpi": w["dpi"]}
        dpi = body.get("dpi")
        return {
            "width_mm": _float(body.get("width_mm"), 100, 20_000, "wallpaper width"),
            "height_mm": _float(body.get("height_mm"), 100, 20_000, "wallpaper height"),
            "dpi": w["dpi"] if dpi is None else _float(dpi, MIN_DPI, MAX_DPI, "resolution"),
        }

    def layout_for(self, wallpaper: dict[str, Any]) -> Layout:
        """The grid for another wallpaper size or resolution, the rest from the config."""
        t = self.cfg["tile"]
        layout = compute_layout(
            float(wallpaper["width_mm"]),
            float(wallpaper["height_mm"]),
            float(wallpaper["dpi"]),
            float(t["width_mm"]),
            self.cfg.aspect,
            t.get("fit", "exact"),
        )
        if layout.cells > MAX_CELLS:
            raise ValueError(f"{layout.cells} cells is more than the page can preview")
        return layout

    def describe(
        self, layout: Layout, films: frozenset[str] | None = None, photos: bool | None = None
    ) -> dict[str, Any]:
        """The grid for the page; the dpi limits count only the sources in the mosaic."""
        L = layout
        return {
            "lines": [
                f"{L.cols} × {L.rows} = {L.cells} cells, tiles {L.tile_w_px} × {L.tile_h_px} px",
                f"{L.width_mm:.0f} × {L.height_mm:.0f} mm at {L.dpi:g} dpi ({L.megapixels:.0f} MP)",
            ],
            "cells": L.cells,
            # Tiles are cut for one pixel size; another one needs prepare + index.
            "needs_prepare": (L.tile_w_px, L.tile_h_px) != tuple(self.index.tile_size),
            # The shape of the target crop, and the part of it the print keeps
            # (x, y, w, h as fractions; less than all of it only in ``crop`` mode).
            "grid_aspect": L.grid_w_px / L.grid_h_px,
            "print": [
                L.crop_x / L.grid_w_px,
                L.crop_y / L.grid_h_px,
                L.width_px / L.grid_w_px,
                L.height_px / L.grid_h_px,
            ],
            **self.sharpness(
                L,
                self.parse_films(None) if films is None else films,
                self.cfg.photos_enabled if photos is None else photos,
            ),
        }

    def sharpness(self, layout: Layout, films: frozenset[str], photos: bool) -> dict[str, Any]:
        """Up to which dpi the picture areas of the sources in the mosaic stay sharp."""
        size = (layout.tile_w_px, layout.tile_h_px)
        factors = {
            name: upscale_factor(crop, size)
            for slug, (name, crop) in self.pictures.items()
            if slug in films or (slug == PHOTOS_SLUG and photos)
        }
        return {
            "sharp_dpi": int(layout.dpi / max(factors.values())) if factors else None,
            # Per film, by slug: the filter table lists each film's own limit.
            "film_dpi": {
                slug: int(layout.dpi / upscale_factor(crop, size))
                for slug, (_, crop) in self.pictures.items()
            },
            "upscaled": [
                {"film": name, "factor": round(f, 2)}
                for name, f in factors.items()
                if f > UPSCALE_TOLERANCE
            ],
        }

    def _saved_target_of(self, cfg: Config) -> str | None:
        value = cfg["render"]["target"]
        if not value:
            return None
        path = cfg.resolve(value)
        return path.name if path.parent == self.target_dir else None

    @property
    def saved_target(self) -> str | None:
        """The target the active project names, if it lies in the target folder."""
        return self._saved_target_of(self.cfg)

    def _every_project(self) -> list[Config]:
        """Every project's values that can be read; a broken file is skipped."""
        out = []
        for slug in self.projects():
            with contextlib.suppress(SystemExit, OSError, YAMLError):
                out.append(Config.load(self.config_path, slug))
        return out

    def delete_target(self, body: dict[str, Any]) -> dict[str, Any]:
        """Move a target image to the system trash, from where it can be restored.

        A target any project names is refused: ``mosaic render`` would fail there.
        Its crop is dropped from every project that has one.
        """
        name = body.get("name")
        path = self.target_choices().get(name) if isinstance(name, str) else None
        if path is None:
            raise ValueError(f"unknown target image {name!r}")
        projects = self._every_project()
        users = [p.project for p in projects if self._saved_target_of(p) == name]
        if users:
            raise ValueError(
                f"{name} is the target of project {', '.join(map(str, users))}; "
                "choose another one there first"
            )
        with self.lock:
            send2trash(path)
            self._targets = {k: v for k, v in self._targets.items() if k[0][0] != name}
            self._target_thumbs = {k: v for k, v in self._target_thumbs.items() if k[0] != name}
            # A new upload may take the name; it must not inherit this image's crop.
            for p in projects:
                with contextlib.suppress(SystemExit):
                    if name in p.target_crops:
                        save_target_crops(p.project_path, {name: None})
            self.cfg = Config.load(self.config_path, self.cfg.project)
        self._seen = self.disk_stamp() or self._seen
        return {"targets": list(self.target_choices())}

    # -------------------------------------------------------------------- state

    def build_info(self) -> dict[str, Any]:
        """The running build, and whether the checkout has moved on since the start."""
        now = version.commit()
        return {
            "text": str(self.build),
            "stale": bool(self.build.commit and now and now != self.build.commit),
        }

    def state(self) -> dict[str, Any]:
        self.refresh()
        r, p = self.cfg["render"], self.cfg["prepare"]
        L = self.layout_for(self.parse_wallpaper(None))
        current = self.cfg.resolve(r["target"]).name if r["target"] else None
        return {
            "build": self.build_info(),
            "config": str(self.config_path),
            "project": self.cfg.project,
            "projects": self.projects(),
            "project_file": self._config_value(self.cfg.project_path),
            "layout": self.describe(L),
            "wallpaper": {"width_mm": L.width_mm, "height_mm": L.height_mm, "dpi": L.dpi},
            "dpi_choices": DPI_CHOICES,
            "dpi_range": [MIN_DPI, MAX_DPI],
            "tile_px": list(self.index.tile_size),
            "library": len(self.index),
            "cells": L.cells,
            "targets": list(self.target_choices()),
            "target_dir": str(self.target_dir),
            "photos": self.photos_state(),
            "films": self.films_state(),
            "saved_target": self.saved_target,
            "target_crops": self.target_crops(),
            "render": {**_slider_values(r), "seed": r["seed"], "target": current},
            "filters": _filter_values(p),
            # What "Defaults" on the page puts back: the built-in values of config.py,
            # never what a config file says. Seed and target are not sliders.
            "defaults": {
                "render": _slider_values(DEFAULTS["render"]),
                "filters": _filter_values(DEFAULTS["prepare"]),
            },
            "bad_delta_e": self.cfg["coverage"]["bad_delta_e"],
            "catalog": self.catalog_info(),
            **self.job_status(),
        }

    # -------------------------------------------------------------------- films

    def film_sources(self) -> list[Source]:
        return [src for src in self.cfg.sources() if not src.is_photos]

    def films_state(self) -> list[dict[str, Any]]:
        """Every film of the library, whether the project puts it into the mosaic,
        and how many of its tiles are loaded (0: not indexed yet)."""
        loaded = Counter(self.index.slugs)
        return [
            {"slug": src.slug, "name": src.name, "enabled": src.enabled, "tiles": loaded[src.slug]}
            for src in self.film_sources()
        ]

    def parse_films(self, body: dict[str, Any] | None) -> frozenset[str]:
        """The films a request puts into the mosaic; without a choice, the project's.

        A request may name only some films: the others keep their saved state.
        """
        films = {src.slug: src.enabled for src in self.film_sources()}
        if body is not None:
            if not isinstance(body, dict):
                raise ValueError("films must map a film to true or false")
            for slug, on in body.items():
                if slug not in films:
                    raise ValueError(f"unknown film {slug!r}")
                films[slug] = _bool(on, f"film {slug}")
        return frozenset(slug for slug, on in films.items() if on)

    def mosaic(self, films: frozenset[str], photos: bool) -> tuple[TileIndex, np.ndarray]:
        """The loaded tiles of these films (and of the photos, when switched on and
        loaded), with each tile's position in the full index, where the thumbnails are."""
        key = (films, photos and self.photos_loaded)
        if key not in self._subsets:
            slugs = set(films) | ({PHOTOS_SLUG} if key[1] else set())
            part, ids = self.index.subset(slugs)
            if not len(part):
                raise ValueError("no tiles left for the mosaic: switch on at least one film")
            if len(self._subsets) >= 4:
                self._subsets.pop(next(iter(self._subsets)))
            self._subsets[key] = (part, ids)
        return self._subsets[key]

    def film_use(self, a: Assignment) -> dict[str, dict[str, int]]:
        """Per source, the distinct tiles an assignment uses and the cells they fill."""
        slugs = np.array(self.index.slugs, dtype=object)
        chosen = a.tiles.reshape(-1)
        cells = Counter(slugs[chosen].tolist())
        tiles = Counter(slugs[np.unique(chosen)].tolist())
        return {slug: {"tiles": tiles[slug], "cells": n} for slug, n in cells.items()}

    # ------------------------------------------------------------------- photos

    def photos_state(self) -> dict[str, Any]:
        """The photo folder: whether the project puts it in (saved) and whether its
        tiles are in the library (loaded), which makes the switch live."""
        return {
            "enabled": self.cfg.photos_enabled,
            "loaded": self.photos_loaded,
            "dir": self._config_value(self.cfg.photos_dir),
            "count": len(photo_folder.scan(self.cfg.photos_dir)),
        }

    def parse_photos(self, body: dict[str, Any] | None, check: bool = True) -> bool:
        """The photo switch of a request; without one, the project's.

        Switching it on with an empty folder is refused (prepare would fail) unless
        ``check`` is off, as for a match, which then simply has no photos to use.
        """
        if body is None:
            return self.cfg.photos_enabled
        if not isinstance(body, dict):
            raise ValueError("photos must be an object with enabled")
        on = _bool(body.get("enabled"), "photos")
        if on and check and not photo_folder.scan(self.cfg.photos_dir):
            raise ValueError(
                f"there are no photos in {self._config_value(self.cfg.photos_dir)} yet: "
                "copy them there first"
            )
        return on

    def photos_stale(self, tile_size: tuple[int, int]) -> str | None:
        """Why the photo folder needs ``prepare-photos`` before it can be indexed, or None."""
        d = self.cfg.tiles_dir(PHOTOS_SLUG)
        if not (d / TILES_CSV).exists() or not (d / META_JSON).exists():
            return "the photos have not been cut into tiles yet"
        meta = json.loads((d / META_JSON).read_text(encoding="utf-8"))
        files = photo_folder.scan(self.cfg.photos_dir)
        if meta.get("photos_fingerprint") != photo_folder.fingerprint(files):
            return "photos were added, changed or removed since they were cut into tiles"
        if (meta["tile_w_px"], meta["tile_h_px"]) != tuple(tile_size):
            return (
                f"the photo tiles are {meta['tile_w_px']} × {meta['tile_h_px']} px, "
                f"the wallpaper needs {tile_size[0]} × {tile_size[1]} px"
            )
        return None

    def parse_render(self, body: dict[str, Any]) -> dict[str, Any]:
        mu = body.get("max_uses_per_tile")
        return {
            "max_uses_per_tile": None if mu is None else _int(mu, 1, 10_000, "max uses"),
            "min_distance_cells": _int(body.get("min_distance_cells"), 0, 50, "min distance"),
            # A page opened before this setting existed does not send it.
            "same_shot_s": _int(
                body.get("same_shot_s", self.cfg["render"]["same_shot_s"]), 0, 600, "same shot"
            ),
            "candidates": _int(body.get("candidates"), 1, 4096, "candidates"),
            "tint": _float(body.get("tint"), 0.0, 1.0, "tint"),
            "seed": _int(body.get("seed"), 0, 2**31 - 1, "seed"),
            "target": str(body.get("target")),
        }

    @staticmethod
    def parse_crop(body: Any) -> TargetCrop:
        """The crop of the target a match request shows; centred at full size by default."""
        return TargetCrop() if body is None else TargetCrop.parse(body, "the target")

    def _assignment(self, body: dict[str, Any]) -> tuple[Any, ...]:
        """The mosaic a request asks for: the last one again if nothing changed.

        Called with ``self.lock`` held. Returns the render values, layout, target,
        the tiles it used, the assignment, and the films and photo switch.
        """
        s = self.parse_render(body)
        layout = self.layout_for(self.parse_wallpaper(body.get("wallpaper")))
        films = self.parse_films(body.get("films"))
        photos = self.parse_photos(body.get("photos"), check=False)
        crop = self.parse_crop(body.get("crop"))
        target = self.target(s["target"], layout, crop)
        library, ids = self.mosaic(films, photos)
        key = (self._target_key(s["target"]), layout, target.crop, films,
               photos and self.photos_loaded, s["max_uses_per_tile"],
               s["min_distance_cells"], s["same_shot_s"], s["candidates"],
               s["seed"])  # fmt: skip
        if self._last and self._last[0] == key:
            a = self._last[1]
        else:
            a = assign(
                target,
                library,
                s["max_uses_per_tile"],
                s["min_distance_cells"],
                s["candidates"],
                s["seed"],
                s["same_shot_s"],
            )
            # Back to positions in the full index, which the thumbnails use.
            a = replace(a, tiles=ids[a.tiles])
            self._last = (key, a)
        return s, layout, target, library, a, films, photos

    def match(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            t0 = time.monotonic()
            s, layout, target, library, a, films, photos = self._assignment(body)
            t1 = time.monotonic()
            preview = render_preview(layout, target, a, self.thumbs(layout), s["tint"])
            t2 = time.monotonic()

            ccfg = self.cfg["coverage"]
            bad = float(ccfg["bad_delta_e"])
            vmax, alpha = bad * 1.5, float(ccfg["alpha"])
            self.version += 1
            self.images = {
                "preview": _jpeg(preview),
                "coverage_library": _jpeg(
                    coverage.heatmap(
                        target, layout, a.best_delta, vmax, alpha, self.heatmap_width
                    )  # fmt: skip
                ),
                "coverage_mosaic": _jpeg(
                    coverage.heatmap(
                        target, layout, a.delta, vmax, alpha, self.heatmap_width
                    )  # fmt: skip
                ),
            }
            groups = coverage.gaps(target, a.best_delta, bad)[: int(ccfg["top_gaps"])]
            uses = a.uses()
            total = a.delta.size
            used = self.film_use(a)
            return {
                "version": self.version,
                "layout": self.describe(layout, films, photos),
                "target": self.target_frame(s["target"], target),
                "summary": {
                    "library": len(library),
                    "tiles_used": int((uses > 0).sum()),
                    "max_uses": int(uses.max()),
                    "limit_requested": s["max_uses_per_tile"],
                    "limit": a.max_uses,
                    "mean": float(a.delta.mean()),
                    "median": float(np.median(a.delta)),
                    "p95": float(np.percentile(a.delta, 95)),
                    "best_mean": float(a.best_delta.mean()),
                    "bad_delta_e": bad,
                    "poor_library": int((a.best_delta > bad).sum()),
                    "poor_mosaic": int((a.delta > bad).sum()),
                    "cells": total,
                    "relaxed": a.relaxed,
                    "seconds_match": round(t1 - t0, 2),
                    "seconds_preview": round(t2 - t1, 2),
                },
                # Per source: how many of its tiles the mosaic places, in how many cells.
                "films": used,
                "gaps": [
                    {
                        "name": n,
                        "cells": c,
                        "share": c / total,
                        "mean": m,
                        "colour": _hex(lab_to_rgb(lab)),
                    }  # fmt: skip
                    for n, c, m, lab in groups
                ],
                # Every colour range of the target, for the films a click asks for.
                "ranges": colour_ranges(target, a, uses),
            }

    # ------------------------------------------------------------------ catalog

    def _catalog_cfg(self) -> Config:
        """The config as on disk now: catalog folders added while the page runs count."""
        try:
            return Config.load(self.config_path)
        except (OSError, YAMLError, SystemExit):
            return self.cfg

    def _catalog_stamp(self, cfg: Config) -> tuple[Any, ...]:
        """Changes when ``mosaic catalog`` adds, replaces or deletes an entry."""
        out = []
        for folder in cfg.catalog_dirs:
            store = catalog.store_dir(cfg, folder)
            out.append((str(store), store.stat().st_mtime_ns if store.is_dir() else None))
        return tuple(out)

    def catalog_info(self) -> dict[str, Any]:
        """The catalog folders and how many films the catalog holds for them."""
        cfg = self._catalog_cfg()
        try:
            folders = cfg.catalog_dirs
        except SystemExit:  # a broken entry: the page says how to search, as without one
            folders = []
        films = 0
        for folder in folders:
            store = catalog.store_dir(cfg, folder)
            if store.is_dir():
                films += sum(not f.name.endswith(".part.npz") for f in store.glob("*.npz"))
        return {"folders": [str(f) for f in folders], "films": films}

    def catalog_pool(self) -> catalog.Pool:
        """Every catalog sample in one pool, read again when the catalog changed."""
        cfg = self._catalog_cfg()
        grid = int(self.cfg["index"]["grid"])  # the grid of the loaded library
        stamp = (self._catalog_stamp(cfg), grid, self.sources)
        if self._catalog is None or self._catalog[0] != stamp:
            pool = catalog.pool(catalog.load(cfg), grid)
            self._catalog = (stamp, pool)
        return self._catalog[1]

    def _candidates(
        self, body: dict[str, Any]
    ) -> tuple[str, np.ndarray, catalog.Pool, list[catalog.Candidate]]:
        """The candidates for the colour range ``body`` names, in the mosaic it asks for.

        Called with ``_catalog_lock`` held. The films the mosaic uses add nothing
        that is not in it already and are left out; a switched-off film of the
        library is a candidate.
        """
        name = body.get("range")
        if not isinstance(name, str) or not name:
            raise ValueError("range: a colour range name is needed")
        with self.lock:
            _, _, target, _, a, films, _ = self._assignment(body)
            pool = self.catalog_pool()
            features = target.features.reshape(-1, target.features.shape[-1])
            _, names = coverage.cell_colours(target)
            idx = np.array([i for i, n in enumerate(names) if n == name], dtype=np.int64)
            if not len(idx):
                raise ValueError(f"the target has no cells of {name}")
            current = a.delta.reshape(-1)[idx]
            found = catalog.candidates(
                pool, features[idx], current, a.max_uses,
                catalog.tiles_per_film(self.index.slugs),
            )  # fmt: skip
        return name, current, pool, [c for c in found if c.entry.library_slug not in films]

    def _catalog_busy(self) -> None:
        """One catalog search or scene fetch at a time: a second one is refused."""
        if not self._catalog_lock.acquire(blocking=False):
            raise Conflict("a catalog search is running already")

    def catalog_candidates(self, body: dict[str, Any]) -> dict[str, Any]:
        """The catalog films that would make the cells of one colour range better."""
        self._catalog_busy()
        try:
            name, current, pool, found = self._candidates(body)
        finally:
            self._catalog_lock.release()
        return {
            "range": name,
            "cells": int(len(current)),
            "mean": float(current.mean()),
            "searched": len(pool.entries),
            "other_grid": pool.other_grid,
            "helping": len(found),
            "films": [
                {
                    "name": c.entry.name,
                    "value": c.value,
                    "before": c.before,
                    "after": c.after,
                    "samples": c.samples,
                    "usable": len(c.entry.features),
                    "duration": c.entry.duration,
                    "library": c.entry.library_slug,
                    "suggest": catalog.suggest_name(c.entry.name),
                }
                for c in found[:CANDIDATES_SHOWN]
            ],
            "disk_free_mb": self._disk_free_mb(),
            "film_mb": FILM_MB,
        }

    def _disk_free_mb(self) -> int | None:
        try:
            return shutil.disk_usage(self.cfg.work_dir if self.cfg.work_dir.exists()
                                     else self.cfg.base_dir).free // 2**20  # fmt: skip
        except OSError:
            return None

    def add_films(self, body: dict[str, Any]) -> dict[str, Any]:
        """Add catalog films to the library and start extract, prepare and index for them.

        ``films`` lists ``{"film": <catalog name>, "name": <source name>}``. A film is
        named as the catalog knows it, never by path. Each becomes a source in
        config.yaml, on in this project and listed under ``films_off`` in every other
        one, so their mosaics stay as they are. If the job does not get a film into
        the index (failed or cancelled), ``_after_step`` takes all of it back.
        """
        items = body.get("films")
        if not isinstance(items, list) or not items:
            raise ValueError("films: name at least one film of the catalog")
        if len(items) > ADD_AT_ONCE:
            raise ValueError(f"at most {ADD_AT_ONCE} films at once")
        with self._apply_lock:
            if self.jobs.running:
                raise Conflict("a job is already running")
            self._check_project(body)
            if self.broken:
                raise Conflict(f"{self.broken}, before adding films")
            if self.describe(self.layout)["needs_prepare"]:
                raise Conflict(
                    "the library's tiles are cut for another wallpaper size than this "
                    "project's: run Save and apply first, then add films"
                )
            entries = {e.name: e for e in catalog.load(self._catalog_cfg())}
            sources = self.cfg.sources()
            taken = {s.slug for s in sources} | {PHOTOS_SLUG}
            names, slugs, paths = [], [], []
            for item in items:
                film = item.get("film") if isinstance(item, dict) else None
                e = entries.get(film) if isinstance(film, str) else None
                if e is None:
                    raise ValueError(f"{film!r} is no film of the catalog")
                if e.in_library or e.path in paths:
                    raise ValueError(f"{film} is in the library already")
                if e.error:
                    raise ValueError(f"{film} cannot be read as a video: {e.error}")
                if not e.path.is_file():
                    raise Conflict(f"{film} cannot be read: is the drive of its folder attached?")
                name = _source_name(item.get("name"))
                slug = slugify(name)
                if slug in taken:
                    raise ValueError(f"the name {name!r} is taken by another source")
                taken.add(slug)
                names.append(name)
                slugs.append(slug)
                paths.append(e.path)
            add_sources(self.config_path, list(zip(names, paths, strict=True)))
            off: dict[Path, list[str]] = {}
            for slug in list_projects(self.cfg.base_dir):
                path = project_path(self.cfg.base_dir, slug)
                if slug == self.cfg.project:  # a name left over there must not hide it
                    edit_films_off(path, remove=names)
                elif added := edit_films_off(path, add=names):
                    off[path] = added
            self._adding = (names, off)
            self._index_stamp = self.index_stamp()
            # Written by the page: not a change from outside for ``refresh``.
            self._seen = self.disk_stamp() or self._seen
            try:
                job = self.jobs.start(["extract-films", "prepare-films", "index"], slugs)
            except (JobBusy, ValueError) as exc:
                self._take_back()
                raise Conflict(str(exc)) from exc
            return {"job": job, "added": names}

    def _take_back(self) -> None:
        """Undo what ``add_films`` wrote: the sources and their films_off names."""
        if self._adding is None:
            return
        names, off = self._adding
        self._adding = None
        with contextlib.suppress(OSError, YAMLError):
            remove_sources(self.config_path, names)
            for path, added in off.items():
                edit_films_off(path, remove=added)
        self._seen = self.disk_stamp() or self._seen

    def update_catalog(self, body: dict[str, Any]) -> dict[str, Any]:
        """Sample the films new to the catalog folders, as ``mosaic catalog`` does."""
        with self._apply_lock:
            if self.jobs.running:
                raise Conflict("a job is already running")
            try:
                folders = self._catalog_cfg().catalog_dirs
            except SystemExit as exc:
                raise ValueError(str(exc)) from exc
            if not folders:
                raise ValueError("no catalog folders: set paths.catalog_dirs in config.yaml")
            try:
                return {"job": self.jobs.start(["catalog"])}
            except JobBusy as exc:
                raise Conflict(str(exc)) from exc

    def catalog_scenes(self, body: dict[str, Any]) -> dict[str, Any]:
        """The scenes of one candidate film that improve a colour range most, as pictures.

        The film is named, never given by path: it must be a candidate of this
        range, so only a file of a catalog folder is ever opened. Its frames are
        read from the film again, so its folder must be reachable.
        """
        film = body.get("film")
        if not isinstance(film, str) or not film:
            raise ValueError("film: a film of the catalog is needed")
        self._catalog_busy()
        try:
            name, _, _, found = self._candidates(body)
            c = next((c for c in found if c.entry.name == film), None)
            if c is None:
                raise ValueError(f"{film} would not improve {name}")
            if not c.entry.path.is_file():
                raise Conflict(f"{film} cannot be read: is the drive of its folder attached?")
            shown = c.scenes[:SCENES_SHOWN]
            times = [t for t, _ in shown]
            near = catalog.neighbours(times, c.entry.duration)
            frames = iter(catalog.scenes(c.entry, times + [n for ns in near for n in ns]))
            centres = [next(frames) for _ in times]
            sides = [[next(frames) for _ in ns] for ns in near]
        finally:
            self._catalog_lock.release()

        def picture(t: float, img: Image.Image) -> dict[str, Any]:
            return {
                "time": t,
                "timecode": timecode(t)[:8],
                "image": "data:image/jpeg;base64,"
                + base64.b64encode(_jpeg(img, 80)).decode("ascii"),
            }

        scenes = []
        for (t, n), img, ns, imgs in zip(shown, centres, near, sides, strict=True):
            if img is None:
                continue
            beside = [
                {**picture(x, im), "offset": round(x - t, 1)}
                for x, im in zip(ns, imgs, strict=True)
                if im is not None
            ]
            scenes.append({**picture(t, img), "cells": n, "neighbours": beside})
        return {
            "film": film,
            "range": name,
            "scenes": scenes,
            "missing": sum(img is None for img in centres),
            "more": max(0, len(c.scenes) - len(shown)),
        }

    @staticmethod
    def target_frame(name: str, target: Target) -> dict[str, Any]:
        """Where the crop lies in the target, for the frame the page draws over it."""
        w, h = target.size
        x0, y0, x1, y1 = target.box
        return {
            "name": name,
            "size": [w, h],
            "box": [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h],
            "crop": target.crop.to_dict(),
            "max_zoom": target.max_zoom,
        }

    # ----------------------------------------------------------------- filters

    def parse_filters(self, body: dict[str, Any]) -> dict[str, Any]:
        return {
            "min_mean_luma": _float(body.get("min_mean_luma"), 0, 255, "min mean luma"),
            "max_mean_luma": _float(body.get("max_mean_luma"), 0, 255, "max mean luma"),
            "max_dark_fraction": _float(body.get("max_dark_fraction"), 0, 1, "max dark fraction"),
            "min_luma_std": _float(body.get("min_luma_std"), 0, 255, "min luma std"),
            "min_sharpness": _float(body.get("min_sharpness"), 0, 1e6, "min sharpness"),
            "dedupe_enabled": _bool(body.get("dedupe_enabled"), "dedupe"),
            "dedupe_max_distance": _int(body.get("dedupe_max_distance"), 0, 256, "dedupe distance"),
        }

    def filters(self, body: dict[str, Any]) -> dict[str, Any]:
        f = self.parse_filters(body)
        p = self.cfg["prepare"]
        pcfg = {
            "filters": {**p["filters"], **{k: f[k] for k in list(FILTER_KEYS)[:5]}},
            "dedupe": {
                **p["dedupe"],
                "enabled": f["dedupe_enabled"],
                "max_distance": f["dedupe_max_distance"],
            },
        }
        films = []
        # Sample candidates per bucket (a reason, or "" for newly kept), per film,
        # split into changed (index 0) and unchanged tiles; chosen after the loop.
        candidates: dict[str, list[tuple[list, list]]] = {}
        for slug, (rows, metrics, _) in self.films.items():
            new = reject_reasons(metrics, pcfg)
            old = [r["reason"] for r in rows]
            films.append(
                {
                    "slug": slug,
                    "kind": "photos" if slug == PHOTOS_SLUG else "film",
                    "film": rows[0]["film"] if rows else slug,
                    "frames": len(rows),
                    # The largest tile the film's picture area gives without upscaling.
                    "max_tile": list(max_tile_size(self.pictures[slug][1], self.cfg.aspect))
                    if slug in self.pictures
                    else None,
                    "now": dict(Counter(r or "ok" for r in old)),
                    "new": dict(Counter(r or "ok" for r in new)),
                    "newly_rejected": sum(bool(n) and not o for n, o in zip(new, old, strict=True)),
                    "newly_kept": sum(o != "" and not n for n, o in zip(new, old, strict=True)),
                    # Only a change of the usable set needs prepare + index; a tile that
                    # moves from one reject reason to another changes nothing there.
                    "changed": sum(bool(n) != bool(o) for n, o in zip(new, old, strict=True)),
                }
            )
            mine: dict[str, tuple[list, list]] = {}
            for i, (n, o) in enumerate(zip(new, old, strict=True)):
                if not n and not o:
                    continue  # usable before and after: not a sample
                item = {"url": f"/tile/{slug}/{rows[i]['file']}", "film": rows[i]["film"],
                        "timecode": rows[i]["timecode"], "was": o or "ok"}  # fmt: skip
                mine.setdefault(n, ([], []))[n == o].append(item)
            for bucket, lists in mine.items():
                candidates.setdefault(bucket, []).append(lists)
        # Tiles a change moves come first, then the rest; each taken from the films in
        # turn, so no film fills every slot just by coming first in config.yaml.
        picked = {
            bucket: _round_robin([c for c, _ in per_film], SAMPLES_PER_REASON)
            for bucket, per_film in candidates.items()
        }
        for bucket, per_film in candidates.items():
            room = SAMPLES_PER_REASON - len(picked[bucket])
            picked[bucket] += _round_robin([u for _, u in per_film], room)
        newly_kept = picked.pop("", [])
        return {
            "films": films,
            "samples": {r: items for r, items in picked.items() if items},
            "newly_kept": newly_kept,
            "needs_prepare": any(f["changed"] for f in films),
        }

    def tile(self, slug: str, name: str) -> bytes:
        """A tile image, only if ``tiles.csv`` of a configured film names it."""
        film = self.films.get(slug)
        row = next((r for r in film[0] if r["file"] == name), None) if film else None
        path = tile_file(film[2], row) if film and row else None
        if path is None or not path.is_file():
            raise FileNotFoundError(name)
        return path.read_bytes()

    # -------------------------------------------------------------------- save

    def save(self, body: dict[str, Any]) -> dict[str, Any]:
        self._idle("save")
        return self._write_save(self._parse_save(body))

    def _parse_save(self, body: Any) -> dict[str, Any]:
        """Check every value of a save request before anything is written."""
        if not isinstance(body, dict):
            raise ValueError("expected the page's values")
        self._check_project(body)
        r = self.parse_render(body.get("render") or {})
        f = self.parse_filters(body.get("filters") or {})
        wp = self.parse_wallpaper(body.get("wallpaper"))
        photos = self.parse_photos(body.get("photos"))
        films = self.parse_films(body.get("films"))
        crops = None if body.get("crops") is None else self.parse_crops(body["crops"])
        if body.get("films") is not None or body.get("photos") is not None:
            with self.lock:
                self.mosaic(films, photos)  # refuses a mosaic without tiles
        layout = self.layout_for(wp)
        target = self.target_choices().get(r["target"])
        if target is None:
            raise ValueError(f"unknown target image {r['target']!r}")
        updates = {RENDER_KEYS[k]: v for k, v in r.items() if k != "target"}
        updates[RENDER_KEYS["target"]] = self._config_value(target)
        updates.update({FILTER_KEYS[k]: v for k, v in f.items()})
        if body.get("wallpaper") is not None:
            updates.update({f"wallpaper.{k}": v for k, v in wp.items()})
        if body.get("photos") is not None:
            updates["photos.enabled"] = photos
        return {
            "updates": updates,
            "films": films if body.get("films") is not None else None,
            "crops": crops,
            "filters": f,
            "layout": layout,
        }

    def _check_project(self, body: dict[str, Any]) -> None:
        """Refuse a page's values meant for another project than the active one."""
        page = body.get("project")
        if page is not None and page != self.cfg.project:
            raise Conflict(
                f"these values are for project {page}, but {self.cfg.project} is active now: "
                "load it, or switch back"
            )

    def _write_save(self, parsed: dict[str, Any]) -> dict[str, Any]:
        """The project's values into its file, the library's (filters) into config.yaml."""
        # The page's own save is no change from outside: switching the photos on
        # changes the sources, but the library follows at the next index.
        outside = self.disk_stamp() != self._seen
        with self.lock:
            changed = save_settings(self.cfg, parsed["updates"])
            if parsed["films"] is not None:
                changed += save_films_off(
                    self.cfg.project_path, self.film_sources(), set(parsed["films"])
                )
            if parsed["crops"] is not None:
                changed += save_target_crops(self.cfg.project_path, parsed["crops"])
            self.cfg = Config.load(self.config_path, self.cfg.project)
        if not outside:
            self._seen = self.disk_stamp() or self._seen
        return {
            "changed": changed,
            "needs_prepare": bool(self.broken) or self.filters(parsed["filters"])["needs_prepare"],
            "needs_prepare_size": self.describe(parsed["layout"])["needs_prepare"],
        }

    # -------------------------------------------------------------------- jobs

    def library_busy(self) -> str | None:
        """Why the tiles cannot be read right now, or None."""
        job = self.jobs.running
        if job and job.steps[job.step] in ("prepare", "prepare-photos", "index"):
            return f"the tile library is being rebuilt ({job.steps[job.step]}); back afterwards"
        return self.broken

    def plan(self, body: dict[str, Any]) -> tuple[list[str], list[str]]:
        """The steps Save and apply runs for these values, and why it includes prepare."""
        f = self.parse_filters(body.get("filters") or {})
        layout = self.layout_for(self.parse_wallpaper(body.get("wallpaper")))
        reasons = []
        if self.broken:
            reasons.append(self.broken)
        else:
            films = self.filters(f)["films"]
            changed = sum(m["changed"] for m in films)
            if changed:
                reasons.append(f"the filters change whether {changed} tiles are usable")
        if self.describe(layout)["needs_prepare"]:
            reasons.append(
                "this wallpaper size and resolution need tiles of "
                f"{layout.tile_w_px} × {layout.tile_h_px} px, "
                f"the current ones are {self.index.tile_size[0]} × {self.index.tile_size[1]} px"
            )
        if reasons:  # prepare cuts every source, the photo folder included when it is on
            return ["prepare", "index", "render"], reasons
        if self.parse_photos(body.get("photos")):
            why = self.photos_stale((layout.tile_w_px, layout.tile_h_px))
            if why:  # only the photos are cut; the films' tiles stay
                return ["prepare-photos", "index", "render"], [why]
        # index is cheap when nothing changed, and catches a prepare run by hand.
        return ["index", "render"], []

    def apply(self, body: dict[str, Any]) -> dict[str, Any]:
        """Save, then run the steps the saved values need.

        A plan that includes ``prepare`` is only started with ``confirm: true``,
        because prepare replaces every tile; without it nothing is saved and the
        answer says what would run and why.
        """
        with self._apply_lock:
            if self.jobs.running:
                raise Conflict("a job is already running")
            self._check_project(body)
            steps, reasons = self.plan(body)
            if "prepare" in steps and body.get("confirm") is not True:
                return {"confirm": steps, "reasons": reasons}
            saved = self.save(body)
            self._index_stamp = self.index_stamp()
            try:
                job = self.jobs.start(steps)
            except JobBusy as exc:
                raise Conflict(str(exc)) from exc
            return {"saved": saved, "job": job}

    def _after_step(self, step: str, ok: bool) -> None:
        """Keep the session in step with what a finished step did to the files."""
        # Films added from the catalog are in config.yaml, which ``self.cfg`` does not
        # hold yet: an index that took them always reloads.
        added = step == "index" and ok and self._adding is not None
        if step in ("extract-films", "prepare-films") and not ok:
            self._take_back()  # cancelled or failed: the films do not join the library
        elif step == "index" and self._adding is not None:
            if not ok:
                self._take_back()
            self._adding = None
        if step in ("prepare", "prepare-photos"):
            # Either way the tiles on disk no longer belong to the loaded index.
            self.broken = (
                "the tiles were re-cut but the index was not rebuilt: run Save and apply again"
                if ok
                else "prepare did not finish, so tiles are missing: run Save and apply again"
            )
        elif step == "index":
            # Switching the photo folder on or off changes the sources, not an index file.
            sources = tuple(src.slug for src in self.cfg.sources())
            if ok and (
                added
                or self.broken
                or self.index_stamp() != self._index_stamp
                or sources != self.sources
            ):
                self.reload()
            elif not ok and self.index_stamp() != self._index_stamp:
                self.broken = "index did not finish: run Save and apply again"
            # What this index wrote is the page's own doing, not a change for ``refresh``.
            self._seen = self.disk_stamp() or self._seen
        elif step == "render" and not ok:
            # The CLI leaves its 1 GB canvas behind when interrupted; the page cleans up.
            (self.cfg.work_dir / "render" / "canvas.raw").unlink(missing_ok=True)

    def job_status(self) -> dict[str, Any]:
        return {
            "job": self.jobs.status(),
            "build": self.build_info(),
            "generation": self.generation,
            "project": self.cfg.project,
            "project_generation": self.project_generation,
            "busy": self.library_busy(),
            "output_dir": str(self.cfg.output_dir),
        }


# ---------------------------------------------------------------------- server


class Handler(BaseHTTPRequestHandler):
    session: Session
    allowed_hosts: set[str]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass  # one line per thumbnail would drown the terminal

    def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.allowed_hosts

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong host")
        path = unquote(urlsplit(self.path).path)
        s = self.session
        try:
            if path in ("/", "/index.html"):
                page = files("mosaic").joinpath("ui.html").read_bytes()
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(s.state())
            if path == "/api/job":
                s.refresh()  # the page asks now and then, also without a job
                return self._json(s.job_status())
            if path.startswith("/img/"):
                data = s.images.get(path[5:])
                if data is None:
                    return self._error(HTTPStatus.NOT_FOUND, "no such image")
                return self._send(200, data, "image/jpeg")
            if path.startswith("/target/"):
                return self._send(200, s.target_thumb(path[8:]), "image/jpeg")
            if path.startswith("/tile/"):
                if busy := s.library_busy():
                    return self._error(HTTPStatus.CONFLICT, busy)
                slug, _, name = path[6:].partition("/")
                return self._send(200, s.tile(slug, name), "image/jpeg", cache=True)
        except FileNotFoundError:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong host")
        if urlsplit(self.path).path == "/api/targets":
            return self._upload()
        if self.headers.get_content_type() != "application/json":
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "JSON only")
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            s = self.session
            routes = {
                "/api/match": s.match,
                "/api/catalog/candidates": s.catalog_candidates,
                "/api/catalog/scenes": s.catalog_scenes,
                "/api/catalog/add": s.add_films,
                "/api/catalog/update": s.update_catalog,
                "/api/filters": s.filters,
                "/api/save": s.save,
                "/api/apply": s.apply,
                "/api/job/cancel": lambda _: {**s.job_status(), "job": s.jobs.cancel()},
                "/api/targets/delete": s.delete_target,
                "/api/projects/switch": s.switch_project,
                "/api/projects/new": s.new_project,
                "/api/projects/rename": s.rename_project,
                "/api/projects/delete": s.delete_project,
            }
            path = urlsplit(self.path).path
            route = routes.get(path)
            if route is None:
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            # Matching and the filter samples read tiles, which prepare replaces.
            busy_paths = (
                "/api/match", "/api/filters", "/api/catalog/candidates", "/api/catalog/scenes",
            )  # fmt: skip
            if path in busy_paths and (busy := s.library_busy()):
                raise Conflict(busy)
            return self._json(route(body))
        except Conflict as exc:
            return self._error(HTTPStatus.CONFLICT, str(exc))
        except ValueError as exc:  # also json.JSONDecodeError
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))

    def _upload(self) -> None:
        # An image content type and the X-Filename header both force a CORS
        # preflight, so a foreign page cannot send this request either.
        ctype = self.headers.get_content_type()
        if ctype not in UPLOAD_TYPES:
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "JPEG, PNG, TIFF or WebP only")
        filename = unquote(self.headers.get("X-Filename") or "")
        if not filename:
            return self._error(HTTPStatus.BAD_REQUEST, "X-Filename header missing")
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "image larger than 200 MB")
        if length == 0:
            return self._error(HTTPStatus.BAD_REQUEST, "empty upload")
        try:
            return self._json(self.session.upload_target(self.rfile.read(length), ctype, filename))
        except ValueError as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))


def _source_name(value: Any) -> str:
    """A film's name for ``sources``: what it is called on the page and in films_off."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("every film needs a name")
    name = " ".join(value.split())
    if len(name) > 120:
        raise ValueError(f"the name {name[:40]!r}… is too long")
    if not name.isprintable():
        raise ValueError(f"the name {name!r} holds control characters")
    if not any(c.isalnum() for c in name):
        raise ValueError(f"the name {name!r} needs a letter or a digit")
    return name


def colour_ranges(target: Target, a: Assignment, uses: np.ndarray) -> list[dict[str, Any]]:
    """Every colour range of the target: its cells, the ΔE there, how often its tiles repeat.

    Largest first. ``repeat`` is the mean use count of the tiles placed in the
    range: high where few tiles fill many cells, which more films would vary.
    """
    lab, names = coverage.cell_colours(target)
    delta, best = a.delta.reshape(-1), a.best_delta.reshape(-1)
    placed = uses[a.tiles.reshape(-1)]
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        groups.setdefault(n, []).append(i)
    out = []
    for n, ids in groups.items():
        idx = np.array(ids)
        out.append(
            {
                "name": n,
                "cells": len(ids),
                "share": len(ids) / len(names),
                "mean": float(delta[idx].mean()),
                "best": float(best[idx].mean()),
                "repeat": float(placed[idx].mean()),
                "colour": _hex(lab_to_rgb(lab[idx].mean(axis=0))),
            }
        )
    out.sort(key=lambda r: -r["cells"])
    return out


def _slider_values(r: dict[str, Any]) -> dict[str, Any]:
    """The matching sliders of a ``render`` section, as the page shows them."""
    return {
        "max_uses_per_tile": r["max_uses_per_tile"] or None,
        "min_distance_cells": r["min_distance_cells"],
        "same_shot_s": r["same_shot_s"],
        "candidates": r["candidates"],
        "tint": r["tint"],
    }


def _filter_values(p: dict[str, Any]) -> dict[str, Any]:
    """The filter sliders of a ``prepare`` section, as the page shows them."""
    return {
        **{k: p["filters"][k] for k in list(FILTER_KEYS)[:5]},
        "dedupe_enabled": p["dedupe"]["enabled"],
        "dedupe_max_distance": p["dedupe"]["max_distance"],
    }


def _round_robin(lists: list[list[Any]], k: int) -> list[Any]:
    """Up to ``k`` items, one from each list in turn: the first of every list, then
    the second, and so on."""
    out: list[Any] = []
    for depth in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if len(out) >= k:
                return out
            if depth < len(x):
                out.append(x[depth])
    return out


class Server(ThreadingHTTPServer):
    def handle_error(self, request: Any, client_address: Any) -> None:
        # The page was reloaded or closed before a slow answer (a match, a preview)
        # was written: the answer is no longer wanted, so no traceback for it.
        # ConnectionError covers broken pipe, reset and Windows' aborted connection.
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


def make_server(session: Session, port: int = 0) -> ThreadingHTTPServer:
    """A server on 127.0.0.1; ``port`` 0 picks a free one."""
    handler = type("BoundHandler", (Handler,), {"session": session})
    server = Server(("127.0.0.1", port), handler)
    real = server.server_address[1]
    handler.allowed_hosts = {f"127.0.0.1:{real}", f"localhost:{real}"}
    return server


def serve(config_path: Path, port: int, open_browser: bool, preview_width: int) -> None:
    print("loading index and tile thumbnails ...")
    session = Session(config_path, preview_width)
    server = make_server(session, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"library {len(session.index)} tiles; settings UI at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        # A step runs in its own process group, so Ctrl-C here does not reach it.
        if session.jobs.running:
            print("cancelling the running job ...")
            session.jobs.cancel()
        server.server_close()
