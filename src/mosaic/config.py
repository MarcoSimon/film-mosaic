"""Configuration loading and every value derived from it.

Nothing about the grid, pixel sizes or strips is hard-coded: it all follows from
the wallpaper size, the print resolution and the nominal tile width/aspect.

The configuration is split in two. ``config.yaml`` holds the **library**:
everything that makes frames, tiles and the index (paths, sources, extract,
prepare, index, tile), shared by every mosaic. A **project** in
``projects/<slug>.yaml`` holds one mosaic: the wallpaper, the render and coverage
settings, the films it leaves out (``films_off``) and whether the photos are in
it. ``config.yaml`` names the active one (``project:``); ``Config.load`` merges
the two, so the rest of the code reads one set of values.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import fileops

MM_PER_INCH = 25.4

DEFAULTS: dict[str, Any] = {
    "paths": {
        "work_dir": "work",
        "output_dir": "output",
        "photos_dir": "photos",
        "target_dir": "targets",
        "catalog_dirs": [],
    },
    "wallpaper": {"width_mm": 4000, "height_mm": 2500, "dpi": 150},
    "tile": {"width_mm": 60, "aspect": "16:9", "fit": "exact"},
    "sources": [],
    "photos": {"enabled": False},
    "extract": {
        "scene_threshold": 0.3,
        "analysis_fps": 10,
        "min_gap_s": 2.0,
        "min_frames": 1500,
        "fallback_interval_s": 4.0,
        "skip_start_s": 0,
        "skip_end_s": 0,
        "deinterlace": False,
        "jpeg_qscale": 2,
    },
    "prepare": {
        "crop": {"luma_threshold": 24, "sample_frames": 300, "margin_px": 2},
        "filters": {
            "min_mean_luma": 23,
            "max_mean_luma": 235,
            "max_dark_fraction": 0.85,
            "min_luma_std": 18,
            "min_sharpness": 40,
            "text": {
                "enabled": True,
                "dark_fraction": 0.7,
                "max_saturation": 0.12,
                "min_bright_fraction": 0.003,
                "max_bright_fraction": 0.25,
            },
        },
        "dedupe": {"enabled": True, "hash_size": 8, "max_distance": 10},
        "jpeg_quality": 95,
        "keep_rejected": True,
        "workers": 0,
    },
    "index": {"grid": 3},
    "render": {
        "target": None,
        "target_crops": {},
        "max_uses_per_tile": 8,
        "min_distance_cells": 4,
        "same_shot_s": 10,
        "candidates": 64,
        "tint": 0.15,
        "seed": 42,
        "tile_cache": 3000,
        "tiff": {"compression": "lzw", "predictor": "horizontal"},
        "strips": {"width_mm": 500, "overlap_mm": 0, "bleed_mm": 0},
        "preview": {"max_width_px": 4000, "quality": 88},
        "proof": {"width_mm": 420, "height_mm": 297, "center": [0.5, 0.5]},
    },
    "coverage": {"bad_delta_e": 20, "alpha": 0.75, "top_gaps": 12},
}


# The sections of a project file; everything else belongs to config.yaml.
PROJECT_KEYS = ("wallpaper", "render", "coverage", "photos", "films_off")
PROJECTS_DIR = "projects"
DEFAULT_PROJECT = "default"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_aspect(text: str | float) -> float:
    if isinstance(text, (int, float)):
        return float(text)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:x/]\s*(\d+(?:\.\d+)?)\s*", str(text))
    if not m:
        raise ValueError(f"aspect must look like '16:9', got {text!r}")
    return float(m.group(1)) / float(m.group(2))


# The photo folder is one more source, under this name and slug.
PHOTOS_NAME, PHOTOS_SLUG = "Photos", "photos"


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "film"


def project_slug(name: str) -> str:
    """A project's name as a safe file stem; empty for a name with nothing usable."""
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:60]


def projects_dir(base_dir: Path) -> Path:
    return Path(base_dir) / PROJECTS_DIR


def project_path(base_dir: Path, slug: str) -> Path:
    if not slug or project_slug(slug) != slug:
        raise ValueError(f"not a project name: {slug!r}")
    return projects_dir(base_dir) / f"{slug}.yaml"


def list_projects(base_dir: Path) -> list[str]:
    """The projects next to a config.yaml, by name; a linked file is not one."""
    d = projects_dir(base_dir)
    if not d.is_dir():
        return []
    return sorted(
        p.stem
        for p in d.glob("*.yaml")
        if p.is_file() and not p.is_symlink() and project_slug(p.stem) == p.stem
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"{path} must hold a mapping of settings")
    return raw


def mm_to_px(mm: float, dpi: float) -> int:
    return round(mm / MM_PER_INCH * dpi)


@dataclass(frozen=True)
class Layout:
    """Grid and pixel geometry derived from the configuration."""

    cols: int
    rows: int
    dpi: float
    tile_w_mm: float
    tile_h_mm: float
    # Pixel edges of every cell on the *grid* canvas (len cols+1 / rows+1).
    x_edges: tuple[int, ...]
    y_edges: tuple[int, ...]
    # Size tiles are prepared at: the largest cell, so every cell can be cut from it.
    tile_w_px: int
    tile_h_px: int
    # Final wallpaper in pixels, and where it sits on the grid canvas.
    width_px: int
    height_px: int
    crop_x: int
    crop_y: int
    width_mm: float
    height_mm: float

    @property
    def grid_w_px(self) -> int:
        return self.x_edges[-1]

    @property
    def grid_h_px(self) -> int:
        return self.y_edges[-1]

    @property
    def cells(self) -> int:
        return self.cols * self.rows

    @property
    def megapixels(self) -> float:
        return self.width_px * self.height_px / 1e6


def compute_layout(
    width_mm: float,
    height_mm: float,
    dpi: float,
    tile_width_mm: float,
    aspect: float,
    fit: str = "exact",
) -> Layout:
    """Lay the tile grid onto the wallpaper.

    ``exact``: the column/row count is rounded and the tile size stretched so the
    grid fills the wallpaper exactly; cells differ by at most one pixel.
    ``crop``: tiles keep their nominal size, the grid overshoots and is cropped
    centrally, so border tiles are cut.
    """
    if fit not in ("exact", "crop"):
        raise ValueError(f"tile.fit must be 'exact' or 'crop', got {fit!r}")
    nominal_h_mm = tile_width_mm / aspect
    width_px = mm_to_px(width_mm, dpi)
    height_px = mm_to_px(height_mm, dpi)

    if fit == "exact":
        cols = max(1, round(width_mm / tile_width_mm))
        tile_w_mm = width_mm / cols
        rows = max(1, round(height_mm / (tile_w_mm / aspect)))
        tile_h_mm = height_mm / rows
        x_edges = tuple(round(i * width_px / cols) for i in range(cols + 1))
        y_edges = tuple(round(j * height_px / rows) for j in range(rows + 1))
        crop_x = crop_y = 0
    else:
        tile_w_mm, tile_h_mm = tile_width_mm, nominal_h_mm
        tw, th = mm_to_px(tile_w_mm, dpi), mm_to_px(tile_h_mm, dpi)
        cols = math.ceil(width_px / tw)
        rows = math.ceil(height_px / th)
        x_edges = tuple(i * tw for i in range(cols + 1))
        y_edges = tuple(j * th for j in range(rows + 1))
        crop_x = (x_edges[-1] - width_px) // 2
        crop_y = (y_edges[-1] - height_px) // 2

    tile_w_px = max(b - a for a, b in zip(x_edges, x_edges[1:], strict=False))
    tile_h_px = max(b - a for a, b in zip(y_edges, y_edges[1:], strict=False))
    return Layout(
        cols=cols,
        rows=rows,
        dpi=dpi,
        tile_w_mm=tile_w_mm,
        tile_h_mm=tile_h_mm,
        x_edges=x_edges,
        y_edges=y_edges,
        tile_w_px=tile_w_px,
        tile_h_px=tile_h_px,
        width_px=width_px,
        height_px=height_px,
        crop_x=crop_x,
        crop_y=crop_y,
        width_mm=width_mm,
        height_mm=height_mm,
    )


def shrink_layout(full: Layout, cols: int, rows: int) -> Layout:
    """A small test grid with exactly the cell size of ``full``.

    Tiles are prepared for one pixel size, so a test grid has to reuse it: the
    test wallpaper is just a ``cols`` x ``rows`` piece of the real one.
    """
    tw, th = full.tile_w_px, full.tile_h_px
    mm = MM_PER_INCH / full.dpi
    return Layout(
        cols=cols,
        rows=rows,
        dpi=full.dpi,
        tile_w_mm=tw * mm,
        tile_h_mm=th * mm,
        x_edges=tuple(i * tw for i in range(cols + 1)),
        y_edges=tuple(j * th for j in range(rows + 1)),
        tile_w_px=tw,
        tile_h_px=th,
        width_px=cols * tw,
        height_px=rows * th,
        crop_x=0,
        crop_y=0,
        width_mm=cols * tw * mm,
        height_mm=rows * th * mm,
    )


@dataclass(frozen=True)
class TargetCrop:
    """Which part of a target image becomes the mosaic.

    The centre in fractions of the image and the zoom relative to the largest
    crop of the grid's aspect that fits, so a crop survives another wallpaper
    size or aspect: the subject stays in the middle, the frame takes the new shape.
    """

    cx: float = 0.5
    cy: float = 0.5
    zoom: float = 1.0

    @property
    def is_default(self) -> bool:
        return (self.cx, self.cy, self.zoom) == (0.5, 0.5, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {"center": [self.cx, self.cy], "zoom": self.zoom}

    @classmethod
    def parse(cls, value: Any, name: str) -> TargetCrop:
        """A crop as config.yaml or a request holds it: ``{center: [x, y], zoom: z}``.

        Raises ValueError naming ``name`` for anything else.
        """
        if not isinstance(value, dict):
            raise ValueError(f"crop of {name} must be a mapping with center and zoom")
        unknown = set(value) - {"center", "zoom"}
        if unknown:
            raise ValueError(f"crop of {name}: unknown key(s) {', '.join(sorted(unknown))}")
        center = value.get("center", [0.5, 0.5])
        zoom = value.get("zoom", 1.0)
        if (
            not isinstance(center, (list, tuple))
            or len(center) != 2
            or not all(_is_number(v) and 0 <= v <= 1 for v in center)
        ):
            raise ValueError(f"crop of {name}: center must be two numbers from 0 to 1")
        if not _is_number(zoom) or not 1 <= zoom <= MAX_CROP_ZOOM:
            raise ValueError(f"crop of {name}: zoom must be from 1 to {MAX_CROP_ZOOM:g}")
        return cls(float(center[0]), float(center[1]), float(zoom))


# Far beyond what any target allows: the real limit depends on the image and the
# grid (``matching.max_zoom``) and is applied when the crop is used.
MAX_CROP_ZOOM = 100.0


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class Source:
    name: str
    slug: str
    path: Path
    options: dict[str, Any]
    kind: str = "film"  # film | photos
    # A switched-off film stays in the library (extract, prepare, index) but is
    # left out of the mosaic (render, coverage, the page's matching).
    enabled: bool = True

    @property
    def is_photos(self) -> bool:
        return self.kind == "photos"


class Config:
    def __init__(
        self,
        data: dict[str, Any],
        base_dir: Path,
        project: str | None = None,
        films_off: list[str] | tuple[str, ...] = (),
        path: Path | None = None,
        active: str | None = None,
    ):
        self.data = data
        self.base_dir = base_dir
        # The project these values come from (None: a config built in code), the
        # one config.yaml names, and config.yaml itself.
        self.project = project
        self.active = active
        self.path = path
        if not isinstance(films_off, (list, tuple)) or not all(
            isinstance(f, str) for f in films_off
        ):
            raise SystemExit("films_off must be a list of film names")
        self.films_off = frozenset(films_off)

    @classmethod
    def load(cls, path: str | Path, project: str | None = None) -> Config:
        """config.yaml plus a project: the one given, else the one it names.

        A config.yaml from before projects (no ``project:``) is migrated first.
        """
        path = Path(path).expanduser().resolve()
        raw = _read_yaml(path)
        if "project" not in raw:
            migrate_config(path)
            raw = _read_yaml(path)
        stray = [k for k in PROJECT_KEYS if k in raw]
        if stray:
            raise SystemExit(
                f"{', '.join(stray)} in {path.name} belong to a project: move them into "
                f"{PROJECTS_DIR}/{raw['project']}.yaml"
            )
        active = str(raw["project"])
        slug = project or active
        try:
            ppath = project_path(path.parent, slug)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if not ppath.is_file():
            known = ", ".join(list_projects(path.parent)) or "none"
            raise SystemExit(f"no project {slug!r} ({ppath} is missing); projects: {known}")
        praw = _read_yaml(ppath)
        unknown = [k for k in praw if k not in PROJECT_KEYS]
        if unknown:
            raise SystemExit(
                f"{', '.join(unknown)} in {ppath.name} belong to config.yaml, not a project"
            )
        films_off = praw.pop("films_off", None) or []
        data = _merge(_merge(DEFAULTS, raw), praw)
        return cls(data, path.parent, slug, films_off, path, active)

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path) -> Config:
        """Library and project values in one mapping, without files: for tests and tools."""
        data = dict(data)
        films_off = data.pop("films_off", None) or []
        return cls(_merge(DEFAULTS, data), base_dir, films_off=films_off)

    @property
    def project_path(self) -> Path:
        if self.project is None:
            raise ValueError("this configuration has no project file")
        return project_path(self.base_dir, self.project)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def resolve(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def work_dir(self) -> Path:
        return self.resolve(self.data["paths"]["work_dir"])

    @property
    def output_root(self) -> Path:
        """``paths.output_dir``: the folder that holds every project's own."""
        return self.resolve(self.data["paths"]["output_dir"])

    @property
    def output_dir(self) -> Path:
        """Where this project's results go: its own folder, so projects never mix."""
        return self.output_root / self.project if self.project else self.output_root

    def frames_dir(self, slug: str) -> Path:
        return self.work_dir / "frames" / slug

    def tiles_dir(self, slug: str) -> Path:
        return self.work_dir / "tiles" / slug

    @property
    def photos_dir(self) -> Path:
        """The one folder photos are read from: fixed in the config, never from the page."""
        return self.resolve(self.data["paths"]["photos_dir"])

    @property
    def catalog_dirs(self) -> list[Path]:
        """``paths.catalog_dirs``: folders of candidate films for ``mosaic catalog``.

        One folder may be given as a plain string; an empty entry is refused.
        """
        value = self.data["paths"].get("catalog_dirs") or []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise SystemExit("paths.catalog_dirs must be a folder or a list of folders")
        return [self.resolve(v) for v in value]

    @property
    def photos_enabled(self) -> bool:
        """Whether this project puts the photos into its mosaic."""
        return bool(self.data["photos"]["enabled"])

    @property
    def photos_in_library(self) -> bool:
        """The photos are a source once a project switches them on, and stay one
        while their tiles are prepared, so another project can switch them live."""
        return self.photos_enabled or (self.tiles_dir(PHOTOS_SLUG) / "tiles.csv").exists()

    @property
    def index_dir(self) -> Path:
        return self.work_dir / "index"

    @property
    def aspect(self) -> float:
        return parse_aspect(self.data["tile"]["aspect"])

    def layout(self, grid_override: tuple[int, int] | None = None) -> Layout:
        w, t = self.data["wallpaper"], self.data["tile"]
        full = compute_layout(
            float(w["width_mm"]),
            float(w["height_mm"]),
            float(w["dpi"]),
            float(t["width_mm"]),
            self.aspect,
            t.get("fit", "exact"),
        )
        return shrink_layout(full, *grid_override) if grid_override else full

    def sources(self, only: list[str] | None = None) -> list[Source]:
        """Every source of the library, those this project switches off included."""
        out = []
        for n, entry in enumerate(self.data["sources"] or [], start=1):
            if isinstance(entry, str):
                entry = {"path": entry}
            # Also what an editor leaves halfway through adding a film: refused like
            # every config error, so the settings page waits for the next save.
            if not isinstance(entry, dict) or not entry.get("path"):
                raise SystemExit(f"source {n} in sources needs a path: {entry!r}")
            path = self.resolve(entry["path"])
            name = entry.get("name") or path.stem
            slug = slugify(name)
            if slug == PHOTOS_SLUG:
                raise SystemExit(f"the source name {name!r} is taken by the photo folder")
            if "enabled" in entry:
                raise SystemExit(
                    f"[{slug}] 'enabled' is a project setting now: list the film under "
                    "films_off in the project file instead"
                )
            if only and slug not in only and name not in only:
                continue
            opts = {k: v for k, v in entry.items() if k not in ("name", "path")}
            on = name not in self.films_off and slug not in self.films_off
            out.append(Source(name=name, slug=slug, path=path, options=opts, enabled=on))
        if self.photos_in_library and (not only or PHOTOS_SLUG in only or PHOTOS_NAME in only):
            out.append(
                Source(PHOTOS_NAME, PHOTOS_SLUG, self.photos_dir, {}, kind="photos",
                       enabled=self.photos_enabled)
            )  # fmt: skip
        if only and not out:
            raise SystemExit(f"no source matches {only}")
        return out

    @property
    def target_dir(self) -> Path:
        """The one folder of target images, shared by every project."""
        return self.resolve(self.data["paths"]["target_dir"])

    @property
    def target_crops(self) -> dict[str, TargetCrop]:
        """The chosen crop of every target in the target folder that has one, by file name."""
        raw = self.data["render"].get("target_crops") or {}
        if not isinstance(raw, dict):
            raise SystemExit("render.target_crops must map a target's file name to its crop")
        try:
            return {str(name): TargetCrop.parse(v, str(name)) for name, v in raw.items()}
        except ValueError as exc:
            raise SystemExit(f"render.target_crops: {exc}") from exc

    def target_crop(self, path: Path) -> TargetCrop:
        """The crop of a target image; centred at full size unless the folder's entry says so.

        Only a file in the target folder is looked up, by its name: a target
        elsewhere (``--target``) has no entry.
        """
        path = Path(path).resolve()
        if path.parent != self.target_dir.resolve():
            return TargetCrop()
        return self.target_crops.get(path.name, TargetCrop())

    def mosaic_sources(self) -> list[Source]:
        """The sources whose tiles go into this project's mosaic: every one not
        switched off, the photos only when the project switches them on."""
        return [src for src in self.sources() if src.enabled]

    def extract_options(self, source: Source) -> dict[str, Any]:
        """Global extract settings with the source's own overrides on top."""
        return {**self.data["extract"], **source.options}


def describe_layout(layout: Layout) -> str:
    lines = [
        f"grid           {layout.cols} x {layout.rows} = {layout.cells} tiles",
        f"tile           {layout.tile_w_mm:.2f} x {layout.tile_h_mm:.2f} mm"
        f"  ->  {layout.tile_w_px} x {layout.tile_h_px} px",
        f"wallpaper      {layout.width_mm:.0f} x {layout.height_mm:.0f} mm"
        f"  ->  {layout.width_px} x {layout.height_px} px ({layout.megapixels:.0f} MP)"
        f" at {layout.dpi:g} dpi",
    ]
    if layout.crop_x or layout.crop_y:
        lines.append(
            f"grid canvas    {layout.grid_w_px} x {layout.grid_h_px} px, "
            f"cropped by {layout.crop_x} / {layout.crop_y} px per side"
        )
    return "\n".join(lines)


def _yaml_rt():
    from ruamel.yaml import YAML

    yaml_rt = YAML()
    yaml_rt.preserve_quotes = True
    yaml_rt.indent(mapping=2, sequence=4, offset=2)  # the style of config.example.yaml
    yaml_rt.width = 4096  # a long path stays on one line instead of folding onto the next
    # Round-trip mode writes None as an empty value; "null" says "unlimited" plainly.
    yaml_rt.representer.add_representer(
        type(None), lambda r, _: r.represent_scalar("tag:yaml.org,2002:null", "null")
    )
    return yaml_rt


def _dump(yaml_rt: Any, doc: Any, path: Path) -> None:
    """Write beside and rename into place: a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        yaml_rt.dump(doc, fh)
    fileops.replace(tmp, path)


def migrate_config(path: str | Path) -> None:
    """Move the mosaic's values of a config.yaml from before projects into
    ``projects/default.yaml`` and name that project in config.yaml.

    Goes through ruamel.yaml, so the comments travel with their values. A source's
    ``enabled: false`` becomes the project's ``films_off``. A target outside
    ``targets/`` keeps its folder as the shared target folder.
    """
    from ruamel.yaml.comments import CommentedMap

    path = Path(path)
    yaml_rt = _yaml_rt()
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    if doc is None:
        doc = CommentedMap()
    if not isinstance(doc, dict):
        raise SystemExit(f"{path} must hold a mapping of settings")
    if "project" in doc:
        return
    target = project_path(path.parent, DEFAULT_PROJECT)
    if target.exists():
        raise SystemExit(
            f"{path.name} names no project but {target} exists: "
            f"add 'project: {DEFAULT_PROJECT}' to {path.name}"
        )
    project = CommentedMap()
    for key in PROJECT_KEYS:
        if key in doc:
            project[key] = doc.pop(key)
    off = []
    for entry in doc.get("sources") or []:
        if isinstance(entry, dict) and "enabled" in entry:
            if entry["enabled"] is False:
                off.append(entry.get("name") or Path(str(entry["path"])).expanduser().stem)
            del entry["enabled"]
    if off:
        project["films_off"] = off
    current = (project.get("render") or {}).get("target")
    if current:
        folder = Path(str(current)).expanduser()
        folder = (folder if folder.is_absolute() else path.parent / folder).resolve().parent
        if folder != (path.parent / "targets").resolve():
            try:
                value = folder.relative_to(path.parent.resolve()).as_posix()
            except ValueError:
                value = folder.as_posix()
            if not isinstance(doc.get("paths"), dict):
                doc["paths"] = CommentedMap()
            doc["paths"]["target_dir"] = value
    doc.insert(0, "project", DEFAULT_PROJECT)
    backup = path.with_name(path.name + ".pre-projects")
    if not backup.exists():  # the file as it was, to go back to an older version
        backup.write_bytes(path.read_bytes())
    target.parent.mkdir(parents=True, exist_ok=True)
    _dump(yaml_rt, project, target)  # first: config.yaml must never name a missing file
    _dump(yaml_rt, doc, path)
    print(
        f"projects: the mosaic's settings moved from {path.name} into {target} "
        f"(the old file is kept as {backup.name})"
    )


def save_project_choice(path: str | Path, slug: str) -> list[str]:
    """Name the active project in config.yaml."""
    return save_values(path, {"project": slug})


def save_values(path: str | Path, updates: dict[str, Any]) -> list[str]:
    """Write ``{"render.tint": 0.2, ...}`` into a YAML config, keeping its comments.

    PyYAML would drop every comment, so this goes through ruamel.yaml's round-trip
    mode: only the named values change, missing sections are created. Returns the
    keys whose value actually changed.
    """
    from ruamel.yaml.comments import CommentedMap

    yaml_rt = _yaml_rt()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    if doc is None:
        doc = CommentedMap()
    changed = []
    for dotted, value in updates.items():
        *parents, leaf = dotted.split(".")
        node = doc
        for key in parents:
            if not isinstance(node.get(key), dict):
                node[key] = CommentedMap()
            node = node[key]
        if leaf not in node or node[leaf] != value:
            node[leaf] = value
            changed.append(dotted)
    if changed:
        _dump(yaml_rt, doc, path)
    return changed


def save_settings(cfg: Config, updates: dict[str, Any]) -> list[str]:
    """Write dotted keys where they belong: a project's into its file, the rest
    into config.yaml."""
    project = {k: v for k, v in updates.items() if k.split(".")[0] in PROJECT_KEYS}
    library = {k: v for k, v in updates.items() if k not in project}
    changed = []
    if library:
        if cfg.path is None:
            raise ValueError("this configuration has no file")
        changed += save_values(cfg.path, library)
    if project:
        changed += save_values(cfg.project_path, project)
    return changed


def save_films_off(path: str | Path, films: list[Source], on: set[str]) -> list[str]:
    """Write which films a project leaves out of its mosaic, keeping its comments.

    ``films`` are the library's films in their order, ``on`` the slugs in the
    mosaic. The project lists the others by name under ``films_off``, so a film
    added to the library later is in every project. Returns ``films.<slug>`` for
    every film whose state changed.
    """
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    yaml_rt = _yaml_rt()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    if doc is None:
        doc = CommentedMap()
    old = {str(v) for v in (doc.get("films_off") or [])}
    was_off = {f.slug for f in films if f.name in old or f.slug in old}
    now_off = [f for f in films if f.slug not in on]
    changed = [f"films.{f.slug}" for f in films if (f.slug in was_off) != (f.slug not in on)]
    if not changed:
        return []
    # A name that is no film of the library (yet) stays: it may be one being added.
    known = {f.name for f in films} | {f.slug for f in films}
    unknown = [str(v) for v in (doc.get("films_off") or []) if str(v) not in known]
    names = [f.name for f in now_off] + unknown
    if names:
        doc["films_off"] = CommentedSeq(names)
    else:
        doc.pop("films_off", None)
    _dump(yaml_rt, doc, path)
    return changed


def add_sources(path: str | Path, films: list[tuple[str, Path]]) -> None:
    """Append films to ``sources`` of config.yaml as ``name``/``path``, keeping its comments."""
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    yaml_rt = _yaml_rt()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    if doc is None:
        doc = CommentedMap()
    if not isinstance(doc.get("sources"), list):
        doc["sources"] = CommentedSeq()
    for name, film in films:
        doc["sources"].append(CommentedMap([("name", name), ("path", film.as_posix())]))
    _dump(yaml_rt, doc, path)


def remove_sources(path: str | Path, names: list[str]) -> None:
    """Take the sources of these names out of config.yaml again, keeping its comments."""
    yaml_rt = _yaml_rt()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    sources = doc.get("sources") if doc else None
    if not isinstance(sources, list):
        return
    keep = [e for e in sources if not (isinstance(e, dict) and e.get("name") in names)]
    if len(keep) != len(sources):
        sources[:] = keep
        _dump(yaml_rt, doc, path)


def edit_films_off(
    path: str | Path, add: list[str] | None = None, remove: list[str] | None = None
) -> list[str]:
    """Add names to a project's ``films_off`` and take others off it, keeping comments.

    Returns the names it added: the ones not listed already, for undoing exactly
    those. The list is dropped when it ends up empty.
    """
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    yaml_rt = _yaml_rt()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    if doc is None:
        doc = CommentedMap()
    old = [str(v) for v in (doc.get("films_off") or [])]
    added = [n for n in add or [] if n not in old]
    names = [n for n in old if n not in (remove or [])] + added
    if names == old:
        return []
    if names:
        doc["films_off"] = CommentedSeq(names)
    else:
        doc.pop("films_off", None)
    _dump(yaml_rt, doc, path)
    return added


def save_target_crops(path: str | Path, crops: dict[str, TargetCrop | None]) -> list[str]:
    """Set or remove the crop of target images in a project file, keeping its comments.

    ``crops`` maps a target's file name to its crop; None or the centred full-size
    crop removes the entry, which means the same. File names hold dots, so they
    cannot go through the dotted keys of ``save_values``. An entry is written in
    flow style, one line per target. Returns ``render.target_crops.<name>`` for
    every entry that changed.
    """
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    yaml_rt = _yaml_rt()
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    if doc is None:
        doc = CommentedMap()
    if not isinstance(doc.get("render"), dict):
        doc["render"] = CommentedMap()
    render = doc["render"]
    entries = render.get("target_crops")
    if not isinstance(entries, dict):
        entries = CommentedMap()
    changed = []
    for name, crop in crops.items():
        old = entries.get(name)
        try:
            old_crop = TargetCrop.parse(old, name) if old is not None else None
        except ValueError:
            old_crop = None  # a broken entry is replaced
        if crop is not None:  # as precise as the page can place it, and as written
            crop = TargetCrop(round(crop.cx, 4), round(crop.cy, 4), round(crop.zoom, 3))
        new = None if crop is None or crop.is_default else crop
        if old is None and new is None:
            continue
        if new is None:
            del entries[name]
        elif old_crop != new or old is None:
            center = CommentedSeq([new.cx, new.cy])
            center.fa.set_flow_style()
            entry = CommentedMap(center=center, zoom=new.zoom)
            entry.fa.set_flow_style()
            entries[name] = entry
        else:
            continue
        changed.append(f"render.target_crops.{name}")
    if changed:
        if entries:
            render["target_crops"] = entries
        else:
            render.pop("target_crops", None)
        _dump(yaml_rt, doc, path)
    return changed
