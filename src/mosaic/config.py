"""Configuration loading and every value derived from it.

Nothing about the grid, pixel sizes or strips is hard-coded: it all follows from
the wallpaper size, the print resolution and the nominal tile width/aspect.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

MM_PER_INCH = 25.4

DEFAULTS: dict[str, Any] = {
    "paths": {"work_dir": "work", "output_dir": "output", "photos_dir": "photos"},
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
    def __init__(self, data: dict[str, Any], base_dir: Path):
        self.data = data
        self.base_dir = base_dir

    @classmethod
    def load(cls, path: str | Path) -> Config:
        path = Path(path).expanduser().resolve()
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(_merge(DEFAULTS, raw), path.parent)

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path) -> Config:
        return cls(_merge(DEFAULTS, data), base_dir)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def resolve(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def work_dir(self) -> Path:
        return self.resolve(self.data["paths"]["work_dir"])

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.data["paths"]["output_dir"])

    def frames_dir(self, slug: str) -> Path:
        return self.work_dir / "frames" / slug

    def tiles_dir(self, slug: str) -> Path:
        return self.work_dir / "tiles" / slug

    @property
    def photos_dir(self) -> Path:
        """The one folder photos are read from: fixed in the config, never from the page."""
        return self.resolve(self.data["paths"]["photos_dir"])

    @property
    def photos_enabled(self) -> bool:
        return bool(self.data["photos"]["enabled"])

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
        """Every source of the library, switched-off films included."""
        out = []
        for entry in self.data["sources"]:
            if isinstance(entry, str):
                entry = {"path": entry}
            path = self.resolve(entry["path"])
            name = entry.get("name") or path.stem
            slug = slugify(name)
            if slug == PHOTOS_SLUG:
                raise SystemExit(f"the source name {name!r} is taken by the photo folder")
            if only and slug not in only and name not in only:
                continue
            enabled = entry.get("enabled", True)
            if not isinstance(enabled, bool):
                raise SystemExit(f"[{slug}] enabled must be true or false, got {enabled!r}")
            opts = {k: v for k, v in entry.items() if k not in ("name", "path", "enabled")}
            out.append(Source(name=name, slug=slug, path=path, options=opts, enabled=enabled))
        if self.photos_enabled and (not only or PHOTOS_SLUG in only or PHOTOS_NAME in only):
            out.append(Source(PHOTOS_NAME, PHOTOS_SLUG, self.photos_dir, {}, kind="photos"))
        if only and not out:
            raise SystemExit(f"no source matches {only}")
        return out

    @property
    def target_dir(self) -> Path:
        """The folder of the target images: that of ``render.target``, else ``targets/``."""
        current = self.data["render"]["target"]
        return self.resolve(current).parent if current else self.base_dir / "targets"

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
        """The sources whose tiles go into the mosaic: every one not switched off."""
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


def save_values(path: str | Path, updates: dict[str, Any]) -> list[str]:
    """Write ``{"render.tint": 0.2, ...}`` into a YAML config, keeping its comments.

    PyYAML would drop every comment, so this goes through ruamel.yaml's round-trip
    mode: only the named values change, missing sections are created. Returns the
    keys whose value actually changed.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap

    yaml_rt = YAML()
    yaml_rt.preserve_quotes = True
    yaml_rt.indent(mapping=2, sequence=4, offset=2)  # the style of config.example.yaml
    # Round-trip mode writes None as an empty value; "null" says "unlimited" plainly.
    yaml_rt.representer.add_representer(
        type(None), lambda r, _: r.represent_scalar("tag:yaml.org,2002:null", "null")
    )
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
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            yaml_rt.dump(doc, fh)
        tmp.replace(path)
    return changed


def save_sources_enabled(path: str | Path, states: dict[str, bool]) -> list[str]:
    """Switch films on or off in a YAML config, keeping its comments.

    ``states`` maps a source's slug to whether it goes into the mosaic. A film
    switched off gets ``enabled: false``; switched on again, an existing key is
    set to ``true`` rather than removed, so a comment next to it stays put. A
    source written as a bare path becomes a mapping only when it is switched off.
    Returns ``sources.<slug>.enabled`` for every film whose state changed.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap

    yaml_rt = YAML()
    yaml_rt.preserve_quotes = True
    yaml_rt.indent(mapping=2, sequence=4, offset=2)
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        doc = yaml_rt.load(fh)
    entries = (doc or {}).get("sources") or []
    changed = []
    for i, entry in enumerate(entries):
        mapping = entry if isinstance(entry, dict) else None
        p = mapping["path"] if mapping is not None else entry
        name = (mapping or {}).get("name") or Path(str(p)).expanduser().stem
        slug = slugify(name)
        if slug not in states:
            continue
        on = bool(states[slug])
        if (mapping or {}).get("enabled", True) == on:
            continue
        if mapping is None:
            mapping = entries[i] = CommentedMap(path=entry)
        mapping["enabled"] = on
        changed.append(f"sources.{slug}.enabled")
    if changed:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            yaml_rt.dump(doc, fh)
        tmp.replace(path)
    return changed


def save_target_crops(path: str | Path, crops: dict[str, TargetCrop | None]) -> list[str]:
    """Set or remove the crop of target images in a YAML config, keeping its comments.

    ``crops`` maps a target's file name to its crop; None or the centred full-size
    crop removes the entry, which means the same. File names hold dots, so they
    cannot go through the dotted keys of ``save_values``. An entry is written in
    flow style, one line per target. Returns ``render.target_crops.<name>`` for
    every entry that changed.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    yaml_rt = YAML()
    yaml_rt.preserve_quotes = True
    yaml_rt.indent(mapping=2, sequence=4, offset=2)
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
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            yaml_rt.dump(doc, fh)
        tmp.replace(path)
    return changed
