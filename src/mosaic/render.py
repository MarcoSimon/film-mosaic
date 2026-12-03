"""Step 4: render the mosaic and every print output from it.

The full canvas (~350 MP, ~1 GB RGB) is assembled row by row into a memory-mapped
raw file, so only one row of tiles is ever held in RAM. libvips then streams
from that file into the TIFF, the strips, the preview and the proof.
"""

from __future__ import annotations

import csv
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyvips
from PIL import Image
from scipy.ndimage import zoom
from tqdm import tqdm

from .config import MM_PER_INCH, Config, Layout, mm_to_px
from .index import TileIndex
from .matching import Assignment, Target


class TileCache:
    """Small LRU cache of decoded tiles; repeated tiles are read from disk once."""

    def __init__(self, size: int):
        self.size = size
        self.data: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, i: int, path: Path) -> np.ndarray:
        if i in self.data:
            self.data.move_to_end(i)
            return self.data[i]
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"))
        self.data[i] = arr
        if len(self.data) > self.size:
            self.data.popitem(last=False)
        return arr


def tint_tile(tile: np.ndarray, target_grid: np.ndarray, strength: float) -> np.ndarray:
    """Shift the tile's local colour part of the way towards the target cell.

    The difference between the target's g x g colour raster and the tile's own
    raster is scaled by ``strength`` and smoothly upsampled, so the tile keeps
    all its detail and contrast and only its colour cast moves.
    """
    if strength <= 0:
        return tile
    g = target_grid.shape[0]
    h, w = tile.shape[:2]
    own = np.asarray(Image.fromarray(tile).resize((g, g), Image.Resampling.BOX), dtype=np.float32)
    diff = (target_grid.astype(np.float32) - own) * strength
    offset = zoom(diff, (h / g, w / g, 1), order=1, mode="nearest", grid_mode=True)
    return np.clip(tile.astype(np.float32) + offset[:h, :w], 0, 255).astype(np.uint8)


def _fit_cell(tile: np.ndarray, w: int, h: int) -> np.ndarray:
    """Centre-crop a prepared tile to its cell, which may be a pixel smaller."""
    th, tw = tile.shape[:2]
    y0, x0 = (th - h) // 2, (tw - w) // 2
    return tile[y0 : y0 + h, x0 : x0 + w]


def assemble(
    raw_path: Path,
    layout: Layout,
    target: Target,
    index: TileIndex,
    assignment: Assignment,
    tint: float,
    cache_size: int,
) -> None:
    gw, gh = layout.grid_w_px, layout.grid_h_px
    canvas = np.memmap(raw_path, dtype=np.uint8, mode="w+", shape=(gh, gw, 3))
    cache = TileCache(cache_size)
    xe, ye = layout.x_edges, layout.y_edges
    for r in tqdm(range(layout.rows), desc="rendering", unit="row"):
        band = np.empty((ye[r + 1] - ye[r], gw, 3), dtype=np.uint8)
        for c in range(layout.cols):
            t = int(assignment.tiles[r, c])
            tile = cache.get(t, index.paths[t])
            tile = tint_tile(tile, target.grid_rgb[r, c], tint)
            band[:, xe[c] : xe[c + 1]] = _fit_cell(tile, xe[c + 1] - xe[c], ye[r + 1] - ye[r])
        canvas[ye[r] : ye[r + 1]] = band
    canvas.flush()
    del canvas


def open_canvas(raw_path: Path, layout: Layout) -> pyvips.Image:
    img = pyvips.Image.rawload(str(raw_path), layout.grid_w_px, layout.grid_h_px, 3)
    ppm = layout.dpi / MM_PER_INCH  # libvips stores resolution in pixels per mm
    img = img.copy(interpretation="srgb", xres=ppm, yres=ppm)
    if layout.crop_x or layout.crop_y:
        img = img.crop(layout.crop_x, layout.crop_y, layout.width_px, layout.height_px)
    return img


def save_tiff(img: pyvips.Image, path: Path, tcfg: dict) -> None:
    img.tiffsave(
        str(path),
        compression=tcfg.get("compression", "lzw"),
        predictor=tcfg.get("predictor", "horizontal"),
        resunit="inch",
        bigtiff=img.width * img.height * img.bands > 3_900_000_000,
    )


def strip_ranges(
    width_px: int, width_mm: float, dpi: float, strip_mm: float
) -> list[tuple[int, int]]:
    """Pixel x-ranges of the wallpaper strips, without overlap or bleed."""
    n = max(1, math.ceil(width_mm / strip_mm - 1e-9))
    edges = [min(width_px, mm_to_px(i * strip_mm, dpi)) for i in range(n)] + [width_px]
    return [(a, b) for a, b in zip(edges, edges[1:], strict=False) if b > a]


def save_strips(
    img: pyvips.Image, layout: Layout, scfg: dict, tcfg: dict, out_dir: Path
) -> list[Path]:
    dpi = layout.dpi
    overlap = mm_to_px(float(scfg["overlap_mm"]), dpi)
    bleed = mm_to_px(float(scfg["bleed_mm"]), dpi)
    ranges = strip_ranges(img.width, layout.width_mm, dpi, float(scfg["width_mm"]))
    src = (
        img.embed(bleed, bleed, img.width + 2 * bleed, img.height + 2 * bleed, extend="mirror")
        if bleed
        else img
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("strip_*.tif*"):
        old.unlink()
    paths = []
    for i, (a, b) in enumerate(tqdm(ranges, desc="strips", unit="strip"), start=1):
        x0 = a  # in bleed-shifted coordinates: a - bleed + bleed
        x1 = min(b + overlap, img.width) + 2 * bleed
        strip = src.crop(x0, 0, x1 - x0, img.height + 2 * bleed)
        p = out_dir / f"strip_{i:02d}_of_{len(ranges):02d}.tif"
        save_tiff(strip, p, tcfg)
        paths.append(p)
    return paths


def save_preview(img: pyvips.Image, path: Path, pcfg: dict) -> None:
    scale = min(1.0, int(pcfg["max_width_px"]) / img.width)
    img.resize(scale, kernel="lanczos3").jpegsave(str(path), Q=int(pcfg["quality"]), strip=True)


def save_proof(img: pyvips.Image, layout: Layout, pcfg: dict, out_dir: Path) -> tuple[Path, str]:
    w = min(img.width, mm_to_px(float(pcfg["width_mm"]), layout.dpi))
    h = min(img.height, mm_to_px(float(pcfg["height_mm"]), layout.dpi))
    fx, fy = pcfg["center"]
    x = int(round(min(max(fx * img.width - w / 2, 0), img.width - w)))
    y = int(round(min(max(fy * img.height - h / 2, 0), img.height - h)))
    crop = img.crop(x, y, w, h)
    tif = out_dir / "proof.tif"
    save_tiff(crop, tif, {})
    # A PDF prints at exactly the right size from any viewer at 100 %.
    arr = np.ndarray(buffer=crop.write_to_memory(), dtype=np.uint8, shape=(h, w, 3))
    Image.fromarray(arr).save(out_dir / "proof.pdf", resolution=layout.dpi)
    mm = MM_PER_INCH / layout.dpi
    where = (
        f"{x * mm:.0f}-{(x + w) * mm:.0f} mm from left, {y * mm:.0f}-{(y + h) * mm:.0f} mm from top"
    )
    return tif, where


def write_placement(
    path: Path, layout: Layout, index: TileIndex, a: Assignment, strips: list[tuple[int, int]]
) -> None:
    mm = MM_PER_INCH / layout.dpi
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["row", "col", "x_mm", "y_mm", "strip", "film", "timestamp_s", "timecode",
             "tile", "delta_e"]
        )  # fmt: skip
        for r in range(layout.rows):
            for c in range(layout.cols):
                t = int(a.tiles[r, c])
                x = layout.x_edges[c] - layout.crop_x
                y = layout.y_edges[r] - layout.crop_y
                cx = x + (layout.x_edges[c + 1] - layout.x_edges[c]) / 2
                strip = next((i for i, (s0, s1) in enumerate(strips, 1) if s0 <= cx < s1), 0)
                w.writerow(
                    [
                        r + 1, c + 1, f"{x * mm:.1f}", f"{y * mm:.1f}", strip,
                        index.films[t], f"{index.timestamps[t]:.3f}", index.timecodes[t],
                        f"{index.paths[t].parent.name}/{index.paths[t].name}",
                        f"{a.delta[r, c]:.1f}",
                    ]
                )  # fmt: skip


def render(
    cfg: Config,
    layout: Layout,
    target: Target,
    index: TileIndex,
    assignment: Assignment,
    out_dir: Path,
    keep_raw: bool = False,
) -> None:
    rcfg = cfg["render"]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = cfg.work_dir / "render" / "canvas.raw"
    raw.parent.mkdir(parents=True, exist_ok=True)
    assemble(raw, layout, target, index, assignment, float(rcfg["tint"]), int(rcfg["tile_cache"]))

    img = open_canvas(raw, layout)
    steps = tqdm(total=4, desc="writing outputs", unit="file")
    save_tiff(img, out_dir / "mosaic.tif", rcfg["tiff"])
    steps.update()
    strips = save_strips(img, layout, rcfg["strips"], rcfg["tiff"], out_dir / "strips")
    steps.update()
    save_preview(img, out_dir / "preview.jpg", rcfg["preview"])
    steps.update()
    _, proof_where = save_proof(img, layout, rcfg["proof"], out_dir)
    steps.update()
    steps.close()
    ranges = strip_ranges(img.width, layout.width_mm, layout.dpi, float(rcfg["strips"]["width_mm"]))
    write_placement(out_dir / "placement.csv", layout, index, assignment, ranges)
    del img
    if not keep_raw:
        # libvips' operation cache still holds the canvas open, and Windows cannot
        # delete an open file: empty the cache first.
        size = pyvips.cache_get_max()
        pyvips.cache_set_max(0)
        pyvips.cache_set_max(size)
        raw.unlink(missing_ok=True)

    print(f"mosaic         {out_dir / 'mosaic.tif'}  ({_size(out_dir / 'mosaic.tif')})")
    print(f"strips         {len(strips)} x {out_dir / 'strips'}")
    print(f"preview        {out_dir / 'preview.jpg'}")
    print(f"proof          {out_dir / 'proof.tif'} + proof.pdf  ({proof_where})")
    print(f"placement      {out_dir / 'placement.csv'}")


def _size(p: Path) -> str:
    return f"{p.stat().st_size / 1e6:.0f} MB"
