"""A small, in-memory rendering of the mosaic for the settings UI.

Unlike :func:`mosaic.render.assemble`, which places full-size tiles into a
memory-mapped canvas of several hundred megapixels, this scales every tile down
once to a thumbnail of a few dozen pixels and keeps the thumbnails in RAM. A
preview of the whole wallpaper is then a matter of pasting them, so it can be
redrawn after every change of a setting.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .config import Layout
from .index import TileIndex
from .matching import Assignment, Target
from .render import tint_tile


def thumb_size(layout: Layout, width_px: int) -> tuple[int, int]:
    """Cell size in the preview: ``width_px`` wide over all columns, tile aspect kept."""
    cw = max(4, width_px // layout.cols)
    ch = max(4, round(cw * layout.tile_h_px / layout.tile_w_px))
    return cw, ch


class Thumbnails:
    """Every library tile at preview size, decoded once on first use."""

    def __init__(self, index: TileIndex, size: tuple[int, int]):
        self.index = index
        self.size = size
        self.data: dict[int, np.ndarray] = {}

    def get(self, i: int) -> np.ndarray:
        arr = self.data.get(i)
        if arr is None:
            with Image.open(self.index.paths[i]) as im:
                im.draft("RGB", self.size)  # JPEG: decode at 1/2, 1/4 or 1/8 scale
                small = im.convert("RGB").resize(self.size, Image.Resampling.BOX)
            arr = self.data[i] = np.asarray(small)
        return arr


def render_preview(
    layout: Layout,
    target: Target,
    assignment: Assignment,
    thumbs: Thumbnails,
    tint: float,
) -> Image.Image:
    """The mosaic at thumbnail scale, cropped like the real wallpaper.

    Every cell gets the same size here; the 0-1 px differences of ``exact`` mode
    and the exact crop of ``crop`` mode only matter at full resolution.

    A preview cell is only some ten pixels wide, so rounding its height to whole
    pixels changes its aspect by several percent, and that error adds up over
    every row. The finished image is therefore scaled to the wallpaper's own
    aspect at the end, which shifts each cell by a fraction of a pixel.
    """
    cw, ch = thumbs.size
    canvas = np.empty((layout.rows * ch, layout.cols * cw, 3), dtype=np.uint8)
    for r in range(layout.rows):
        for c in range(layout.cols):
            tile = thumbs.get(int(assignment.tiles[r, c]))
            canvas[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = tint_tile(
                tile, target.grid_rgb[r, c], tint
            )
    img = Image.fromarray(canvas)
    if layout.crop_x or layout.crop_y:
        sx, sy = cw / layout.tile_w_px, ch / layout.tile_h_px
        x0, y0 = round(layout.crop_x * sx), round(layout.crop_y * sy)
        img = img.crop(
            (x0, y0, x0 + round(layout.width_px * sx), y0 + round(layout.height_px * sy))
        )
    height = max(1, round(img.width * layout.height_px / layout.width_px))
    if height != img.height:
        img = img.resize((img.width, height), Image.Resampling.BILINEAR)
    return img
