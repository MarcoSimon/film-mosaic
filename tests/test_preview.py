import numpy as np
import pytest
from PIL import Image

from mosaic import coverage
from mosaic.config import compute_layout
from mosaic.matching import load_target
from mosaic.preview import render_preview, thumb_size


class _Thumbs:
    def __init__(self, size):
        self.size = size

    def get(self, i):
        return np.zeros((self.size[1], self.size[0], 3), np.uint8)


class _Target:
    def __init__(self, layout):
        self.grid_rgb = np.zeros((layout.rows, layout.cols, 2, 2, 3), np.uint8)


class _Assignment:
    def __init__(self, layout):
        self.tiles = np.zeros((layout.rows, layout.cols), int)


FORMATS = pytest.mark.parametrize(
    ("width_mm", "height_mm", "tile_mm", "aspect"),
    [
        (4000, 2700, 40, 16 / 9),  # landscape, small cells: the worst rounding
        (2700, 4000, 60, 4 / 3),  # portrait
        (6000, 2800, 40, 2.39),  # wide, cells only a few pixels high
        (2000, 2000, 120, 16 / 9),  # square, large cells
        (1200, 3000, 80, 2.39),  # crop mode overshoots the most here
    ],
)
FITS = pytest.mark.parametrize("fit", ["exact", "crop"])


@FITS
@FORMATS
def test_preview_keeps_the_wallpaper_aspect(fit, width_mm, height_mm, tile_mm, aspect):
    layout = compute_layout(width_mm, height_mm, 150, tile_mm, aspect, fit)
    thumbs = _Thumbs(thumb_size(layout, 2400))
    img = render_preview(layout, _Target(layout), _Assignment(layout), thumbs, 0.0)
    assert img.height == pytest.approx(img.width * layout.height_px / layout.width_px, abs=1)


@FITS
@FORMATS
def test_heatmap_has_the_wallpaper_shape(
    fit, width_mm, height_mm, tile_mm, aspect, tmp_path, monkeypatch
):
    layout = compute_layout(width_mm, height_mm, 150, tile_mm, aspect, fit)
    Image.new("RGB", (1600, 1200), "gray").save(tmp_path / "t.jpg")
    target = load_target(tmp_path / "t.jpg", layout, 2)
    monkeypatch.setattr(coverage, "_with_legend", lambda img, vmax: img)  # the map alone
    values = np.zeros((layout.rows, layout.cols))
    img = coverage.heatmap(target, layout, values, 10.0, 0.5, 1200)
    assert img.width == pytest.approx(1200, abs=1)
    assert img.height == pytest.approx(img.width * layout.height_px / layout.width_px, abs=1)
