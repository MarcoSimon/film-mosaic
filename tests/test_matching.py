from pathlib import Path

import numpy as np
from PIL import Image

from mosaic.config import TargetCrop, compute_layout, shrink_layout
from mosaic.index import TileIndex
from mosaic.matching import Target, assign, effective_max_uses, load_target, max_zoom


def _index(n, dim=27, seed=0):
    rng = np.random.default_rng(seed)
    feats = rng.uniform(0, 100, (n, dim)).astype(np.float32)
    return TileIndex(
        features=feats,
        mean_lab=feats[:, :3],
        paths=[Path(f"{i}.jpg") for i in range(n)],
        films=["f"] * n,
        slugs=["f"] * n,
        timestamps=np.arange(n, dtype=float),
        timecodes=[""] * n,
        grid=3,
        tile_size=(10, 10),
    )


def _target(rows, cols, dim=27):
    feats = np.full((rows, cols, dim), 50, np.float32)  # every cell wants the same tile
    return Target(image=None, grid_rgb=None, features=feats)  # type: ignore[arg-type]


def test_effective_max_uses():
    assert effective_max_uses(None, 100, 10) is None
    assert effective_max_uses(3, 100, 10) == 10  # raised: 10 tiles x 3 < 100 cells
    assert effective_max_uses(20, 100, 10) == 20
    assert effective_max_uses(8, 4958, 2760) == 8  # independent of the library size
    assert effective_max_uses(8, 4958, 5000) == 8


def test_auto_is_rejected():
    import pytest

    with pytest.raises(SystemExit, match="number or null"):
        effective_max_uses("auto", 100, 10)


def test_use_limit_is_respected():
    a = assign(_target(10, 10), _index(30), max_uses=4, min_distance=0, candidates=8, seed=1)
    assert a.uses().max() <= 4
    assert (a.tiles >= 0).all()


def test_min_distance_is_respected():
    rows = cols = 12
    d = 3
    a = assign(_target(rows, cols), _index(200), None, min_distance=d, candidates=16, seed=2)
    for r in range(rows):
        for c in range(cols):
            win = a.tiles[max(0, r - d + 1) : r + d, max(0, c - d + 1) : c + d]
            assert (win == a.tiles[r, c]).sum() == 1, (r, c)
    assert "distance" not in a.relaxed


def test_rules_relax_when_infeasible():
    # 2 tiles cannot satisfy a distance of 5 on a 6x6 grid: the cells still get filled.
    a = assign(_target(6, 6), _index(2), None, min_distance=5, candidates=2, seed=3)
    assert (a.tiles >= 0).all()
    assert a.relaxed.get("distance", 0) > 0


def test_best_delta_is_lower_bound():
    a = assign(_target(8, 8), _index(20), 3, 2, 20, seed=4)
    assert (a.best_delta <= a.delta + 1e-4).all()


def test_shrunk_layout_for_matching():
    lay = shrink_layout(compute_layout(4000, 2500, 150, 60, 16 / 9), 5, 4)
    assert (lay.cols, lay.rows) == (5, 4)


def _quadrants(path, size=(800, 400)):
    """A target in four colours, one per quadrant, to see which part a crop takes."""
    w, h = size
    img = Image.new("RGB", size, (255, 0, 0))  # top left red
    img.paste((0, 255, 0), (w // 2, 0, w, h // 2))  # top right green
    img.paste((0, 0, 255), (0, h // 2, w // 2, h))  # bottom left blue
    img.paste((255, 255, 0), (w // 2, h // 2, w, h))  # bottom right yellow
    img.save(path)
    return path


def test_target_is_cut_where_the_crop_says(tmp_path):
    path = _quadrants(tmp_path / "t.png")
    layout = shrink_layout(compute_layout(300, 300, 100, 60, 1.0), 4, 4)  # square grid
    centred = load_target(path, layout, 2)
    assert centred.box == (200, 0, 600, 400) and centred.crop == TargetCrop()
    # Zoomed into the bottom right corner: only yellow.
    t = load_target(path, layout, 2, TargetCrop(1.0, 1.0, 2.0))
    assert t.box == (600, 200, 800, 400) and t.image.size == (200, 200)
    assert (t.grid_rgb.reshape(-1, 3) == (255, 255, 0)).all()
    # At full size the frame only moves sideways: left edge, red over blue.
    t = load_target(path, layout, 2, TargetCrop(0.0, 0.0, 1.0))
    assert t.box == (0, 0, 400, 400)
    assert (t.grid_rgb[0, 0].reshape(-1, 3) == (255, 0, 0)).all()
    assert (t.grid_rgb[-1, 0].reshape(-1, 3) == (0, 0, 255)).all()


def test_a_saved_crop_takes_the_shape_of_another_wall(tmp_path):
    path = _quadrants(tmp_path / "t.png")
    crop = TargetCrop(0.8, 0.5, 1.5)
    square = shrink_layout(compute_layout(300, 300, 100, 60, 1.0), 4, 4)
    wide = shrink_layout(compute_layout(300, 300, 100, 60, 1.0), 8, 2)  # 4:1
    a, b = load_target(path, square, 2, crop), load_target(path, wide, 2, crop)
    assert a.box == (506, 66, 773, 333)  # 400 px / 1.5 = 267 px, centred on x = 640
    # 4:1 at zoom 1.5 is 533 x 133 px: centred on x = 640 it would cross the right edge.
    assert b.box == (267, 133, 800, 266) and b.crop == crop


def test_zoom_is_limited_to_the_target_pixels_matching_samples(tmp_path):
    path = _quadrants(tmp_path / "t.png")
    layout = shrink_layout(compute_layout(300, 300, 100, 60, 1.0), 20, 20)
    # A 400 px square sampled at 20 cells x 4 px = 80 px: at most 5x.
    assert max_zoom((800, 400), layout, 4) == 5
    t = load_target(path, layout, 4, TargetCrop(0.5, 0.5, 9.0))
    assert t.crop.zoom == 5 and t.image.size == (80, 80)
    # A target smaller than the sampling grid cannot zoom at all.
    assert max_zoom((50, 40), layout, 4) == 1
