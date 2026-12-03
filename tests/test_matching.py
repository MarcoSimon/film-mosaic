from pathlib import Path

import numpy as np

from mosaic.config import compute_layout, shrink_layout
from mosaic.index import TileIndex
from mosaic.matching import Target, assign, effective_max_uses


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
