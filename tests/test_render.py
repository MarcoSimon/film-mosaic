import numpy as np

from mosaic.render import _fit_cell, strip_ranges, tint_tile


def test_strip_ranges_cover_the_width_exactly():
    ranges = strip_ranges(23622, 4000, 150, 500)
    assert len(ranges) == 8
    assert ranges[0][0] == 0 and ranges[-1][1] == 23622
    assert all(a1 == b0 for (_, a1), (b0, _) in zip(ranges, ranges[1:], strict=False))


def test_strip_ranges_uneven_last_strip():
    ranges = strip_ranges(23622, 4000, 150, 530)
    assert len(ranges) == 8 and ranges[-1][1] - ranges[-1][0] < ranges[0][1] - ranges[0][0]


def test_tint_moves_towards_target_and_zero_is_identity():
    tile = np.full((200, 353, 3), 100, np.uint8)
    target = np.full((3, 3, 3), 200, np.uint8)
    assert tint_tile(tile, target, 0) is tile
    tinted = tint_tile(tile, target, 0.3)
    assert tinted.shape == tile.shape
    assert np.allclose(tinted, 130, atol=1)


def test_fit_cell_crops_centrally():
    tile = np.arange(200 * 353 * 3).reshape(200, 353, 3)
    assert _fit_cell(tile, 352, 199).shape == (199, 352, 3)
