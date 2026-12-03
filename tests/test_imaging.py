import numpy as np
import pytest
from PIL import Image

from mosaic.imaging import (
    center_crop_to_aspect,
    crop_box,
    grid_features,
    lab_to_rgb,
    rgb_to_lab,
)


@pytest.mark.parametrize(
    "rgb, lab",
    [
        ((255, 255, 255), (100, 0, 0)),
        ((0, 0, 0), (0, 0, 0)),
        ((255, 0, 0), (53.24, 80.09, 67.20)),
        ((0, 0, 255), (32.30, 79.19, -107.86)),
    ],
)
def test_rgb_to_lab_reference_values(rgb, lab):
    assert rgb_to_lab(np.array(rgb)) == pytest.approx(lab, abs=0.05)


def test_lab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (500, 3))
    assert np.abs(lab_to_rgb(rgb_to_lab(rgb)).astype(int) - rgb).max() <= 1


def test_center_crop_to_aspect():
    img = Image.new("RGB", (1280, 530))
    assert center_crop_to_aspect(img, 16 / 9).size == (942, 530)
    assert center_crop_to_aspect(Image.new("RGB", (400, 400)), 2).size == (400, 200)


def test_grid_features_keep_layout():
    rgb = np.zeros((90, 90, 3), np.uint8)
    rgb[:, 60:] = 255  # right third white
    f = grid_features(rgb, 3).reshape(3, 3, 3)
    assert f[:, 2, 0] == pytest.approx(100, abs=0.1)
    assert f[:, :2, 0] == pytest.approx(0, abs=0.1)


@pytest.mark.parametrize("size", [(1000, 400), (400, 1000), (999, 531), (530, 941)])
@pytest.mark.parametrize("aspect", [16 / 9, 1.0, 0.7])
def test_crop_box_centred_at_full_size_is_the_centre_crop(size, aspect):
    img = Image.new("RGB", size)
    x0, y0, x1, y1 = crop_box(size, aspect)
    ref = center_crop_to_aspect(img, aspect)
    assert (x1 - x0, y1 - y0) == ref.size
    w, h = size
    nw, nh = ref.size
    assert (x0, y0) == ((w - nw) // 2, (h - nh) // 2)


def test_crop_box_moves_zooms_and_stays_inside():
    # Wide target, 1:1 frame: at full size it can move only sideways.
    assert crop_box((1000, 400), 1.0, (0.0, 0.0)) == (0, 0, 400, 400)
    assert crop_box((1000, 400), 1.0, (1.0, 1.0)) == (600, 0, 1000, 400)
    assert crop_box((1000, 400), 1.0, (0.3, 0.9)) == (100, 0, 500, 400)
    # Zoomed, it moves both ways and is clamped at every edge.
    assert crop_box((1000, 400), 1.0, (0.5, 0.5), 2) == (400, 100, 600, 300)
    assert crop_box((1000, 400), 1.0, (0.0, 0.0), 2) == (0, 0, 200, 200)
    assert crop_box((1000, 400), 1.0, (1.0, 1.0), 2) == (800, 200, 1000, 400)
    # Tall target, wide frame.
    assert crop_box((400, 1000), 2.0, (0.5, 0.1)) == (0, 0, 400, 200)
    assert crop_box((400, 1000), 2.0, (0.5, 0.75), 4) == (150, 725, 250, 775)
