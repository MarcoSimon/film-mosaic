import numpy as np
import pytest
from PIL import Image

from mosaic.imaging import center_crop_to_aspect, grid_features, lab_to_rgb, rgb_to_lab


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
