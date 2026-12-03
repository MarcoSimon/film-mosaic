import numpy as np
from PIL import Image

from mosaic.config import DEFAULTS
from mosaic.prepare import classify, dedupe, detect_crop, max_tile_size, measure, upscale_factor

FILTERS = DEFAULTS["prepare"]["filters"]


def _frames(tmp_path, n=10):
    rng = np.random.default_rng(1)
    paths = []
    for i in range(n):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[95:625] = rng.integers(40, 255, (530, 1280, 3))
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(frame).save(p)
        paths.append(p)
    return paths


def test_detect_crop_finds_letterbox(tmp_path):
    x, y, w, h = detect_crop(_frames(tmp_path), luma_threshold=24, margin=2)
    assert (x, w) == (0, 1280)
    assert 95 <= y <= 99 and 526 <= h <= 530


def test_classify():
    rng = np.random.default_rng(2)
    good = rng.integers(0, 255, (200, 353, 3), dtype=np.uint8)
    assert classify(measure(good), FILTERS) == ""
    assert classify(measure(np.full((200, 353, 3), 5, np.uint8)), FILTERS) == "dark"
    assert classify(measure(np.full((200, 353, 3), 250, np.uint8)), FILTERS) == "bright"
    assert classify(measure(np.full((200, 353, 3), 128, np.uint8)), FILTERS) == "low_contrast"
    credits = np.zeros((200, 353, 3), np.uint8)
    credits[90:110:4, 100:250] = 255  # thin white lettering on black
    assert classify(measure(credits), FILTERS) == "text"


def test_dedupe_keeps_first_in_order():
    a, b, c = "ffff0000ffff0000", "ffff0000ffff0001", "0123456789abcdef"
    dupes = dedupe([a, b, c], order=[1, 0, 2], max_distance=4)
    assert dupes == {0}


def test_upscale_factor_uses_the_centre_crop_to_the_tile_aspect():
    scope = (0, 95, 1280, 530)  # 2.41:1 film in a 720p frame
    assert upscale_factor(scope, (942, 530)) == 1.0  # 16:9 crop of it: 942 x 530
    assert upscale_factor(scope, (471, 265)) == 0.5
    assert round(upscale_factor(scope, (1413, 795)), 2) == 1.5
    assert upscale_factor((0, 0, 640, 640), (320, 180)) == 0.5  # square: width limits


def test_max_tile_size_is_the_centre_crop_of_the_picture_area():
    assert max_tile_size((0, 95, 1280, 530), 16 / 9) == (942, 530)  # height limits
    assert max_tile_size((0, 0, 640, 640), 16 / 9) == (640, 360)  # width limits
