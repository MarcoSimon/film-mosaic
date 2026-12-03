import numpy as np
from PIL import Image

from mosaic.config import DEFAULTS
from mosaic.prepare import classify, dedupe, detect_crop, measure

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
