"""The photo folder: scanning, reading and preparing the user's own photos."""

import json

import numpy as np
import pytest
from PIL import Image

from mosaic.config import Config
from mosaic.index import build_source, load_index
from mosaic.photos import fingerprint, read_photos, scan
from mosaic.prepare import prepare_source, read_tiles, tile_file

ORIENTATION = 0x0112


def noise(size, seed):
    """A photo with coarse noise, so it keeps contrast and sharpness as a tile."""
    rng = np.random.default_rng(seed)
    w, h = size
    small = np.clip(rng.integers(0, 256, 3) + rng.integers(-90, 90, (h // 8, w // 8, 1)), 0, 255)
    return Image.fromarray(small.astype(np.uint8)).resize(size, Image.Resampling.NEAREST)


def save_turned(path, upright):
    """Store ``upright`` turned on its side with an EXIF tag that turns it back,
    the way a phone held upright saves it."""
    exif = Image.Exif()
    exif[ORIENTATION] = 6  # rotate 90 degrees clockwise to display
    exif[0x010F] = "PhoneMaker"  # camera make, to see that tiles drop it
    upright.transpose(Image.Transpose.ROTATE_90).save(path, exif=exif)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "photos"
    (d / "2024" / "summer").mkdir(parents=True)
    noise((320, 240), 1).save(d / "a.jpg")
    noise((400, 300), 2).save(d / "2024" / "b.png")
    noise((480, 270), 3).save(d / "2024" / "summer" / "c.JPEG")
    (d / "notes.txt").write_text("not a photo")
    (d / ".hidden.jpg").write_bytes((d / "a.jpg").read_bytes())
    (d / ".cache").mkdir()
    noise((320, 240), 4).save(d / ".cache" / "thumb.jpg")
    return d


def test_scan_walks_subfolders_and_skips_the_rest(folder):
    assert [rel for rel, _ in scan(folder)] == ["2024/b.png", "2024/summer/c.JPEG", "a.jpg"]
    assert scan(folder / "missing") == []


def test_scan_follows_no_links(folder, tmp_path):
    outside = tmp_path / "library"
    outside.mkdir()
    noise((320, 240), 5).save(outside / "elsewhere.jpg")
    (folder / "linked").symlink_to(outside, target_is_directory=True)
    (folder / "link.jpg").symlink_to(outside / "elsewhere.jpg")
    assert [rel for rel, _ in scan(folder)] == ["2024/b.png", "2024/summer/c.JPEG", "a.jpg"]


def test_fingerprint_sees_added_and_edited_photos(folder):
    before = fingerprint(scan(folder))
    assert fingerprint(scan(folder)) == before
    noise((320, 240), 6).save(folder / "new.jpg")
    added = fingerprint(scan(folder))
    assert added != before
    noise((320, 200), 7).save(folder / "a.jpg")
    assert fingerprint(scan(folder)) != added


def test_read_photos_turns_sizes_upright_and_skips_broken_files(folder):
    save_turned(folder / "upright.jpg", noise((120, 200), 8))
    (folder / "broken.jpg").write_bytes(b"not really a jpeg")
    photos, bad = read_photos(scan(folder))
    assert bad == ["broken.jpg"]
    sizes = {p.rel: p.size for p in photos}
    assert sizes["upright.jpg"] == (120, 200)
    assert sizes["a.jpg"] == (320, 240)


def test_heic_photos_are_read(folder):
    noise((320, 240), 9).save(folder / "phone.heic", format="HEIF")
    photos, bad = read_photos(scan(folder))
    assert not bad and {p.rel: p.size for p in photos}["phone.heic"] == (320, 240)


def photo_config(tmp_path, enabled=True):
    return Config.from_dict(
        {
            "wallpaper": {"width_mm": 300, "height_mm": 200, "dpi": 30},
            "tile": {"width_mm": 50},
            "photos": {"enabled": enabled},
            "prepare": {"filters": {"min_sharpness": 0}},
        },
        tmp_path,
    )


def test_photos_are_a_source_only_when_switched_on(tmp_path):
    assert photo_config(tmp_path, enabled=False).sources() == []
    (src,) = photo_config(tmp_path).sources()
    assert (src.slug, src.name, src.is_photos) == ("photos", "Photos", True)
    assert src.path == tmp_path / "photos"
    assert photo_config(tmp_path).sources(["photos"]) == [src]


def test_a_film_cannot_take_the_photo_folder_name(tmp_path):
    cfg = Config.from_dict({"sources": [{"name": "Photos", "path": "x.mp4"}]}, tmp_path)
    with pytest.raises(SystemExit, match="taken by the photo folder"):
        cfg.sources()


def test_prepare_and_index_the_photo_folder(folder, tmp_path):
    # Upright: left half red, right half blue. Read without the EXIF turn, the
    # tile would show red at the bottom and blue at the top instead.
    upright = np.zeros((200, 120, 3), np.uint8)
    upright[:, :60] = (220, 30, 30)
    upright[:, 60:] = (30, 30, 220)
    save_turned(folder / "turned.jpg", Image.fromarray(upright))
    cfg = photo_config(tmp_path)
    layout = cfg.layout()
    (src,) = cfg.sources()
    prepare_source(cfg, src, layout)

    rows, meta = read_tiles(cfg, "photos")
    assert [r["timecode"] for r in rows] == [
        "2024/b.png", "2024/summer/c.JPEG", "a.jpg", "turned.jpg",
    ]  # fmt: skip
    assert [r["file"] for r in rows][0] == "photo_000001.jpg"
    assert {r["film"] for r in rows} == {"Photos"}
    assert meta["picture"] == "median photo" and meta["photos_fingerprint"]
    with Image.open(tile_file(cfg.tiles_dir("photos"), rows[3])) as im:
        assert not im.getexif()  # no metadata of the photo (position, camera) in a tile
        tile = np.asarray(im)
    assert tile.shape[:2] == (layout.tile_h_px, layout.tile_w_px)
    assert tile[:, : tile.shape[1] // 4].mean(axis=(0, 1))[0] > 150  # red on the left
    assert tile[:, -tile.shape[1] // 4 :].mean(axis=(0, 1))[2] > 150  # blue on the right
    # The photos are only read.
    assert sorted(p.name for p in folder.rglob("*")) == sorted(
        ["2024", "summer", "a.jpg", "b.png", "c.JPEG", "notes.txt", ".hidden.jpg", ".cache",
         "thumb.jpg", "turned.jpg"]
    )  # fmt: skip

    assert build_source(cfg, src) == sum(r["status"] == "ok" for r in rows) > 0
    index = load_index(cfg, (layout.tile_w_px, layout.tile_h_px))
    assert set(index.films) == {"Photos"}
    assert json.loads((cfg.tiles_dir("photos") / "meta.json").read_text())["tile_w_px"] == (
        layout.tile_w_px
    )


def test_prepare_refuses_an_empty_photo_folder(tmp_path):
    cfg = photo_config(tmp_path)
    (src,) = cfg.sources()
    with pytest.raises(SystemExit, match="no photos in"):
        prepare_source(cfg, src, cfg.layout())
