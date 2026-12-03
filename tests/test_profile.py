"""``mosaic profile``: colour ranges per film, from the index or from samples."""

import shutil

import numpy as np
import pytest
from PIL import Image

from mosaic.cli import main
from mosaic.config import Config
from mosaic.coverage import colour_name
from mosaic.imaging import rgb_to_lab
from mosaic.index import index_path
from mosaic.profile import bar_image, profile, report

GREEN, RED, GREY = (40, 150, 40), (200, 30, 30), (128, 128, 128)


def _lab(rgb):
    return rgb_to_lab(np.array([rgb], dtype=np.float64))[0]


def _write_index(cfg, slug, name, colours):
    """An index file as ``index`` writes it, with one tile per colour given."""
    labs = np.array([_lab(c) for c in colours], dtype=np.float32)
    n = len(labs)
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        index_path(cfg, slug),
        features=np.repeat(labs, 9, axis=0).reshape(n, 27),
        mean_lab=labs,
        files=np.array([f"{i:05d}.jpg" for i in range(n)]),
        film=np.array(name),
        timestamps=np.arange(n, dtype=float),
        timecodes=np.array(["00:00:00.000"] * n),
        grid=np.array(3),
        tile_size=np.array([60, 34]),
        fingerprint=np.array("x"),
    )


@pytest.fixture
def library(tmp_path):
    """Three films: mostly green, mostly red and grey (switched off), one not indexed."""
    (tmp_path / "config.yaml").write_text(
        "wallpaper: {width_mm: 300, height_mm: 200, dpi: 30}\n"
        "tile: {width_mm: 50}\n"
        "index: {grid: 3}\n"
        "sources:\n"
        "  - {name: Forest, path: forest.mp4}\n"
        "  - {name: Fire, path: fire.mp4}\n"
        "  - {name: Fog, path: fog.mp4, enabled: false}\n"
        "  - {name: Later, path: later.mp4}\n",
        encoding="utf-8",
    )
    cfg = Config.load(tmp_path / "config.yaml")
    _write_index(cfg, "forest", "Forest", [GREEN] * 6 + [RED] * 2 + [GREY] * 2)
    _write_index(cfg, "fire", "Fire", [RED] * 7 + [GREEN] * 1)
    _write_index(cfg, "fog", "Fog", [GREY] * 4)
    return tmp_path


def test_a_profile_counts_tiles_per_named_range():
    p = profile("Forest", np.array([_lab(GREEN)] * 6 + [_lab(RED)] * 2 + [_lab(GREY)] * 2))
    green, red, grey = colour_name(_lab(GREEN)), colour_name(_lab(RED)), colour_name(_lab(GREY))
    # Most tiles first, a tie by name.
    assert [(r.name, r.tiles) for r in p.ranges] == [(green, 6), *sorted([(grey, 2), (red, 2)])]
    assert p.tiles == 10 and p.count(["green"]) == 6 and p.share(["green"]) == 0.6
    # A range is drawn in the mean colour of its tiles.
    assert np.allclose(p.ranges[0].mean_lab, _lab(GREEN), atol=0.01)
    assert p.count(None) == 10


def test_report_ranks_by_the_ranges_asked_for():
    forest = profile("Forest", np.array([_lab(GREEN)] * 6 + [_lab(RED)] * 4))
    fire = profile("Fire", np.array([_lab(RED)] * 7 + [_lab(GREEN)]))
    out = report([fire, forest], ["green"], 6)
    assert out.index("Forest") < out.index("Fire")
    assert "60 %" in out and "6 of 10" in out
    out = report([fire, forest], ["red"], 6)
    assert out.index("Fire") < out.index("Forest")
    # Without a range, films keep the order they were given in.
    assert report([fire, forest], None, 6).index("Fire") == 0


def test_the_command_profiles_the_whole_library(library, capsys):
    main(["-c", str(library / "config.yaml"), "profile"])
    out = capsys.readouterr().out
    lines = {ln.split()[0]: ln for ln in out.splitlines() if ln and ln.split()[0] != "done"}
    green = colour_name(_lab(GREEN))
    assert "10 tiles" in lines["Forest"] and f"{green} 60 %" in lines["Forest"]
    assert "8 tiles" in lines["Fire"]
    # A switched-off film is in the library, so it is profiled, and marked.
    assert "switched off" in lines["Fog"] and "4 tiles" in lines["Fog"]
    assert "not indexed" in lines["Later"]
    assert "mean colour" in out and "(*)" not in out


def test_the_command_ranks_named_films_by_range_and_draws_bars(library, capsys):
    cfg = ["-c", str(library / "config.yaml"), "profile", "fire", "Forest", "Fire"]
    main([*cfg, "--range", "green", "--image"])
    out = capsys.readouterr().out
    assert out.index("Forest") < out.index("Fire") and "Fog" not in out
    assert out.count("Fire ") == 1  # named twice, shown once
    bars = library / "output" / "default" / "profile"
    assert sorted(p.name for p in bars.iterdir()) == ["fire.png", "forest.png"]
    with Image.open(bars / "forest.png") as im:
        # The bar starts with the largest range, in its colour.
        px = np.array(im.convert("RGB").getpixel((30, 60)))
        assert np.abs(px - np.array(GREEN)).max() < 8

    with pytest.raises(SystemExit, match="neither a source"):
        main(["-c", str(library / "config.yaml"), "profile", "Nope"])


def test_a_film_without_usable_tiles_draws_an_empty_bar():
    img = bar_image(profile("Empty", np.zeros((0, 3))))
    assert img.width == 900


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_candidate_video_is_profiled_from_samples(library, capsys):
    from test_scout import video

    v = video(library / "meadow.mp4", "0x289628", bars=True)
    main(["-c", str(library / "config.yaml"), "profile", "Fire", str(v), "--samples", "8"])
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("meadow.mp4"))
    assert "(*)" in line and "8 usable samples" in line and "green" in line
    assert "estimated from samples" in out
    assert not (library / "work" / "frames").exists()  # nothing is extracted
