"""``mosaic scout`` on synthetic videos (needs ffmpeg)."""

import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from mosaic.cli import main
from mosaic.config import Config
from mosaic.matching import load_target
from mosaic.scout import (
    NO_LIBRARY_DELTA_E,
    default_skips,
    grab_frame,
    sample_times,
    scout_film,
)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def video(path, colour, seconds=20, bars=False):
    """A single-colour video with coarse noise for contrast, optionally letterboxed.

    The noise is grown from a small frame: pixel noise would average out in the
    downscaled samples and count as low contrast.
    """
    h = 160 if bars else 240
    vf = f"noise=alls=50:allf=t,scale=320:{h}:flags=neighbor"
    if bars:
        vf += ",pad=320:240:0:40:black"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         f"color=c={colour}:s=40x{h // 8}:r=10:d={seconds}",
         "-vf", vf, "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


@pytest.fixture
def project(tmp_path):
    """No films yet, a target that is half green and half red."""
    (tmp_path / "targets").mkdir()
    img = Image.new("RGB", (300, 200), (200, 30, 30))
    img.paste((40, 150, 40), (0, 0, 150, 200))
    img.save(tmp_path / "targets" / "target.png")
    (tmp_path / "config.yaml").write_text(
        "wallpaper: {width_mm: 300, height_mm: 200, dpi: 30}\n"
        "tile: {width_mm: 50}\n"
        "render: {target: targets/target.png}\n",
        encoding="utf-8",
    )
    return tmp_path


def test_sample_times_spread_evenly_between_the_skips():
    ts = sample_times(1000, 10, 100, 200)
    assert len(ts) == 10 and ts[0] == 135 and ts[-1] == 765
    assert np.allclose(np.diff(ts), 70)
    # Too short to skip that much: all of it.
    assert sample_times(10, 5, 100, 200) == [1, 3, 5, 7, 9]


def test_default_skips_leave_titles_out_but_not_a_short_film():
    assert default_skips(7200, {}) == (120, 480)
    assert default_skips(7200, {"skip_start_s": 600, "skip_end_s": 0}) == (600, 480)
    assert default_skips(20, {}) == (2, 2)


def test_a_seek_past_the_end_yields_no_frame(tmp_path):
    v = video(tmp_path / "g.mp4", "green", seconds=3)
    frame = grab_frame(v, 1.0, False)
    assert frame is not None and frame.size == (480, 360)
    assert grab_frame(v, 50.0, False) is None


def _scout(project, path, ranges=None, n=12):
    cfg = Config.load(project / "config.yaml")
    layout = cfg.layout()
    target = load_target(project / "targets" / "target.png", layout, 3)
    library = np.full(layout.cells, NO_LIBRARY_DELTA_E)
    return scout_film(cfg, path, layout, target, library, n, (None, None), False, ranges)


def test_a_green_film_improves_green_cells_only(project):
    r = _scout(project, video(project / "green.mp4", "0x289628", bars=True))
    assert len(r.samples) == 12 and len(r.usable) == 12
    # The black bars are cut away like prepare does: no dark edge in the tiles.
    edge = np.asarray(r.usable[0].tile)[:3].mean()
    assert edge > 60
    names = {g.name: g for g in r.ranges}
    green = [g for n, g in names.items() if "green" in n]
    red = [g for n, g in names.items() if "red" in n]
    assert green and all(g.improved == g.poor for g in green)
    assert red and all(g.improved == 0 for g in red)
    assert green[0].after < green[0].before
    assert r.helpful and r.gain > 0


def test_samples_the_filters_reject_count_for_nothing(project):
    r = _scout(project, video(project / "black.mp4", "black"))
    assert {s.reason for s in r.samples} == {"dark"} and not r.usable
    assert r.gain == 0 and r.ranges == []


def test_the_command_ranks_candidates_and_saves_a_sheet(project, capsys):
    green = video(project / "green.mp4", "0x289628")
    red = video(project / "red.mp4", "0xc81e1e")
    cfg = ["-c", str(project / "config.yaml"), "scout", str(red), str(green), "--samples", "8"]
    main([*cfg, "--range", "green", "--sheet"])
    out = capsys.readouterr().out
    first, second = out.index("green.mp4"), out.index("red.mp4   ")
    assert first < second  # ranked by the green ranges asked for
    assert "8 of 8 samples usable" in out and "An estimate" in out
    sheets = project / "output" / "default" / "scout"
    assert (sheets / "green.jpg").exists()
    assert not (sheets / "red.jpg").exists()  # helps no green cell
    assert not (project / "work").exists()  # nothing is extracted

    main([*cfg])  # without --range, red helps the red half as much
    out = capsys.readouterr().out
    assert "red" in out.split("red.mp4")[1].split("\n")[1]
