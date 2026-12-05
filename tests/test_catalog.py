"""``mosaic catalog`` on a folder of synthetic videos (needs ffmpeg)."""

import os
import re
import shutil
from pathlib import Path

import pytest
from PIL import Image
from test_scout import video

import mosaic.catalog as catalog
from mosaic.cli import main
from mosaic.config import Config

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def films(tmp_path):
    """A folder with a green and a red film (one in a subfolder), a target half of each."""
    folder = tmp_path / "films"
    (folder / "sub").mkdir(parents=True)
    video(folder / "green.mp4", "0x289628")
    video(folder / "sub" / "red.mkv", "0xc81e1e")
    (folder / "notes.txt").write_text("not a film", encoding="utf-8")
    (folder / "._green.mp4").write_bytes(b"macOS metadata")
    (tmp_path / "targets").mkdir()
    img = Image.new("RGB", (300, 200), (200, 30, 30))
    img.paste((40, 150, 40), (0, 0, 150, 200))
    img.save(tmp_path / "targets" / "target.png")
    (tmp_path / "config.yaml").write_text(
        "paths: {catalog_dirs: films}\n"
        "wallpaper: {width_mm: 300, height_mm: 200, dpi: 30}\n"
        "tile: {width_mm: 50}\n"
        "render: {target: targets/target.png}\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def counted(monkeypatch):
    """Counts the films sampled, by name."""
    seen = []
    real = catalog.sample

    def sample(cfg, path, name, layout, n):
        seen.append(name)
        return real(cfg, path, name, layout, n)

    monkeypatch.setattr(catalog, "sample", sample)
    return seen


def _cfg(films):
    return Config.load(films / "config.yaml")


def _config(folder, text):
    folder.mkdir()
    (folder / "config.yaml").write_text(text, encoding="utf-8")
    return Config.load(folder / "config.yaml")


def test_catalog_dirs_take_one_folder_or_a_list(tmp_path):
    cfg = _config(tmp_path / "list", "paths: {catalog_dirs: [a, ~/b]}\n")
    assert cfg.catalog_dirs == [(tmp_path / "list" / "a").resolve(), Path("~/b").expanduser()]
    cfg = _config(tmp_path / "one", "paths: {catalog_dirs: a}\n")
    assert cfg.catalog_dirs == [(tmp_path / "one" / "a").resolve()]
    with pytest.raises(SystemExit, match="catalog_dirs"):
        _ = _config(tmp_path / "empty", "paths: {catalog_dirs: [a, '']}\n").catalog_dirs
    assert _config(tmp_path / "none", "tile: {width_mm: 50}\n").catalog_dirs == []


def test_videos_skips_hidden_and_other_files(films):
    assert [name for name, _ in catalog.videos(films / "films")] == ["green.mp4", "sub/red.mkv"]


def test_a_film_is_sampled_once_and_again_only_when_needed(films, counted):
    cfg = _cfg(films)
    first = catalog.scan(cfg, 6)
    assert sorted(counted) == ["green.mp4", "sub/red.mkv"] and first.sampled == 2
    green = next(e for e in first.entries if e.name == "green.mp4")
    assert green.taken == 6 and len(green.features) == 6 and green.mean_lab.shape == (6, 3)

    counted.clear()
    again = catalog.scan(cfg, 6)
    assert counted == [] and again.sampled == 0  # kept
    assert catalog.scan(cfg, 4).sampled == 0  # fewer asked for: the 6 serve
    assert next(e for e in again.entries if e.name == "green.mp4").features.tolist() == (
        green.features.tolist()
    )

    catalog.scan(cfg, 8)  # more asked for
    assert sorted(counted) == ["green.mp4", "sub/red.mkv"]

    counted.clear()
    path = films / "films" / "green.mp4"
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # the file changed
    catalog.scan(cfg, 8)
    assert counted == ["green.mp4"]

    counted.clear()
    (films / "config.yaml").write_text(
        (films / "config.yaml").read_text(encoding="utf-8") + "index: {grid: 2}\n",
        encoding="utf-8",
    )
    catalog.scan(_cfg(films), 8)  # other features: every film again
    assert len(counted) == 2


def test_a_removed_film_leaves_the_catalog(films):
    cfg = _cfg(films)
    catalog.scan(cfg, 4)
    store = catalog.store_dir(cfg, cfg.catalog_dirs[0])
    assert len(list(store.glob("*.npz"))) == 2
    (films / "films" / "sub" / "red.mkv").unlink()
    assert [e.name for e in catalog.scan(cfg, 4).entries] == ["green.mp4"]
    assert len(list(store.glob("*.npz"))) == 1


def test_an_unreachable_folder_is_listed_from_the_catalog(films, counted):
    cfg = _cfg(films)
    catalog.scan(cfg, 4)
    counted.clear()
    (films / "films").rename(films / "elsewhere")  # the drive is not attached
    result = catalog.scan(cfg, 8)
    assert counted == [] and result.unreachable == cfg.catalog_dirs
    assert sorted(e.name for e in result.entries) == ["green.mp4", "sub/red.mkv"]


def test_no_scan_samples_nothing_and_counts_what_is_missing(films, counted):
    result = catalog.scan(_cfg(films), 4, update=False)
    assert counted == [] and result.entries == [] and result.missing == 2


def test_an_unreadable_file_is_kept_with_its_error(films, counted):
    (films / "films" / "broken.mp4").write_bytes(b"no video")
    result = catalog.scan(_cfg(films), 4)
    broken = next(e for e in result.entries if e.name == "broken.mp4")
    assert broken.error and len(broken.features) == 0
    counted.clear()
    catalog.scan(_cfg(films), 4)
    assert "broken.mp4" not in counted  # not tried again until the file changes


def test_the_command_lists_colours_and_ranks_for_the_target(films, capsys):
    cfg = ["-c", str(films / "config.yaml"), "catalog", "--samples", "6"]
    main([*cfg, "--range", "green"])
    out = capsys.readouterr().out
    assert "2 film(s) in 1 folder(s), 2 sampled now" in out
    assert out.index("green.mp4") < out.index("sub/red.mkv")
    assert re.search(r"green\.mp4 \(\*\) +100 % +6 of 6 +usable samples +mid green", out)

    main([*cfg, "--range", "red", "--limit", "1"])
    out = capsys.readouterr().out
    assert "0 sampled now" in out and "sub/red.mkv" in out and "green.mp4" not in out

    main([*cfg, "--match", "--range", "green"])
    out = capsys.readouterr().out
    assert "green.mp4   6 of 6 samples usable" in out  # it fills the green half
    assert "1 of 2 film(s) improve poorly covered cells of these ranges" in out
    assert "red.mkv" not in out  # it adds nothing green: left out


def test_match_says_so_when_no_film_helps(films, capsys):
    (films / "films" / "green.mp4").unlink()
    main(["-c", str(films / "config.yaml"), "catalog", "--match", "--range", "green"])
    out = capsys.readouterr().out
    assert "0 of 1 film(s) improve poorly covered cells of these ranges" in out
    assert "None of them would help" in out and "red.mkv" not in out


def test_the_command_needs_a_folder(tmp_path):
    (tmp_path / "config.yaml").write_text("tile: {width_mm: 50}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="catalog_dirs"):
        main(["-c", str(tmp_path / "config.yaml"), "catalog"])
