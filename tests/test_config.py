import pytest

from mosaic.config import Config, compute_layout, parse_aspect, shrink_layout, slugify


def test_parse_aspect():
    assert parse_aspect("16:9") == pytest.approx(16 / 9)
    assert parse_aspect("3:2") == 1.5
    assert parse_aspect("1x1") == 1.0
    with pytest.raises(ValueError):
        parse_aspect("wide")


def test_slugify():
    assert slugify("My Film (SD)") == "my-film-sd"


def test_exact_layout_fills_the_wallpaper():
    lay = compute_layout(4000, 2500, 150, 60, 16 / 9, "exact")
    assert (lay.cols, lay.rows) == (67, 74)
    assert (lay.width_px, lay.height_px) == (23622, 14764)
    assert (lay.grid_w_px, lay.grid_h_px) == (lay.width_px, lay.height_px)
    assert (lay.tile_w_px, lay.tile_h_px) == (353, 200)
    assert lay.tile_w_mm == pytest.approx(4000 / 67)
    widths = {b - a for a, b in zip(lay.x_edges, lay.x_edges[1:], strict=False)}
    assert widths <= {352, 353}  # cells differ by at most one pixel


def test_crop_layout_overshoots_and_centres():
    lay = compute_layout(4000, 2500, 150, 60, 16 / 9, "crop")
    assert lay.cols == 67 and lay.tile_w_mm == 60
    assert lay.grid_w_px >= lay.width_px and lay.grid_h_px >= lay.height_px
    assert lay.crop_x == (lay.grid_w_px - lay.width_px) // 2


def test_dpi_is_configurable():
    lay = compute_layout(4000, 2500, 100, 60, 16 / 9, "exact")
    assert (lay.width_px, lay.height_px) == (15748, 9843)


def test_test_grid_keeps_tile_pixels():
    full = compute_layout(4000, 2500, 150, 60, 16 / 9, "exact")
    small = shrink_layout(full, 10, 6)
    assert (small.tile_w_px, small.tile_h_px) == (full.tile_w_px, full.tile_h_px)
    assert small.width_px == 10 * full.tile_w_px


def test_config_defaults_and_overrides(tmp_path):
    cfg = Config.from_dict(
        {"tile": {"aspect": "3:2"}, "sources": [{"path": "film.mp4", "skip_end_s": 60}]}, tmp_path
    )
    assert cfg["wallpaper"]["dpi"] == 150
    assert cfg.aspect == 1.5
    (src,) = cfg.sources()
    assert src.slug == "film" and src.path == tmp_path / "film.mp4"
    assert cfg.extract_options(src)["skip_end_s"] == 60
    assert cfg.extract_options(src)["scene_threshold"] == 0.3
