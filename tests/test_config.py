import pytest

from mosaic.config import (
    Config,
    TargetCrop,
    compute_layout,
    parse_aspect,
    save_sources_enabled,
    save_target_crops,
    shrink_layout,
    slugify,
)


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


def test_a_switched_off_film_stays_in_the_library(tmp_path):
    cfg = Config.from_dict(
        {"sources": [{"path": "a.mp4"}, {"path": "b.mp4", "enabled": False, "skip_end_s": 9}]},
        tmp_path,
    )
    a, b = cfg.sources()
    assert a.enabled and not b.enabled
    assert "enabled" not in b.options and cfg.extract_options(b)["skip_end_s"] == 9
    assert cfg.mosaic_sources() == [a]
    assert cfg.sources(["b"]) == [b]  # extract, prepare and index still reach it
    with pytest.raises(SystemExit, match="true or false"):
        Config.from_dict({"sources": [{"path": "a.mp4", "enabled": "no"}]}, tmp_path).sources()


def test_save_sources_enabled_keeps_the_rest(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "sources:\n"
        "  - name: My Film   # the long one\n"
        "    path: a.mp4\n"
        "  - b.mp4\n"
        "wallpaper: {dpi: 100}  # keep me\n",
        encoding="utf-8",
    )
    changed = save_sources_enabled(path, {"my-film": True, "b": False})
    assert changed == ["sources.b.enabled"]
    text = path.read_text(encoding="utf-8")
    assert "name: My Film   # the long one" in text and "# keep me" in text
    cfg = Config.load(path)
    assert [(s.slug, s.enabled) for s in cfg.sources()] == [("my-film", True), ("b", False)]
    assert cfg.sources()[1].path == tmp_path / "b.mp4"

    assert save_sources_enabled(path, {"b": False}) == []
    assert save_sources_enabled(path, {"my-film": False, "b": True}) == [
        "sources.my-film.enabled",
        "sources.b.enabled",
    ]
    assert [s.enabled for s in Config.load(path).sources()] == [False, True]


def test_target_crops_are_read_by_file_name_in_the_target_folder(tmp_path):
    cfg = Config.from_dict(
        {
            "render": {
                "target": "targets/a.jpg",
                "target_crops": {
                    "beach.v2.jpg": {"center": [0.5, 0.35], "zoom": 1.6},
                    "city.png": {"zoom": 2},
                },
            }
        },
        tmp_path,
    )
    assert cfg.target_dir == tmp_path / "targets"
    assert cfg.target_crop(tmp_path / "targets" / "beach.v2.jpg") == TargetCrop(0.5, 0.35, 1.6)
    assert cfg.target_crop(tmp_path / "targets" / "city.png") == TargetCrop(0.5, 0.5, 2.0)
    assert cfg.target_crop(tmp_path / "targets" / "other.jpg") == TargetCrop()
    # --target elsewhere has no entry, even under the same name.
    assert cfg.target_crop(tmp_path / "beach.v2.jpg") == TargetCrop()
    assert Config.from_dict({}, tmp_path).target_dir == tmp_path / "targets"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"zoom": 0.5}, "zoom must be from 1"),
        ({"zoom": True}, "zoom must be from 1"),
        ({"center": [0.5, 1.2]}, "center must be two numbers"),
        ({"center": [0.5]}, "center must be two numbers"),
        ({"center": "middle"}, "center must be two numbers"),
        ({"zoom": 1, "rotate": 90}, "unknown key"),
        ("centre", "must be a mapping"),
    ],
)
def test_a_broken_target_crop_is_refused(tmp_path, entry, message):
    cfg = Config.from_dict({"render": {"target_crops": {"a.jpg": entry}}}, tmp_path)
    with pytest.raises(SystemExit, match=message):
        cfg.target_crop(tmp_path / "targets" / "a.jpg")


def test_save_target_crops_keeps_comments_and_dotted_names(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "render:\n  target: targets/a.jpg   # keep me\n  tint: 0.15\n",
        encoding="utf-8",
    )
    changed = save_target_crops(
        path, {"beach.v2.jpg": TargetCrop(0.25, 0.4, 1.5), "a.jpg": None, "b.jpg": TargetCrop()}
    )
    assert changed == ["render.target_crops.beach.v2.jpg"]
    text = path.read_text(encoding="utf-8")
    assert "# keep me" in text
    assert "beach.v2.jpg: {center: [0.25, 0.4], zoom: 1.5}" in text
    assert Config.load(path).target_crops == {"beach.v2.jpg": TargetCrop(0.25, 0.4, 1.5)}

    # The same values again change nothing; rounding to what is written is no change.
    assert save_target_crops(path, {"beach.v2.jpg": TargetCrop(0.250001, 0.4, 1.5)}) == []
    # Centred at full size, or None, removes the entry, and the empty mapping with it.
    assert save_target_crops(path, {"beach.v2.jpg": TargetCrop()}) == [
        "render.target_crops.beach.v2.jpg"
    ]
    text = path.read_text(encoding="utf-8")
    assert "target_crops" not in text and "# keep me" in text
