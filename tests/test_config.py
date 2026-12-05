from pathlib import Path

import pytest
import yaml

from mosaic.config import (
    Config,
    TargetCrop,
    compute_layout,
    list_projects,
    parse_aspect,
    save_films_off,
    save_settings,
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
        {"sources": [{"path": "a.mp4"}, {"path": "b.mp4", "skip_end_s": 9}], "films_off": ["b"]},
        tmp_path,
    )
    a, b = cfg.sources()
    assert a.enabled and not b.enabled
    assert cfg.extract_options(b)["skip_end_s"] == 9
    assert cfg.mosaic_sources() == [a]
    assert cfg.sources(["b"]) == [b]  # extract, prepare and index still reach it
    # The switch lives in the project now, not on the source.
    with pytest.raises(SystemExit, match="films_off"):
        Config.from_dict({"sources": [{"path": "a.mp4", "enabled": False}]}, tmp_path).sources()


OLD_CONFIG = """\
paths:
  work_dir: work
sources:
  - name: My Film   # the long one
    path: a.mp4
    enabled: false
  - b.mp4
wallpaper:
  width_mm: 3000   # the hall
  dpi: 100
render:
  target: targets/a.jpg
  tint: 0.2        # keep me
  target_crops:
    a.jpg: {center: [0.5, 0.4], zoom: 1.5}
photos:
  enabled: true
prepare:
  filters:
    min_sharpness: 30   # library comment
"""


def test_an_old_config_is_migrated_into_a_default_project(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(OLD_CONFIG, encoding="utf-8")
    cfg = Config.load(path)
    assert str(Path("projects", "default.yaml")) in capsys.readouterr().out
    assert cfg.project == cfg.active == "default"
    assert list_projects(tmp_path) == ["default"]
    # The values are the same as before, read from two files now.
    assert cfg["wallpaper"]["width_mm"] == 3000 and cfg["render"]["tint"] == 0.2
    assert cfg["prepare"]["filters"]["min_sharpness"] == 30 and cfg.photos_enabled
    assert cfg.target_crop(tmp_path / "targets" / "a.jpg") == TargetCrop(0.5, 0.4, 1.5)
    assert [(s.slug, s.enabled) for s in cfg.sources() if not s.is_photos] == [
        ("my-film", False),
        ("b", True),
    ]
    assert cfg.output_dir == tmp_path / "output" / "default"

    assert (tmp_path / "config.yaml.pre-projects").read_text(encoding="utf-8") == OLD_CONFIG
    library = path.read_text(encoding="utf-8")
    project = (tmp_path / "projects" / "default.yaml").read_text(encoding="utf-8")
    assert library.startswith("project: default\n")
    assert "# the long one" in library and "# library comment" in library
    assert "enabled" not in library and "wallpaper" not in library and "render" not in library
    assert "# the hall" in project and "# keep me" in project
    assert "films_off:\n  - My Film" in project
    # Loading again changes nothing.
    Config.load(path)
    assert path.read_text(encoding="utf-8") == library
    assert "projects" not in capsys.readouterr().out


def test_a_target_outside_targets_keeps_its_folder(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("render:\n  target: pictures/a.jpg\n", encoding="utf-8")
    cfg = Config.load(path)
    assert cfg.target_dir == tmp_path / "pictures"
    assert "target_dir: pictures" in path.read_text(encoding="utf-8")


def test_projects_are_loaded_by_name_and_checked(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("project: wall\nsources: [a.mp4, b.mp4]\n", encoding="utf-8")
    (tmp_path / "projects").mkdir()
    (tmp_path / "projects" / "wall.yaml").write_text(
        "wallpaper: {width_mm: 2000}\nfilms_off: [b]\n", encoding="utf-8"
    )
    (tmp_path / "projects" / "door.yaml").write_text(
        "wallpaper: {width_mm: 900}\nphotos: {enabled: true}\n", encoding="utf-8"
    )
    wall, door = Config.load(path), Config.load(path, "door")
    assert (wall.project, door.project, door.active) == ("wall", "door", "wall")
    assert wall["wallpaper"]["width_mm"] == 2000 and door["wallpaper"]["width_mm"] == 900
    assert [s.slug for s in wall.mosaic_sources()] == ["a"]
    assert [s.slug for s in door.mosaic_sources()] == ["a", "b", "photos"]
    assert door.output_dir == tmp_path / "output" / "door"

    with pytest.raises(SystemExit, match="no project 'hall'.*door, wall"):
        Config.load(path, "hall")
    with pytest.raises(SystemExit, match="not a project name"):
        Config.load(path, "../config")
    (tmp_path / "projects" / "door.yaml").write_text("tile: {width_mm: 50}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="tile in door.yaml belong to config.yaml"):
        Config.load(path, "door")
    path.write_text("project: wall\nrender: {tint: 0.3}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="render in config.yaml belong to a project"):
        Config.load(path)


def test_photos_stay_in_the_library_once_prepared(tmp_path):
    cfg = Config.from_dict({"sources": ["a.mp4"]}, tmp_path)
    assert [s.slug for s in cfg.sources()] == ["a"]
    (tmp_path / "work" / "tiles" / "photos").mkdir(parents=True)
    (tmp_path / "work" / "tiles" / "photos" / "tiles.csv").write_text("file\n")
    # Prepared once: in the library, out of this mosaic until it switches them on.
    assert [s.slug for s in cfg.sources()] == ["a", "photos"]
    assert [s.slug for s in cfg.mosaic_sources()] == ["a"]


def test_save_settings_writes_each_value_where_it_belongs(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(OLD_CONFIG, encoding="utf-8")
    cfg = Config.load(path)
    changed = save_settings(
        cfg, {"render.tint": 0.3, "prepare.filters.min_sharpness": 12, "wallpaper.dpi": 72}
    )
    assert sorted(changed) == ["prepare.filters.min_sharpness", "render.tint", "wallpaper.dpi"]
    assert "render" not in path.read_text(encoding="utf-8")
    assert "min_sharpness: 12   # library comment" in path.read_text(encoding="utf-8")
    again = Config.load(path)
    assert again["render"]["tint"] == 0.3 and again["wallpaper"]["dpi"] == 72


def test_save_films_off_keeps_the_rest(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(OLD_CONFIG, encoding="utf-8")
    cfg = Config.load(path)
    films = [s for s in cfg.sources() if not s.is_photos]
    project = cfg.project_path
    assert save_films_off(project, films, {"b"}) == []  # as it is
    assert save_films_off(project, films, {"my-film"}) == ["films.my-film", "films.b"]
    text = project.read_text(encoding="utf-8")
    assert "films_off:\n  - b" in text and "# keep me" in text
    assert [s.enabled for s in Config.load(path).sources() if not s.is_photos] == [True, False]
    assert save_films_off(project, films, {"my-film", "b"}) == ["films.b"]
    assert "films_off" not in project.read_text(encoding="utf-8")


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
    assert Config.from_dict({"paths": {"target_dir": "art"}}, tmp_path).target_dir == (
        tmp_path / "art"
    )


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
    (tmp_path / "config.yaml").write_text("project: default\n", encoding="utf-8")
    path = tmp_path / "projects" / "default.yaml"
    path.parent.mkdir()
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
    assert Config.load(tmp_path / "config.yaml").target_crops == {
        "beach.v2.jpg": TargetCrop(0.25, 0.4, 1.5)
    }

    # The same values again change nothing; rounding to what is written is no change.
    assert save_target_crops(path, {"beach.v2.jpg": TargetCrop(0.250001, 0.4, 1.5)}) == []
    # Centred at full size, or None, removes the entry, and the empty mapping with it.
    assert save_target_crops(path, {"beach.v2.jpg": TargetCrop()}) == [
        "render.target_crops.beach.v2.jpg"
    ]
    text = path.read_text(encoding="utf-8")
    assert "target_crops" not in text and "# keep me" in text


def test_the_example_files_load_together(tmp_path):
    import shutil
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    shutil.copy(root / "config.example.yaml", tmp_path / "config.yaml")
    (tmp_path / "projects").mkdir()
    shutil.copy(root / "project.example.yaml", tmp_path / "projects" / "default.yaml")
    cfg = Config.load(tmp_path / "config.yaml")
    assert cfg.project == "default" and cfg["wallpaper"]["width_mm"] == 4000
    assert (
        cfg.target_dir == tmp_path / "targets"
        and not (tmp_path / "config.yaml.pre-projects").exists()
    )


@pytest.mark.parametrize("entry", ["- name: Encanto", "-", "- {name: X, path: ''}"])
def test_a_source_without_a_path_is_refused(tmp_path, entry):
    path = tmp_path / "config.yaml"
    path.write_text(f"sources:\n  {entry}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="source 1 in sources needs a path"):
        Config.load(path).sources()


def test_sources_and_films_off_are_edited_keeping_comments(tmp_path):
    from mosaic.config import add_sources, edit_films_off, remove_sources

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "project: default\nsources:\n  - name: Old   # the first film\n    path: old.mp4\n",
        encoding="utf-8",
    )
    long = "/Volumes/Elements 2/Movies/" + "Der magische Kompass - Auf der Jagd nach dem Gold.mp4"
    add_sources(cfg, [("Die Spur (2017)", Path(long))])
    text = cfg.read_text(encoding="utf-8")
    assert "# the first film" in text
    assert f"path: {long}\n" in text  # one line, however long
    remove_sources(cfg, ["Die Spur (2017)"])
    assert "Die Spur" not in cfg.read_text(encoding="utf-8")
    assert "# the first film" in cfg.read_text(encoding="utf-8")

    project = tmp_path / "p.yaml"
    project.write_text("films_off: [Old]   # kept out\nrender: {seed: 1}\n", encoding="utf-8")
    assert edit_films_off(project, add=["Old", "New"]) == ["New"]  # Old was listed already
    assert yaml.safe_load(project.read_text(encoding="utf-8"))["films_off"] == ["Old", "New"]
    assert edit_films_off(project, remove=["New"]) == []
    assert edit_films_off(project, remove=["Old"]) == []
    assert "films_off" not in yaml.safe_load(project.read_text(encoding="utf-8"))
