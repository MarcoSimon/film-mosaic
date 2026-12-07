"""The settings UI: preview renderer, filter re-classification and the HTTP API."""

import base64
import csv
import io
import json
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import imagehash
import numpy as np
import pytest
from PIL import Image

from mosaic.config import Config
from mosaic.index import build_source, load_index
from mosaic.prepare import TILE_FIELDS, measure, reject_reasons
from mosaic.ui import Session, make_server

CONFIG = """\
sources:
  - name: Film
    path: film.mp4
wallpaper: {width_mm: 300, height_mm: 200, dpi: 30}
tile: {width_mm: 50}
prepare:
  filters:
    min_sharpness: 0   # noise tiles are sharp anyway; keep the comment
render:
  target: targets/target.jpg
  max_uses_per_tile: 8      # a number | null = unlimited
"""


@pytest.fixture
def project(tmp_path):
    """A prepared and indexed library of 60 coloured noise tiles, a target, a config."""
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    cfg = Config.load(tmp_path / "config.yaml")
    layout = cfg.layout()
    size = (layout.tile_w_px, layout.tile_h_px)
    tiles = cfg.tiles_dir("film")
    tiles.mkdir(parents=True)
    rng = np.random.default_rng(0)
    metrics, files = [], []
    for i in range(60):
        base = rng.integers(0, 256, 3)
        noise = rng.integers(-90, 90, (size[1], size[0], 1))  # grey noise: contrast
        im = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))
        name = f"scene_{i:06d}.jpg"
        im.save(tiles / name)
        m = {k: round(v, 4) for k, v in measure(np.asarray(im)).items()}
        m["phash"] = str(imagehash.phash(im, hash_size=8))
        metrics.append(m)
        files.append(name)
    reasons = reject_reasons(metrics, cfg["prepare"])
    assert reasons.count("") > 40, reasons
    with (tiles / "tiles.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TILE_FIELDS)
        w.writeheader()
        for i, (name, m, reason) in enumerate(zip(files, metrics, reasons, strict=True)):
            if reason:  # where prepare would have moved it
                (tiles / "_rejected" / reason).mkdir(parents=True, exist_ok=True)
                (tiles / name).replace(tiles / "_rejected" / reason / name)
            w.writerow(
                {"file": name, "film": "Film", "frame": name, "timestamp_s": f"{i}.000",
                 "timecode": f"00:00:{i:02d}.000", "status": "rejected" if reason else "ok",
                 "reason": reason, **m}
            )  # fmt: skip
    # A 160 x 90 px picture area: sharp up to about 80 dpi at 50 mm tiles.
    meta = {"tile_w_px": size[0], "tile_h_px": size[1], "crop": [0, 15, 160, 90]}
    (tiles / "meta.json").write_text(json.dumps(meta))
    (src,) = cfg.sources()
    build_source(cfg, src)
    (tmp_path / "targets").mkdir()
    Image.radial_gradient("L").convert("RGB").resize((300, 200)).save(
        tmp_path / "targets" / "target.jpg"
    )
    return tmp_path


def _serve(project):
    session = Session(project / "config.yaml", preview_width=300, heatmap_width=200)
    srv = make_server(session)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, session


@pytest.fixture
def server(project):
    srv, session = _serve(project)
    yield f"http://127.0.0.1:{srv.server_address[1]}", session
    srv.shutdown()
    srv.server_close()


SECOND = """\
  - name: Second     # a copy of the first film's tiles
    path: second.mp4
"""


def add_second_film(project):
    """What extract, prepare and index do for a second film: the first one's tiles copied."""
    text = (project / "config.yaml").read_text(encoding="utf-8")
    text = text.replace("    path: film.mp4\n", "    path: film.mp4\n" + SECOND, 1)
    (project / "config.yaml").write_text(text, encoding="utf-8")
    cfg = Config.load(project / "config.yaml")
    shutil.copytree(cfg.tiles_dir("film"), cfg.tiles_dir("second"))
    csv_path = cfg.tiles_dir("second") / "tiles.csv"
    csv_path.write_text(
        csv_path.read_text(encoding="utf-8").replace(",Film,", ",Second,"), encoding="utf-8"
    )
    build_source(cfg, cfg.sources(["second"])[0])


@pytest.fixture
def films(project):
    """The project with a second film: the first one's tiles copied, then indexed."""
    add_second_film(project)
    srv, session = _serve(project)
    yield f"http://127.0.0.1:{srv.server_address[1]}", session
    srv.shutdown()
    srv.server_close()


def call(url, body=None, headers=None, ctype="application/json"):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": ctype} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers={**h, **(headers or {})})
    try:
        with urllib.request.urlopen(req) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


MATCH = {"target": "target.jpg", "max_uses_per_tile": 8, "min_distance_cells": 2,
         "candidates": 16, "tint": 0.1, "seed": 1}  # fmt: skip


def test_page_carries_its_icon(server):
    """The tab icon is inline, so it needs no route; it must stay a valid SVG."""
    base, _ = server
    status, page = call(base + "/")
    assert status == 200
    href = re.search(r'<link rel="icon" type="image/svg\+xml" href="([^"]+)"', page.decode())
    assert href and href[1].startswith("data:image/svg+xml,")
    svg = urllib.parse.unquote(href[1].removeprefix("data:image/svg+xml,"))
    root = ET.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg" and root.get("viewBox") == "0 0 32 32"


def test_match_returns_summary_and_images(server):
    base, session = server
    status, body = call(base + "/api/state")
    state = json.loads(body)
    assert status == 200 and state["targets"] == ["target.jpg"]
    assert state["render"]["max_uses_per_tile"] == 8

    status, body = call(base + "/api/match", MATCH)
    res = json.loads(body)
    assert status == 200
    s = res["summary"]
    assert s["cells"] == session.layout.cells
    assert s["max_uses"] <= s["limit"] and s["mean"] >= s["best_mean"]
    for name in ("preview", "coverage_library", "coverage_mosaic"):
        status, data = call(f"{base}/img/{name}?v={res['version']}")
        assert status == 200 and Image.open(io.BytesIO(data)).format == "JPEG"
    status, data = call(base + "/img/preview")
    # As wide as the cells, as high as the wallpaper's aspect asks for.
    lay, (cw, _) = session.layout, session.thumbs(session.layout).size
    assert Image.open(io.BytesIO(data)).size == (
        lay.cols * cw,
        round(lay.cols * cw * lay.height_px / lay.width_px),
    )

    status, body = call(base + "/api/match", {**MATCH, "max_uses_per_tile": None})
    assert json.loads(body)["summary"]["limit"] is None


def test_filters_recount_from_tiles_csv(server):
    base, session = server
    current = session.state()["filters"]
    status, body = call(base + "/api/filters", current)
    res = json.loads(body)
    assert status == 200 and not res["needs_prepare"]
    (film,) = res["films"]
    assert film["new"] == film["now"] and film["frames"] == 60
    assert film["slug"] == "film"
    assert film["max_tile"] == [160, 90]  # the 160 x 90 picture area at 16:9

    status, body = call(base + "/api/filters", {**current, "min_mean_luma": 255})
    res = json.loads(body)
    (film,) = res["films"]
    assert res["needs_prepare"] and film["new"].get("ok", 0) == 0
    sample = res["samples"]["dark"][0]
    assert sample["was"] == "ok"  # newly rejected ones come first
    assert call(base + sample["url"])[0] == 200


def filter_samples(project, **filters):
    srv, session = _serve(project)
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        status, body = call(base + "/api/filters", {**session.state()["filters"], **filters})
        assert status == 200
        return json.loads(body)
    finally:
        srv.shutdown()
        srv.server_close()


def test_filter_samples_come_from_every_film(project):
    add_second_film(project)
    res = filter_samples(project, min_mean_luma=255)
    films = [s["film"] for s in res["samples"]["dark"]]
    # Taken from the films in turn, not all from the one that comes first.
    assert len(films) == 8 and films[:4] == ["Film", "Second", "Film", "Second"]


def test_a_change_in_a_later_film_shows_before_old_rejects_of_the_first(project):
    add_second_film(project)
    # The first film already rejected every tile as dark; only the second one changes.
    path = Config.load(project / "config.yaml").tiles_dir("film") / "tiles.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TILE_FIELDS)
        w.writeheader()
        w.writerows({**r, "status": "rejected", "reason": "dark"} for r in rows)
    res = filter_samples(project, min_mean_luma=255)
    dark = res["samples"]["dark"]
    assert len(dark) == 8 and all(s["film"] == "Second" and s["was"] == "ok" for s in dark)


def test_the_page_shows_the_build_and_asks_for_a_restart_once_the_checkout_moved(
    server, monkeypatch
):
    from mosaic import version

    base, session = server
    session.build = version.Build("0.17.0", "abc1234", False)
    monkeypatch.setattr(version, "commit", lambda: "abc1234")
    st = json.loads(call(base + "/api/state")[1])
    assert st["build"] == {"text": "v0.17.0 · abc1234", "stale": False}
    monkeypatch.setattr(version, "commit", lambda: "def5678")  # a pull or a merge since
    assert json.loads(call(base + "/api/job")[1])["build"]["stale"] is True
    monkeypatch.setattr(version, "commit", lambda: None)  # git gone: no claim either way
    assert json.loads(call(base + "/api/job")[1])["build"]["stale"] is False


def test_the_defaults_the_page_resets_to_are_the_built_in_ones(server, project):
    base, session = server
    state = json.loads(call(base + "/api/state")[1])
    d = state["defaults"]
    assert d["render"] == {"max_uses_per_tile": 8, "min_distance_cells": 4, "same_shot_s": 10,
                           "candidates": 64, "tint": 0.15}  # fmt: skip
    assert d["filters"] == {"min_mean_luma": 23, "max_mean_luma": 235, "max_dark_fraction": 0.85,
                            "min_luma_std": 18, "min_sharpness": 40, "dedupe_enabled": True,
                            "dedupe_max_distance": 10}  # fmt: skip
    # Not what the config says: this one turned the sharpness filter off.
    assert state["filters"]["min_sharpness"] == 0
    # The page sends them like any slider values, and they save as such.
    body = {**values(session), "filters": d["filters"],
            "render": {**values(session)["render"], **d["render"]}}  # fmt: skip
    assert call(base + "/api/filters", d["filters"])[0] == 200
    assert call(base + "/api/save", body)[0] == 200
    cfg = Config.load(project / "config.yaml")
    assert cfg["prepare"]["filters"]["min_sharpness"] == 40
    assert cfg["render"]["min_distance_cells"] == 4 and cfg["render"]["tint"] == 0.15


def test_tile_endpoint_serves_only_listed_tiles(server):
    base, _ = server
    assert call(base + "/tile/film/scene_000000.jpg")[0] == 200
    assert call(base + "/tile/film/tiles.csv")[0] == 404
    assert call(base + "/tile/film/..%2F..%2F..%2Fconfig.yaml")[0] == 404
    assert call(base + "/tile/other/scene_000000.jpg")[0] == 404


def test_save_keeps_comments(server, project):
    base, session = server
    body = {"render": {**MATCH, "max_uses_per_tile": None, "tint": 0.25},
            "filters": {**session.state()["filters"], "min_sharpness": 12}}  # fmt: skip
    status, res = call(base + "/api/save", body)
    assert status == 200
    res = json.loads(res)
    assert "render.tint" in res["changed"] and "prepare.filters.min_sharpness" in res["changed"]
    # The project's values go into its file, the library's into config.yaml.
    text = (project / "projects" / "default.yaml").read_text(encoding="utf-8")
    assert re.search(r"max_uses_per_tile: null +# a number \| null = unlimited", text)
    assert "target: targets/target.jpg" in text and "min_sharpness" not in text
    text = (project / "config.yaml").read_text(encoding="utf-8")
    assert re.search(r"min_sharpness: 12 +# noise tiles are sharp anyway; keep the comment", text)
    assert "render" not in text
    cfg = Config.load(project / "config.yaml")
    assert cfg["render"]["tint"] == 0.25 and cfg["render"]["min_distance_cells"] == 2
    assert session.state()["render"]["tint"] == 0.25


def test_requests_are_checked(server):
    base, _ = server
    assert call(base + "/api/save", {}, ctype="text/plain")[0] == 415
    assert call(base + "/api/state", headers={"Host": "evil.example"})[0] == 403
    status, body = call(base + "/api/match", {**MATCH, "tint": "a lot"})
    assert status == 400 and b"tint" in body
    assert call(base + "/api/match", {**MATCH, "target": "../config.yaml"})[0] == 400


def test_a_client_that_went_away_prints_no_traceback(project, capsys):
    srv, _ = _serve(project)
    try:
        for gone in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            try:
                raise gone()
            except gone:
                srv.handle_error(None, ("127.0.0.1", 1))
        assert capsys.readouterr().err == ""
        try:
            raise ValueError("a real bug")
        except ValueError:
            srv.handle_error(None, ("127.0.0.1", 1))
        assert "a real bug" in capsys.readouterr().err
    finally:
        srv.shutdown()
        srv.server_close()


def upload(base, data, name, ctype="image/png"):
    req = urllib.request.Request(
        base + "/api/targets",
        data=data,
        headers={"Content-Type": ctype, "X-Filename": urllib.parse.quote(name)},
    )
    try:
        with urllib.request.urlopen(req) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def png(colour, size=(120, 80)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "PNG")
    return buf.getvalue()


def test_upload_adds_a_selectable_target(server, project):
    base, _ = server
    status, res = upload(base, png("red"), "Sonnenuntergang am Meer.png")
    assert status == 200 and res["name"] == "Sonnenuntergang-am-Meer.png"
    assert res["targets"] == ["Sonnenuntergang-am-Meer.png", "target.jpg"]
    assert (project / "targets" / "Sonnenuntergang-am-Meer.png").read_bytes() == png("red")

    # The same bytes again reuse the file, other bytes under that name get a new one.
    assert upload(base, png("red"), "Sonnenuntergang am Meer.png")[1]["name"] == res["name"]
    assert upload(base, png("blue"), "Sonnenuntergang am Meer.png")[1]["name"] == (
        "Sonnenuntergang-am-Meer-2.png"
    )

    status, thumb = call(base + "/target/Sonnenuntergang-am-Meer.png")
    assert status == 200 and Image.open(io.BytesIO(thumb)).width <= 320
    status, body = call(base + "/api/match", {**MATCH, "target": res["name"]})
    assert status == 200


def test_upload_is_checked(server, project):
    base, _ = server
    # A path in the file name ends up as a plain name inside targets/.
    status, res = upload(base, png("green"), "../../etc/evil.png")
    assert status == 200 and res["name"] == "evil.png"
    assert (project / "targets" / "evil.png").exists()
    assert not (project / "evil.png").exists()

    assert upload(base, b"not an image", "x.png")[0] == 400
    assert upload(base, png("green"), "x.jpg", ctype="image/jpeg")[0] == 400  # PNG bytes
    assert upload(base, png("green", (8, 8)), "tiny.png")[0] == 400
    assert upload(base, png("green"), "x.png", ctype="text/plain")[0] == 415
    assert call(base + "/target/..%2Fconfig.yaml")[0] == 404
    assert call(base + "/target/missing.png")[0] == 404


@pytest.fixture
def trash(monkeypatch, tmp_path):
    """Stand-in for the system trash, so tests never touch the real one."""
    bin_ = tmp_path / "trash"
    bin_.mkdir()

    def fake(path):
        path = Path(path)
        path.replace(bin_ / path.name)

    monkeypatch.setattr("mosaic.ui.send2trash", fake)
    return bin_


def test_delete_moves_a_target_to_the_trash(server, project, trash):
    base, _ = server
    name = upload(base, png("red"), "red.png")[1]["name"]
    call(base + "/target/" + name)  # fill the thumbnail cache
    status, body = call(base + "/api/match", {**MATCH, "target": name})
    red = json.loads(body)["summary"]["best_mean"]

    status, body = call(base + "/api/targets/delete", {"name": name})
    assert status == 200 and json.loads(body)["targets"] == ["target.jpg"]
    assert (trash / name).exists() and not (project / "targets" / name).exists()
    assert call(base + "/target/" + name)[0] == 404
    assert call(base + "/api/match", {**MATCH, "target": name})[0] == 400

    # A different image under the freed name must not be served from the old caches.
    assert upload(base, png("blue"), "red.png")[1]["name"] == name
    status, thumb = call(base + "/target/" + name)
    r, g, b = Image.open(io.BytesIO(thumb)).convert("RGB").getpixel((5, 5))
    assert b > 240 and r < 15 and g < 15
    status, body = call(base + "/api/match", {**MATCH, "target": name})
    assert json.loads(body)["summary"]["best_mean"] != red


def test_delete_refuses_the_saved_target_and_unknown_names(server, project, trash):
    base, session = server
    assert session.state()["saved_target"] == "target.jpg"
    status, body = call(base + "/api/targets/delete", {"name": "target.jpg"})
    assert status == 400 and b"target of project default" in body
    assert (project / "targets" / "target.jpg").exists()
    for name in ("missing.png", "../config.yaml", None):
        assert call(base + "/api/targets/delete", {"name": name})[0] == 400
    assert not any(trash.iterdir())


def test_match_with_another_wallpaper_size(server):
    base, session = server
    state = session.state()
    assert state["wallpaper"] == {"width_mm": 300, "height_mm": 200, "dpi": 30}
    assert state["dpi_choices"] == [72, 100, 150, 300]
    assert not state["layout"]["needs_prepare"]

    status, body = call(
        base + "/api/match", {**MATCH, "wallpaper": {"width_mm": 300, "height_mm": 400}}
    )
    res = json.loads(body)
    assert status == 200 and res["layout"]["cells"] > state["layout"]["cells"]
    _, data = call(base + "/img/preview")
    w, h = Image.open(io.BytesIO(data)).size
    assert h > w  # portrait wall, portrait preview

    for bad in ({"width_mm": 50, "height_mm": 200}, {"width_mm": 20000, "height_mm": 20000}):
        assert call(base + "/api/match", {**MATCH, "wallpaper": bad})[0] == 400


def test_save_writes_the_wallpaper_size(server, project):
    base, session = server
    body = {"render": MATCH, "filters": session.state()["filters"],
            "wallpaper": {"width_mm": 300, "height_mm": 170}}  # fmt: skip
    status, res = call(base + "/api/save", body)
    res = json.loads(res)
    assert status == 200 and "wallpaper.height_mm" in res["changed"]
    assert Config.load(project / "config.yaml")["wallpaper"]["height_mm"] == 170
    assert (
        res["needs_prepare_size"]
        == session.describe(
            session.layout_for(session.parse_wallpaper({"width_mm": 300, "height_mm": 170}))
        )["needs_prepare"]
    )


# --------------------------------------------------------------- save and apply


@pytest.fixture
def frames(project):
    """Frames for the project's film, so a real prepare can re-cut the tiles."""
    cfg = Config.load(project / "config.yaml")
    d = cfg.frames_dir("film")
    d.mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = ["file,film,source,timestamp_s,timecode,method"]
    for i in range(40):
        base = rng.integers(0, 256, 3)
        # Coarse noise, so the contrast survives scaling the frame down to a tile.
        noise = rng.integers(-90, 90, (18, 32, 1))
        im = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))
        name = f"frame_{i:06d}.jpg"
        im.resize((320, 180), Image.Resampling.NEAREST).save(d / name)
        rows.append(f"{name},Film,film.mp4,{i}.000,00:00:{i:02d}.000,scene")
    (d / "frames.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return project


def wait(session, timeout=120):
    t0 = time.monotonic()
    while session.jobs.running:
        assert time.monotonic() - t0 < timeout, session.jobs.status()
        time.sleep(0.1)
    return session.jobs.status()


def values(session, **changes):
    s = session.state()
    body = {"render": {**MATCH, "max_uses_per_tile": None}, "filters": dict(s["filters"]),
            "wallpaper": s["wallpaper"], "photos": {"enabled": s["photos"]["enabled"]}}  # fmt: skip
    for key, value in changes.items():
        body[key] = {**body.get(key, {}), **value}
    return body


def test_save_alone_starts_no_job(server):
    base, session = server
    status, _ = call(base + "/api/save", values(session))
    assert status == 200 and session.jobs.status() is None
    assert json.loads(call(base + "/api/job")[1])["job"] is None


def test_apply_without_tile_changes_renders(server, project):
    base, session = server
    status, body = call(base + "/api/apply", values(session))
    res = json.loads(body)
    assert status == 200 and res["job"]["steps"] == ["index", "render"]
    job = wait(session)
    assert job["state"] == "done", "\n".join(job["log"])
    assert (project / "output" / "default" / "mosaic.tif").exists()
    assert not (project / "work" / "render" / "canvas.raw").exists()
    assert session.generation == 0  # the index was up to date: nothing to reload
    assert Config.load(project / "config.yaml")["render"]["max_uses_per_tile"] is None


def test_apply_with_new_filters_asks_then_rebuilds(server, frames):
    base, session = server
    before = len(session.index)
    body = values(session, filters={"min_mean_luma": 120})
    status, res = call(base + "/api/apply", body)
    res = json.loads(res)
    assert status == 200 and res["confirm"] == ["prepare", "index", "render"]
    assert "usable" in res["reasons"][0]
    # Nothing is saved or started before the confirmation.
    assert Config.load(frames / "config.yaml")["prepare"]["filters"]["min_mean_luma"] != 120
    assert session.jobs.status() is None

    status, res = call(base + "/api/apply", {**body, "confirm": True})
    assert status == 200, res
    job = wait(session)
    assert job["state"] == "done", "\n".join(job["log"])
    assert session.generation == 1 and session.broken is None
    assert 0 < len(session.index) < before
    assert len(session.index) == sum(r["status"] == "ok" for r in session.films["film"][0])
    assert call(base + "/api/match", MATCH)[0] == 200
    assert (frames / "output" / "default" / "mosaic.tif").exists()


def test_apply_with_new_tile_size_names_the_reason(server):
    _, session = server
    # 150 mm high: 59 x 36 px tiles instead of 59 x 34 px
    steps, reasons = session.plan(values(session, wallpaper={"width_mm": 300, "height_mm": 150}))
    assert steps == ["prepare", "index", "render"]
    assert reasons == [
        "this wallpaper size and resolution need tiles of 59 × 36 px, "
        "the current ones are 59 × 34 px"
    ]


def test_match_with_another_resolution(server):
    base, session = server
    size = {"width_mm": 300, "height_mm": 200}
    status, body = call(base + "/api/match", {**MATCH, "wallpaper": {**size, "dpi": 60}})
    res = json.loads(body)
    assert status == 200, body
    # Same grid (cells follow the millimetres), twice the pixels per tile.
    assert res["layout"]["cells"] == session.state()["layout"]["cells"]
    assert res["layout"]["needs_prepare"]
    assert "at 60 dpi" in res["layout"]["lines"][1]
    for bad in (10, 5000, "150", True):
        assert call(base + "/api/match", {**MATCH, "wallpaper": {**size, "dpi": bad}})[0] == 400
    steps, reasons = session.plan(values(session, wallpaper={**size, "dpi": 60}))
    L = session.layout_for({**size, "dpi": 60})
    assert steps[0] == "prepare" and f"{L.tile_w_px} × {L.tile_h_px} px" in reasons[0]


def test_resolution_beyond_the_film_frames_is_flagged(server):
    base, session = server
    layout = session.state()["layout"]
    assert layout["upscaled"] == [] and 70 < layout["sharp_dpi"] < 90
    assert layout["film_dpi"] == {"film": layout["sharp_dpi"]}  # the one film sets the limit
    size = {"width_mm": 300, "height_mm": 200}
    for dpi, upscaled in ((layout["sharp_dpi"], False), (120, True)):
        res = json.loads(call(base + "/api/match", {**MATCH, "wallpaper": {**size, "dpi": dpi}})[1])
        assert bool(res["layout"]["upscaled"]) == upscaled, dpi
        assert res["layout"]["film_dpi"] == {"film": res["layout"]["sharp_dpi"]}
    assert res["layout"]["upscaled"][0]["film"] == "Film"
    assert res["layout"]["upscaled"][0]["factor"] > 1.4


def test_save_writes_the_resolution(server, project):
    base, session = server
    body = {"render": MATCH, "filters": session.state()["filters"],
            "wallpaper": {"width_mm": 300, "height_mm": 200, "dpi": 72}}  # fmt: skip
    status, res = call(base + "/api/save", body)
    res = json.loads(res)
    assert status == 200 and "wallpaper.dpi" in res["changed"]
    assert res["needs_prepare_size"]
    assert Config.load(project / "config.yaml")["wallpaper"]["dpi"] == 72
    assert session.state()["wallpaper"]["dpi"] == 72


SLOW_STEP = """\
import sys, time
for i in range(1000):
    sys.stderr.write(f"\\rworking: {i % 100:3d}%|##        | {i}/1000")
    sys.stderr.flush()
    time.sleep(0.05)
"""


def test_a_running_job_blocks_saving_and_the_tiles(server):
    base, session = server
    session.jobs.command = lambda step: [sys.executable, "-c", SLOW_STEP]
    body = values(session, filters={"min_mean_luma": 120})
    status, res = call(base + "/api/apply", {**body, "confirm": True})
    assert status == 200 and json.loads(res)["job"]["name"] == "prepare"

    deadline = time.monotonic() + 10
    while not (session.jobs.status()["percent"] or 0) and time.monotonic() < deadline:
        time.sleep(0.05)
    st = json.loads(call(base + "/api/job")[1])
    assert st["job"]["bar"] == "working" and st["job"]["percent"] is not None
    assert "prepare" in st["busy"]
    for path in ("/api/save", "/api/apply"):
        assert call(base + path, body)[0] == 409
    assert call(base + "/api/match", MATCH)[0] == 409
    assert call(base + "/api/filters", session.state()["filters"])[0] == 409

    status, res = call(base + "/api/job/cancel", {})
    assert status == 200
    job = wait(session, 15)
    assert job["state"] == "cancelled" and job["name"] == "prepare"
    # An unfinished prepare leaves the tiles unusable until the next Save and apply.
    status, res = call(base + "/api/match", MATCH)
    assert status == 409 and b"prepare did not finish" in res
    assert session.plan(values(session))[0][0] == "prepare"


def test_a_failing_step_ends_the_job_with_its_output(server, project):
    base, session = server
    session.jobs.command = lambda step: [
        sys.executable, "-c", f"print('{step} starts'); raise SystemExit('{step}: no luck')"
    ]  # fmt: skip
    (project / "work" / "render").mkdir(parents=True)
    (project / "work" / "render" / "canvas.raw").write_bytes(b"x")
    call(base + "/api/apply", values(session))
    job = wait(session, 15)
    assert job["state"] == "failed" and job["name"] == "index"
    assert "index: no luck" in job["error"] and job["log"] == ["index starts", "index: no luck"]
    assert session.broken is None  # index wrote nothing, the library is as it was
    assert call(base + "/api/match", MATCH)[0] == 200


def add_photos(project, names):
    """Photos with coarse noise, in subfolders, so they pass the filters as tiles."""
    rng = np.random.default_rng(len(names))
    for name in names:
        path = project / "photos" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        small = rng.integers(0, 256, 3) + rng.integers(-90, 90, (30, 40, 1))
        im = Image.fromarray(np.clip(small, 0, 255).astype(np.uint8))
        im.resize((320, 240), Image.Resampling.NEAREST).save(path)


def test_the_photo_switch_needs_photos(server, project):
    base, session = server
    photos = session.state()["photos"]
    assert photos == {"enabled": False, "loaded": False, "dir": "photos", "count": 0}
    status, body = call(base + "/api/save", values(session, photos={"enabled": True}))
    assert status == 400 and b"no photos in photos" in body
    assert not Config.load(project / "config.yaml").photos_enabled


def test_switching_the_photos_on_and_off(server, project):
    base, session = server
    add_photos(project, [f"{y}/p{i}.jpg" for y in (2023, 2024) for i in range(8)])
    assert session.state()["photos"]["count"] == 16
    film_csv = project / "work" / "tiles" / "film" / "tiles.csv"
    film_mtime = film_csv.stat().st_mtime_ns

    on = values(session, photos={"enabled": True})
    assert session.plan(on) == (
        ["prepare-photos", "index", "render"],
        ["the photos have not been cut into tiles yet"],
    )
    status, body = call(base + "/api/apply", on)  # no confirmation: the films stay
    assert status == 200 and json.loads(body)["job"]["steps"][0] == "prepare-photos"
    job = wait(session)
    assert job["state"] == "done", "\n".join(job["log"])
    assert session.generation == 1 and session.broken is None
    assert "photos" in session.films and "Photos" in session.index.films
    assert session.state()["photos"] | {"count": 0} == {
        "enabled": True, "loaded": True, "dir": "photos", "count": 0,
    }  # fmt: skip
    assert film_csv.stat().st_mtime_ns == film_mtime  # the films were not re-cut
    (photos,) = [f for f in session.filters(session.state()["filters"])["films"]
                 if f["kind"] == "photos"]  # fmt: skip
    assert photos["film"] == "Photos" and photos["frames"] == 16

    assert session.plan(on)[0] == ["index", "render"]
    add_photos(project, ["2024/new.jpg"])
    assert session.plan(on)[1] == [
        "photos were added, changed or removed since they were cut into tiles"
    ]

    # Prepared once, the photos stay in the library: the switch is live, like a film's.
    off = values(session, photos={"enabled": False})
    assert session.plan(off) == (["index", "render"], [])
    status, body = call(base + "/api/match", {**MATCH, "photos": {"enabled": False}})
    assert status == 200 and used_films(session) == {"film"}
    status, body = call(base + "/api/match", {**MATCH, "photos": {"enabled": True}})
    assert status == 200 and "photos" in used_films(session)
    assert session.generation == 1  # no reload for either
    status, body = call(base + "/api/save", off)
    assert status == 200 and not Config.load(project / "config.yaml").photos_enabled
    assert session.refresh() is False and session.photos_loaded
    status, body = call(base + "/api/match", MATCH)  # without a choice: the saved one
    assert "photos" not in used_films(session)


def used_films(session):
    """The films of the tiles the last match placed."""
    return {session.index.slugs[i] for i in session._last[1].tiles.reshape(-1)}


def test_a_film_switched_off_leaves_the_preview_at_once(films):
    base, session = films
    state = session.state()
    assert [(f["slug"], f["enabled"]) for f in state["films"]] == [("film", True), ("second", True)]
    per_film = state["films"][0]["tiles"]
    assert per_film > 40 and state["films"][1]["tiles"] == per_film

    status, body = call(base + "/api/match", MATCH)
    assert status == 200 and json.loads(body)["summary"]["library"] == 2 * per_film
    assert used_films(session) == {"film", "second"}

    use = json.loads(body)["films"]
    assert sum(u["cells"] for u in use.values()) == session.layout.cells
    assert use["film"]["tiles"] == len({i for i in session._last[1].tiles.reshape(-1)
                                        if session.index.slugs[i] == "film"})  # fmt: skip

    status, body = call(base + "/api/match", {**MATCH, "films": {"second": False}})
    res = json.loads(body)
    assert status == 200 and res["summary"]["library"] == per_film
    assert used_films(session) == {"film"} and list(res["films"]) == ["film"]
    status, body = call(base + "/api/match", {**MATCH, "films": {"film": False, "second": True}})
    assert status == 200 and used_films(session) == {"second"}
    # Nothing was saved, and the library was not reloaded for it.
    assert session.generation == 0
    assert all(src.enabled for src in Config.load(session.config_path).sources())


def test_the_film_switch_is_checked(films):
    base, _ = films
    off = {"film": False, "second": False}
    status, body = call(base + "/api/match", {**MATCH, "films": off})
    assert status == 400 and b"switch on at least one film" in body
    status, body = call(base + "/api/match", {**MATCH, "films": {"third": True}})
    assert status == 400 and b"unknown film" in body
    status, body = call(base + "/api/match", {**MATCH, "films": {"film": "no"}})
    assert status == 400 and b"true or false" in body
    status, body = call(base + "/api/match", {**MATCH, "films": ["film"]})
    assert status == 400


def test_saving_a_film_switch_writes_the_config(films, project):
    base, session = films
    status, body = call(base + "/api/save", values(session, films={"second": False}))
    assert status == 200 and "films.second" in json.loads(body)["changed"]
    text = (project / "config.yaml").read_text(encoding="utf-8")
    assert "- name: Second     # a copy of the first film's tiles" in text
    assert "enabled: false" not in text and "# noise tiles are sharp anyway" in text
    project_file = project / "projects" / "default.yaml"
    assert "films_off:\n  - Second" in project_file.read_text(encoding="utf-8")
    cfg = Config.load(project / "config.yaml")
    assert [s.slug for s in cfg.sources()] == ["film", "second"]  # still in the library
    assert [s.slug for s in cfg.mosaic_sources()] == ["film"]
    assert set(load_index(cfg).slugs) == {"film"}  # what "mosaic render" uses
    assert [f["enabled"] for f in session.state()["films"]] == [True, False]
    assert len(session.index) == 2 * session.state()["films"][0]["tiles"]  # still loaded

    # A match without a choice follows the saved one.
    status, _ = call(base + "/api/match", MATCH)
    assert status == 200 and used_films(session) == {"film"}
    # Saving refuses a mosaic without tiles and leaves the config alone.
    status, body = call(base + "/api/save", values(session, films={"film": False}))
    assert status == 400 and Config.load(project / "config.yaml").mosaic_sources()

    status, body = call(base + "/api/save", values(session, films={"second": True}))
    assert status == 200 and json.loads(body)["changed"] == ["films.second"]  # only
    assert "films_off" not in project_file.read_text(encoding="utf-8")
    assert len(Config.load(project / "config.yaml").mosaic_sources()) == 2


def test_apply_with_a_film_switched_off_only_renders(films, project):
    base, session = films
    body = values(session, films={"film": False})
    assert session.plan(body) == (["index", "render"], [])
    status, res = call(base + "/api/apply", body)
    assert status == 200
    job = wait(session)
    assert job["state"] == "done", "\n".join(job["log"])
    assert session.broken is None and session.generation == 0  # nothing to reload
    assert {f["slug"]: f["enabled"] for f in session.state()["films"]} == {
        "film": False, "second": True,
    }  # fmt: skip


# ------------------------------------------- changes made on the command line


def test_a_film_added_on_the_command_line_is_picked_up(server, project):
    base, session = server
    assert session.refresh() is False and session.generation == 0  # nothing changed
    add_second_film(project)
    status, body = call(base + "/api/job")  # what the page asks every few seconds
    assert status == 200 and json.loads(body)["generation"] == 1
    assert session.broken is None and "Second" in session.index.films
    assert [f["slug"] for f in session.state()["films"]] == ["film", "second"]
    assert session.refresh() is False and session.generation == 1  # once, not every time


def test_a_source_without_index_yet_is_loaded_without_it(server, project):
    _, session = server
    text = (project / "config.yaml").read_text(encoding="utf-8")
    text = text.replace("    path: film.mp4\n", "    path: film.mp4\n" + SECOND, 1)
    (project / "config.yaml").write_text(text, encoding="utf-8")
    assert session.refresh() is True  # the new entry, before extract has run
    assert session.broken is None and set(session.index.films) == {"Film"}
    assert session.refresh() is False


def test_the_pages_own_save_is_no_outside_change(server, project):
    base, session = server
    add_photos(project, ["p0.jpg"])
    status, _ = call(base + "/api/save", values(session, photos={"enabled": True}))
    assert status == 200 and session.cfg.photos_enabled
    # The photos join the library at the next index of Save and apply, not now.
    assert session.refresh() is False and session.generation == 0
    assert "photos" not in session.sources


def test_an_unreadable_config_or_library_does_not_break_the_page(server, project):
    base, session = server
    config = project / "config.yaml"
    good = config.read_text(encoding="utf-8")
    config.write_text("sources: [\n", encoding="utf-8")  # an editor halfway through
    assert session.refresh() is False and session.broken is None
    # Valid YAML, but a film half added: no path yet, or an empty list item.
    for half in ("  - name: Encanto\n", "  -\n"):
        config.write_text(good.replace("sources:\n", "sources:\n" + half, 1), encoding="utf-8")
        assert session.refresh() is False and session.broken is None
        status, body = call(base + "/api/job")
        assert status == 200, body

    config.write_text(good, encoding="utf-8")
    index = project / "work" / "index" / "film.npz"
    saved = index.read_bytes()
    with np.load(index) as z:
        data = {k: z[k] for k in z.files}
    np.savez(index, **{**data, "grid": np.array(int(data["grid"]) + 1)})
    assert session.refresh() is True
    assert session.broken and "grid" in session.broken
    assert session.refresh() is False  # not tried again until something changes
    status, _ = call(base + "/api/match", MATCH)
    assert status == 409  # the preview pauses and says why

    index.write_bytes(b"not an index")  # damaged
    assert session.refresh() is True and "could not be loaded" in session.broken

    index.write_bytes(saved)  # e.g. index run again
    assert session.refresh() is True and session.broken is None
    assert call(base + "/api/match", MATCH)[0] == 200


def test_match_cuts_the_target_where_the_crop_says(server):
    base, session = server
    status, body = call(base + "/api/match", MATCH)
    full = json.loads(body)
    t = full["target"]
    assert t["name"] == "target.jpg" and t["size"] == [300, 200]
    assert t["crop"] == {"center": [0.5, 0.5], "zoom": 1.0} and t["max_zoom"] > 2
    assert full["layout"]["grid_aspect"] == pytest.approx(
        session.layout.grid_w_px / session.layout.grid_h_px
    )
    assert full["layout"]["print"] == [0, 0, 1, 1]

    corner = {**MATCH, "crop": {"center": [0, 0], "zoom": 2}}
    status, body = call(base + "/api/match", corner)
    zoomed = json.loads(body)
    assert status == 200 and zoomed["target"]["box"][:2] == [0, 0]
    assert zoomed["target"]["box"][2] == pytest.approx(0.5, abs=0.01)
    # The crop is part of the caches' keys: another crop, another target and match.
    assert zoomed["summary"]["best_mean"] != full["summary"]["best_mean"]
    assert len(session._targets) == 2
    # Beyond the limit the zoom is capped, not refused.
    status, body = call(base + "/api/match", {**MATCH, "crop": {"center": [0.5, 0.5], "zoom": 99}})
    assert json.loads(body)["target"]["crop"]["zoom"] == t["max_zoom"]

    for crop in ({"zoom": 0.5}, {"center": [2, 0]}, {"zoom": 2, "x": 1}, "middle"):
        status, body = call(base + "/api/match", {**MATCH, "crop": crop})
        assert status == 400, crop


def test_saving_crops_writes_them_per_target(server, project):
    base, session = server
    name = upload(base, png("red"), "red.v2.png")[1]["name"]
    assert session.state()["target_crops"] == {}
    call(base + "/api/save", values(session))  # the other values, written once
    crops = {"target.jpg": {"center": [0.3, 0.5], "zoom": 1.5},
             name: {"center": [0.5, 0.5], "zoom": 2}, "gone.jpg": {"zoom": 3}}  # fmt: skip
    status, body = call(base + "/api/save", {**values(session), "crops": crops})
    assert status == 200
    assert sorted(json.loads(body)["changed"]) == [
        f"render.target_crops.{name}",
        "render.target_crops.target.jpg",
    ]
    text = (project / "projects" / "default.yaml").read_text(encoding="utf-8")
    assert "# a number | null = unlimited" in text and "gone.jpg" not in text
    assert session.state()["target_crops"] == {
        "target.jpg": {"center": [0.3, 0.5], "zoom": 1.5},
        name: {"center": [0.5, 0.5], "zoom": 2.0},
    }
    # The CLI reads the same crop for the target it renders.
    cfg = Config.load(project / "config.yaml")
    assert cfg.target_crop(project / "targets" / "target.jpg").zoom == 1.5

    # A target the request leaves out, or sends as null, is centred again.
    status, body = call(base + "/api/save", {**values(session), "crops": {name: None}})
    assert sorted(json.loads(body)["changed"]) == [
        f"render.target_crops.{name}",
        "render.target_crops.target.jpg",
    ]
    assert session.state()["target_crops"] == {}
    # Without crops, a save leaves them alone.
    call(base + "/api/save", {**values(session), "crops": {name: {"zoom": 2}}})
    call(base + "/api/save", values(session))
    assert list(session.state()["target_crops"]) == [name]
    status, body = call(base + "/api/save", {**values(session), "crops": {name: {"zoom": 0}}})
    assert status == 400 and b"zoom" in body


def test_deleting_a_target_drops_its_crop(server, project, trash):
    base, session = server
    name = upload(base, png("red"), "red.png")[1]["name"]
    call(base + "/api/save", {**values(session), "crops": {name: {"zoom": 2}}})
    assert name in session.state()["target_crops"]
    status, _ = call(base + "/api/targets/delete", {"name": name})
    assert status == 200 and session.state()["target_crops"] == {}
    assert name not in (project / "projects" / "default.yaml").read_text(encoding="utf-8")
    # A new upload under the freed name starts centred.
    assert upload(base, png("blue"), "red.png")[1]["name"] == name
    assert session.state()["target_crops"] == {}


def test_the_command_line_uses_the_saved_crop(project, capsys):
    from mosaic.cli import main

    with (project / "projects" / "default.yaml").open("a", encoding="utf-8") as fh:
        fh.write("  target_crops:\n    target.jpg: {center: [0.2, 0.5], zoom: 2}\n")
    main(["-c", str(project / "config.yaml"), "coverage", "--out", str(project / "cov")])
    assert "target crop    centre 0.20, 0.50, zoom 2.00" in capsys.readouterr().out
    assert (project / "cov" / "coverage_library.jpg").exists()


# ---------------------------------------------------------------------- projects


def project_file(project, name="default"):
    return project / "projects" / f"{name}.yaml"


def test_a_new_project_keeps_its_own_values_over_the_same_library(films, project, capsys):
    from mosaic.cli import main

    base, session = films
    state = session.state()
    assert (state["project"], state["projects"]) == ("default", ["default"])
    assert state["project_file"] == "projects/default.yaml"
    index = session.index
    red = upload(base, png("red"), "red.png")[1]["name"]

    # "Save as": the page's values, unsaved ones included, under a new name.
    body = values(session, render={"target": red, "tint": 0.25},
                  wallpaper={"width_mm": 300, "height_mm": 170})  # fmt: skip
    body |= {"films": {"second": False}, "crops": {red: {"center": [0.5, 0.5], "zoom": 2}}}
    status, res = call(base + "/api/projects/new", {"name": "Small Wall", "values": body})
    st = json.loads(res)
    assert status == 200 and st["project"] == "small-wall"
    assert st["projects"] == ["default", "small-wall"]
    assert st["render"]["target"] == red and st["wallpaper"]["height_mm"] == 170
    assert [f["enabled"] for f in st["films"]] == [True, False]
    assert st["target_crops"] == {red: {"center": [0.5, 0.5], "zoom": 2.0}}
    assert "project: small-wall" in (project / "config.yaml").read_text(encoding="utf-8")
    # The old project stays as it was saved; the library was not loaded again.
    default = Config.load(project / "config.yaml", "default")
    assert default["render"]["tint"] != 0.25 and default["wallpaper"]["height_mm"] == 200
    assert not default.films_off and session.index is index and session.generation == 0
    # The new file started as a copy, so its comments came along.
    assert "# a number | null = unlimited" in project_file(project, "small-wall").read_text()

    # Switching back loads the other values, again without a reload.
    status, res = call(base + "/api/projects/switch", {"name": "default"})
    st = json.loads(res)
    assert status == 200 and st["project"] == "default" and st["render"]["target"] == "target.jpg"
    assert [f["enabled"] for f in st["films"]] == [True, True]
    assert session.index is index and session.generation == 0 and session.jobs.project == "default"

    # The command line renders either one, each into its own output folder.
    cfg = ["-c", str(project / "config.yaml")]
    main([*cfg, "coverage"])
    out_default = capsys.readouterr().out
    main([*cfg, "-p", "small-wall", "coverage"])
    out_small = capsys.readouterr().out
    assert (project / "output" / "default" / "coverage_library.jpg").exists()
    assert (project / "output" / "small-wall" / "coverage_library.jpg").exists()
    assert "target crop    centre 0.50, 0.50, zoom 2.00" in out_small
    assert "target crop" not in out_default
    lib = re.compile(r"library +(\d+) tiles")
    assert int(lib.search(out_default)[1]) == 2 * int(lib.search(out_small)[1])

    main([*cfg, "projects"])
    listing = capsys.readouterr().out
    assert "* default " in listing and "  small-wall " in listing
    assert "red.png · 300 × 170 mm at 30 dpi · 1 film(s) off" in listing


def test_render_refuses_tiles_cut_for_another_projects_size(server, project):
    from mosaic.cli import main

    base, session = server
    status, _ = call(
        base + "/api/projects/new",
        {"name": "fine", "values": values(session, wallpaper={"width_mm": 300, "height_mm": 200,
                                                              "dpi": 60})},
    )  # fmt: skip
    assert status == 200
    # The page previews it at once, but says that render needs new tiles.
    assert session.state()["layout"]["needs_prepare"]
    assert session.plan(values(session))[0][0] == "prepare"
    with pytest.raises(SystemExit, match="re-run 'mosaic prepare'"):
        main(["-c", str(project / "config.yaml"), "render", "--grid", "2x2"])
    # The project whose size the tiles were cut for still renders.
    main(["-c", str(project / "config.yaml"), "-p", "default", "render", "--grid", "2x2"])
    assert (project / "output" / "default" / "mosaic.tif").exists()
    assert not (project / "output" / "fine").exists()


def test_rename_and_delete_projects(server, project, trash):
    base, session = server
    status, body = call(base + "/api/projects/delete", {"name": "default"})
    assert status == 400 and b"last project" in body
    call(base + "/api/projects/new", {"name": "b"})
    (project / "output" / "b").mkdir(parents=True)
    (project / "output" / "b" / "mosaic.tif").write_bytes(b"x")

    for old, new in (("b", "default"), ("b", "../.."), ("../config", "c"), ("b", None)):
        assert call(base + "/api/projects/rename", {"name": old, "new_name": new})[0] == 400
    status, body = call(base + "/api/projects/rename", {"name": "b", "new_name": "Hall C"})
    st = json.loads(body)
    assert status == 200 and st["project"] == "hall-c" and st["projects"] == ["default", "hall-c"]
    assert project_file(project, "hall-c").exists() and not project_file(project, "b").exists()
    assert (project / "output" / "hall-c" / "mosaic.tif").exists()  # the renders moved along
    assert session.cfg.output_dir == project / "output" / "hall-c"

    status, body = call(base + "/api/projects/delete", {"name": "hall-c"})
    st = json.loads(body)
    assert status == 200 and st["project"] == "default" and st["projects"] == ["default"]
    assert (trash / "hall-c.yaml").exists()
    assert (project / "output" / "hall-c" / "mosaic.tif").exists()  # renders stay
    assert "project: default" in (project / "config.yaml").read_text(encoding="utf-8")
    assert call(base + "/api/projects/switch", {"name": "hall-c"})[0] == 400


def test_a_target_any_project_uses_cannot_be_deleted(server, project, trash):
    base, session = server
    red = upload(base, png("red"), "red.png")[1]["name"]
    blue = upload(base, png("blue"), "blue.png")[1]["name"]
    crop = {blue: {"center": [0.5, 0.5], "zoom": 2}}
    call(base + "/api/save", {**values(session), "crops": crop})
    body = {**values(session, render={"target": red}), "crops": crop}
    call(base + "/api/projects/new", {"name": "red", "values": body})
    call(base + "/api/projects/switch", {"name": "default"})

    status, body = call(base + "/api/targets/delete", {"name": red})
    assert status == 400 and b"target of project red" in body and not any(trash.iterdir())
    # One that no project names goes, and its crop leaves every project.
    status, _ = call(base + "/api/targets/delete", {"name": blue})
    assert status == 200 and (trash / blue).exists()
    for name in ("default", "red"):
        assert blue not in project_file(project, name).read_text(encoding="utf-8")


def test_project_changes_are_refused_while_a_job_runs(server):
    base, session = server
    session.jobs.command = lambda step: [sys.executable, "-c", SLOW_STEP]
    call(base + "/api/projects/new", {"name": "b"})
    status, _ = call(base + "/api/apply", values(session))
    assert status == 200 and session.jobs.running
    requests = [("switch", {"name": "default"}), ("new", {"name": "c"}),
                ("rename", {"name": "b", "new_name": "c"}), ("delete", {"name": "b"})]  # fmt: skip
    for path, body in requests:
        status, res = call(f"{base}/api/projects/{path}", body)
        assert status == 409 and b"job is running" in res, path
    call(base + "/api/job/cancel", {})
    wait(session, 15)
    assert session.cfg.project == "b" and session.projects() == ["b", "default"]


def test_values_for_another_project_are_not_saved(server, project):
    base, session = server
    call(base + "/api/projects/new", {"name": "b"})
    body = {**values(session, render={"tint": 0.3}), "project": "default"}
    for path in ("/api/save", "/api/apply"):
        status, res = call(base + path, body)
        assert status == 409 and b"b is active now" in res
    assert Config.load(project / "config.yaml", "default")["render"]["tint"] != 0.3
    assert call(base + "/api/save", {**body, "project": "b"})[0] == 200


def test_a_project_changed_outside_the_page_is_picked_up(server, project):
    from mosaic.config import save_project_choice, save_values

    base, session = server
    assert session.refresh() is False
    save_values(project_file(project), {"render.tint": 0.27})  # an editor
    status, body = call(base + "/api/job")
    st = json.loads(body)
    assert st["project_generation"] == 1 and st["generation"] == 0  # values, not the library
    assert session.cfg["render"]["tint"] == 0.27
    assert session.refresh() is False

    shutil.copy(project_file(project), project_file(project, "other"))
    save_values(project_file(project, "other"), {"render.tint": 0.05})
    save_project_choice(project / "config.yaml", "other")  # e.g. "mosaic -p other ui"
    st = json.loads(call(base + "/api/job")[1])
    assert st["project"] == "other" and st["project_generation"] == 2
    assert session.cfg["render"]["tint"] == 0.05 and session.jobs.project == "other"


# ------------------------------------------------------------------- catalog


def _catalog(project, session, films, duration=3600.0):
    """Catalog entries for the project folder itself, as ``mosaic catalog`` writes them.

    ``films`` maps a file name to the features of its samples.
    """
    import mosaic.catalog as catalog

    text = (project / "config.yaml").read_text(encoding="utf-8")
    (project / "config.yaml").write_text("paths: {catalog_dirs: ['.']}\n" + text, encoding="utf-8")
    cfg = Config.load(project / "config.yaml")
    store = catalog.store_dir(cfg, project)
    stat = (project / "config.yaml").stat()
    for name, features in films.items():
        f = np.asarray(features, dtype=np.float32)
        entry = catalog.Entry(
            project / name, name, duration, len(f), np.arange(len(f), dtype=float), f,
            f.reshape(len(f), -1, 3).mean(axis=1), 1.0,
        )  # fmt: skip
        catalog.write_entry(catalog.entry_file(store, name), entry, stat, {})


def _range_cells(session, body):
    """The largest colour range of the target and the features of its cells."""
    from mosaic.coverage import cell_colours

    with session.lock:
        _, _, target, _, a, _, _ = session._assignment(body)
    _, names = cell_colours(target)
    name = max(set(names), key=names.count)
    feats = target.features.reshape(-1, target.features.shape[-1])
    return name, feats[[i for i, n in enumerate(names) if n == name]]


def test_match_lists_every_colour_range_of_the_target(server):
    base, session = server
    res = json.loads(call(base + "/api/match", MATCH)[1])
    ranges = res["ranges"]
    assert sum(r["cells"] for r in ranges) == res["summary"]["cells"]
    assert all(r["mean"] >= r["best"] and r["repeat"] >= 1 for r in ranges)
    assert {g["name"] for g in res["gaps"]} <= {r["name"] for r in ranges}
    state = json.loads(call(base + "/api/state")[1])
    assert state["catalog"] == {"folders": [], "films": 0}


def test_the_catalog_names_the_films_that_would_improve_a_range(server, project):
    base, session = server
    name, cells = _range_cells(session, MATCH)
    # A strong red: far from every cell of the grey gradient the target is.
    far = np.tile(np.array([50.0, 80.0, 60.0], dtype=np.float32), (3, cells.shape[1] // 3))
    _catalog(project, session, {"fits.mp4": cells, "far.mp4": far, "film.mp4": cells})
    assert json.loads(call(base + "/api/state")[1])["catalog"]["films"] == 3

    status, body = call(base + "/api/catalog/candidates", {**MATCH, "range": name})
    res = json.loads(body)
    assert status == 200, res
    assert res["range"] == name and res["cells"] == len(cells) and res["searched"] == 3
    # film.mp4 is the library's Film, which the mosaic uses: it adds nothing new.
    assert [f["name"] for f in res["films"]] == ["fits.mp4"]
    fits = res["films"][0]
    assert fits["value"] > 0 and fits["after"] < fits["before"] and fits["library"] is None


def test_a_switched_off_library_film_is_a_candidate(films):
    base, session = films
    project = session.config_path.parent
    name, cells = _range_cells(session, MATCH)
    _catalog(project, session, {"film.mp4": cells})
    # Only Second in the mosaic: Film, the same file as film.mp4, is switched off.
    body = {**MATCH, "range": name, "films": {"film": False}}
    status, res = call(base + "/api/catalog/candidates", body)
    found = json.loads(res)["films"]
    assert status == 200 and [(f["name"], f["library"]) for f in found] == [("film.mp4", "film")]
    body["films"] = {"film": True}
    assert json.loads(call(base + "/api/catalog/candidates", body)[1])["films"] == []


def test_one_catalog_search_at_a_time_and_a_range_is_checked(server, project):
    base, session = server
    name, cells = _range_cells(session, MATCH)
    _catalog(project, session, {"fits.mp4": cells})
    assert session._catalog_lock.acquire()
    try:
        status, body = call(base + "/api/catalog/candidates", {**MATCH, "range": name})
        assert status == 409 and b"running already" in body
    finally:
        session._catalog_lock.release()
    assert call(base + "/api/catalog/candidates", {**MATCH, "range": "no such"})[0] == 400
    assert call(base + "/api/catalog/candidates", MATCH)[0] == 400


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_the_scenes_of_a_candidate_are_read_from_its_file(server, project):
    import subprocess

    base, session = server
    name, cells = _range_cells(session, MATCH)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=10:d=4",
         "-pix_fmt", "yuv420p", str(project / "clip.mp4")],
        check=True,
    )  # fmt: skip
    # Three samples at 0, 1 and 2 s that match the range; the file is 4 s long.
    _catalog(project, session, {"clip.mp4": cells[:3], "gone.mp4": cells[:2]}, duration=4.0)
    body = {**MATCH, "range": name, "film": "clip.mp4"}
    status, res = call(base + "/api/catalog/scenes", body)
    res = json.loads(res)
    assert status == 200, res
    assert res["film"] == "clip.mp4" and len(res["scenes"]) == 3 and res["missing"] == 0
    first = res["scenes"][0]
    assert first["cells"] >= res["scenes"][-1]["cells"] and first["timecode"].count(":") == 2
    head, data = first["image"].split(",", 1)
    assert head == "data:image/jpeg;base64"
    assert Image.open(io.BytesIO(base64.b64decode(data))).size[0] == 320
    # Beside the samples (0, 1, 2 s), frames 2 s away: only 3 s is in the film and
    # on no other sample (4 s is past the end, 0 s and 2 s are samples).
    beside = {sc["time"]: [n["offset"] for n in sc["neighbours"]] for sc in res["scenes"]}
    assert beside == {0.0: [], 1.0: [2.0], 2.0: []}
    (one,) = [sc for sc in res["scenes"] if sc["time"] == 1.0]
    assert one["neighbours"][0]["image"].startswith("data:image/jpeg;base64,")

    # Only a candidate of this range, by name: never a path.
    assert call(base + "/api/catalog/scenes", {**body, "film": "../config.yaml"})[0] == 400
    assert call(base + "/api/catalog/scenes", {**body, "film": ""})[0] == 400
    status, res = call(base + "/api/catalog/scenes", {**body, "film": "gone.mp4"})
    assert status == 409 and b"drive" in res  # in the catalog, not on disk


def _fake_steps(session, fail_at=None):
    """Steps that only succeed, or fail at one step: no film is really extracted."""
    ok = [sys.executable, "-c", "pass"]
    fail = [sys.executable, "-c", "raise SystemExit(1)"]
    session.jobs.command = lambda step: fail if step == fail_at else ok


def _wait_job(session):
    t0 = time.monotonic()
    while session.jobs.running:
        assert time.monotonic() - t0 < 30, "the job did not end"
        time.sleep(0.05)
    return session.jobs.status()


def _two_projects(project):
    (project / "projects" / "other.yaml").write_text(
        (project / "projects" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )


def test_catalog_films_join_the_library_on_in_this_project_off_in_others(server, project):
    base, session = server
    _two_projects(project)
    name, cells = _range_cells(session, MATCH)
    (project / "new.mp4").write_bytes(b"a film")
    _catalog(project, session, {"new.mp4": cells, "film.mp4": cells})
    _fake_steps(session)
    body = {"project": "default", "films": [{"film": "new.mp4", "name": "  New   Film  "}]}
    status, res = call(base + "/api/catalog/add", body)
    res = json.loads(res)
    assert status == 200, res
    assert res["added"] == ["New Film"] and res["job"]["films"] == ["new-film"]
    assert res["job"]["steps"] == ["extract-films", "prepare-films", "index"]
    assert _wait_job(session)["state"] == "done"
    cfg = Config.load(project / "config.yaml")
    (src,) = [s for s in cfg.sources() if s.slug == "new-film"]
    assert src.path == (project / "new.mp4").resolve() and src.enabled
    other = Config.load(project / "config.yaml", "other")
    assert other.films_off == {"New Film"}
    assert "new-film" in session.sources  # the session took the new source


def test_a_failed_or_cancelled_addition_is_taken_back(server, project):
    base, session = server
    _two_projects(project)
    before = (project / "config.yaml").read_text(encoding="utf-8")
    other = (project / "projects" / "other.yaml").read_text(encoding="utf-8")
    _, cells = _range_cells(session, MATCH)
    (project / "new.mp4").write_bytes(b"a film")
    _catalog(project, session, {"new.mp4": cells})
    before = (project / "config.yaml").read_text(encoding="utf-8")
    _fake_steps(session, fail_at="extract-films")
    body = {"project": "default", "films": [{"film": "new.mp4", "name": "New"}]}
    assert call(base + "/api/catalog/add", body)[0] == 200
    assert _wait_job(session)["state"] == "failed"
    assert (project / "config.yaml").read_text(encoding="utf-8") == before
    assert (project / "projects" / "other.yaml").read_text(encoding="utf-8") == other


def test_adding_films_is_checked(server, project):
    base, session = server
    _, cells = _range_cells(session, MATCH)
    (project / "new.mp4").write_bytes(b"a film")
    _catalog(project, session, {"new.mp4": cells, "film.mp4": cells, "gone.mp4": cells})
    _fake_steps(session)

    def add(films, project_name="default"):
        status, res = call(base + "/api/catalog/add", {"project": project_name, "films": films})
        return status, json.loads(res).get("error", "")

    assert add([])[0] == 400
    assert add([{"film": "../config.yaml", "name": "X"}])[0] == 400  # a name, never a path
    assert "library already" in add([{"film": "film.mp4", "name": "X"}])[1]
    assert "taken" in add([{"film": "new.mp4", "name": "Film"}])[1]  # the library's Film
    assert "taken" in add([{"film": "new.mp4", "name": "Photos"}])[1]
    assert add([{"film": "new.mp4", "name": "   "}])[0] == 400
    assert "control" in add([{"film": "new.mp4", "name": "A\x00B"}])[1]
    assert add([{"film": "new.mp4", "name": "x" * 121}])[0] == 400
    assert add([{"film": "new.mp4", "name": f"F{i}"} for i in range(11)])[0] == 400
    assert add([{"film": "gone.mp4", "name": "Gone"}])[0] == 409  # its file is not there
    assert add([{"film": "new.mp4", "name": "New"}], "other")[0] == 409  # another project's
    two = [{"film": "new.mp4", "name": "New"}, {"film": "new.mp4", "name": "Again"}]
    assert "library already" in add(two)[1]
    assert "New" not in (project / "config.yaml").read_text(encoding="utf-8")  # nothing written


def test_the_catalog_is_updated_as_a_job(server, project):
    base, session = server
    status, res = call(base + "/api/catalog/update", {})
    assert status == 400 and b"catalog_dirs" in res
    _catalog(project, session, {})
    _fake_steps(session)
    status, res = call(base + "/api/catalog/update", {})
    assert status == 200 and json.loads(res)["job"]["steps"] == ["catalog"]
    assert _wait_job(session)["state"] == "done"
