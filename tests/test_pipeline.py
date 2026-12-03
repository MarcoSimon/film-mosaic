"""End to end on a synthetic, letterboxed test video (needs ffmpeg and libvips)."""

import shutil
import subprocess

import pytest
import pyvips
from PIL import Image

from mosaic.cli import main

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_pipeline(tmp_path):
    video = tmp_path / "test.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=s=640x272:r=25:d=12,hue=h=t*30,pad=640:360:0:44:black",
         "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    Image.radial_gradient("L").convert("RGB").resize((800, 500)).save(tmp_path / "target.jpg")
    (tmp_path / "config.yaml").write_text(
        f"""
sources:
  - name: Test Film
    path: {video}
extract: {{min_frames: 100, fallback_interval_s: 0.5, min_gap_s: 0.2}}
prepare: {{dedupe: {{enabled: false}}, filters: {{min_sharpness: 0}}}}
render:
  target: target.jpg
  strips: {{width_mm: 200, overlap_mm: 10, bleed_mm: 5}}
""",
        encoding="utf-8",
    )
    cfg = ["-c", str(tmp_path / "config.yaml")]
    for step in (["extract"], ["prepare"], ["index"], ["render", "--grid", "6x4"]):
        main(cfg + step)

    out = tmp_path / "output" / "default"  # the project the old config moved into
    mosaic = pyvips.Image.new_from_file(str(out / "mosaic.tif"))
    assert (mosaic.width, mosaic.height) == (6 * 353, 4 * 200)
    assert mosaic.xres == pytest.approx(150 / 25.4)
    for name in ("preview.jpg", "proof.tif", "proof.pdf", "placement.csv",
                 "coverage_library.jpg", "coverage_gaps.png"):  # fmt: skip
        assert (out / name).exists(), name
    strips = sorted((out / "strips").glob("strip_*.tif"))
    assert len(strips) == 2  # 6 x 353 px = 358.6 mm in 200 mm strips
    first = pyvips.Image.new_from_file(str(strips[0]))
    # 200 mm strip + 10 mm overlap + 2 x 5 mm bleed, each rounded to whole pixels
    px = lambda mm: round(mm / 25.4 * 150)  # noqa: E731
    assert first.width == px(200) + px(10) + 2 * px(5)
    assert first.height == 4 * 200 + 2 * px(5)
    placement = (out / "placement.csv").read_text().splitlines()
    assert len(placement) == 1 + 24 and "Test Film" in placement[1]

    # The UI re-classifies from tiles.csv alone; with the same settings it must agree.
    from mosaic.config import Config
    from mosaic.prepare import read_tiles, reject_reasons, row_metrics

    c = Config.load(tmp_path / "config.yaml")
    rows, _ = read_tiles(c, "test-film")
    assert reject_reasons([row_metrics(r) for r in rows], c["prepare"]) == [
        r["reason"] for r in rows
    ]


def test_index_skips_tiles_deleted_by_hand(tmp_path):
    from mosaic.config import Config
    from mosaic.index import build_source, load_index

    tiles = tmp_path / "work" / "tiles" / "film"
    tiles.mkdir(parents=True)
    rows = ["file,film,frame,timestamp_s,timecode,status,reason"]
    for i in range(3):
        Image.new("RGB", (16, 9), (i * 80, 0, 0)).save(tiles / f"{i}.jpg")
        rows.append(f"{i}.jpg,Film,{i}.jpg,{i}.0,00:00:0{i}.000,ok,")
    (tiles / "tiles.csv").write_text("\n".join(rows) + "\n")
    (tiles / "meta.json").write_text('{"tile_w_px": 16, "tile_h_px": 9}')
    cfg = Config.from_dict({"sources": [{"name": "Film", "path": "film.mp4"}]}, tmp_path)
    (src,) = cfg.sources()

    assert build_source(cfg, src) == 3
    (tiles / "1.jpg").unlink()
    assert build_source(cfg, src) == 2  # fingerprint changed, so it re-indexes
    assert [p.name for p in load_index(cfg).paths] == ["0.jpg", "2.jpg"]
