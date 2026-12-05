"""``mosaic scout``: estimate which colours a film would add, before extracting it.

About 200 frames are sampled evenly over the film, each with one ffmpeg seek, and
treated like tiles: the black bars are found with ``prepare.detect_crop_grey``,
the picture is cut with ``imaging.cover``, ``prepare.reject_reasons`` drops what
``prepare`` would reject, and ``imaging.grid_features`` gives the features
``index`` computes. For every cell of the target the best ΔE of the library is
then compared with that of the library plus the samples.

It is an estimate by design: even time steps instead of scene changes, small
samples (the sharpness filter and dedupe are left out), and the best possible
match like ``coverage_library.jpg``, not what the repetition rules leave of it.
Nothing is written to ``work/``, and the film need not be in ``config.yaml``.
"""

from __future__ import annotations

import copy
import io
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from tqdm import tqdm

from .config import Config, Layout, Source
from .coverage import _font, colour_name
from .extract import probe_duration, timecode
from .imaging import cover, grid_features
from .matching import Target, best_delta
from .prepare import detect_crop_grey, measure, reject_reasons

DEFAULT_SAMPLES = 200
SAMPLE_WIDTH = 480  # px of a sampled frame: plenty for colour, cheap to decode and pass on
TILE_WIDTH = 160  # px of a sample cut like a tile
# Without --skip-start/--skip-end: at least this much is left out for titles and
# credits, but never more than this share of a short film.
SKIP_START_S, SKIP_END_S, SKIP_MAX_SHARE = 120.0, 480.0, 0.1
MIN_GAIN = 5.0  # ΔE by which a cell must get better to count as improved
SHEET_SAMPLES = 24
# Without a library every cell counts as missing, at about the largest ΔE there is.
NO_LIBRARY_DELTA_E = 100.0


@dataclass
class Sample:
    time: float
    tile: Image.Image
    reason: str = ""
    features: np.ndarray | None = None


@dataclass
class RangeGain:
    name: str
    poor: int  # cells of this range the library covers poorly
    improved: int  # of those, the cells the samples make clearly better
    before: float  # mean ΔE of the poor cells, library alone
    after: float  # the same with the samples added


@dataclass
class Scouting:
    path: Path
    duration: float
    samples: list[Sample]
    seconds: float
    ranges: list[RangeGain] = field(default_factory=list)
    # Total ΔE gained over the poorly covered cells (of the chosen ranges) that the
    # samples improve by at least MIN_GAIN.
    gain: float = 0.0
    helpful: list[tuple[Sample, float]] = field(default_factory=list)
    error: str | None = None

    @property
    def usable(self) -> list[Sample]:
        return [s for s in self.samples if not s.reason]


def bar_label(name: str, width: int = 30) -> str:
    """A name for a progress bar's description: the page reads ``:`` and ``|`` as its
    separators, so a film called "Mission: Impossible" must not carry them."""
    return re.sub(r"[:|]", " ", name)[:width]


def sample_times(duration: float, n: int, skip_start: float, skip_end: float) -> list[float]:
    """``n`` time points evenly over the film between the skipped start and end.

    Each sits in the middle of its step, so none lands on the first or last frame.
    """
    start, end = skip_start, duration - skip_end
    if end <= start:  # too short to skip anything: use all of it
        start, end = 0.0, duration
    step = (end - start) / n
    return [start + (i + 0.5) * step for i in range(n)]


def default_skips(duration: float, opts: dict[str, Any]) -> tuple[float, float]:
    """Titles and credits: the configured skip, but at least a few minutes."""
    cap = duration * SKIP_MAX_SHARE
    start = max(float(opts.get("skip_start_s") or 0), min(SKIP_START_S, cap))
    end = max(float(opts.get("skip_end_s") or 0), min(SKIP_END_S, cap))
    return start, end


def grab_frame(
    path: Path, t: float, deinterlace: bool, width: int = SAMPLE_WIDTH
) -> Image.Image | None:
    """One frame at ``t`` seconds, scaled to ``width`` px, or None if there is none.

    ``-ss`` before ``-i`` seeks in the container, so only one group of pictures is
    decoded. A seek past the end or onto a damaged spot yields no frame: skipped.
    """
    vf = ("yadif=mode=send_frame," if deinterlace else "") + f"scale={width}:-2"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{t:.3f}", "-i", str(path),
        "-an", "-sn", "-dn", "-frames:v", "1", "-vf", vf,
        "-f", "image2pipe", "-vcodec", "png", "-",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        with Image.open(io.BytesIO(proc.stdout)) as im:
            return im.convert("RGB")
    except OSError:
        return None


def probe_width(path: Path) -> int | None:
    """Width of the first video stream, to scale a crop given in frame pixels."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width", "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    ).stdout  # fmt: skip
    try:
        return int(json.loads(out)["streams"][0]["width"])
    except (ValueError, KeyError, IndexError):
        return None


def listed_source(cfg: Config, path: Path) -> Source | None:
    """The source of ``config.yaml`` that names this file, if any: its options apply."""
    path = path.resolve()
    return next((s for s in cfg.sources() if not s.is_photos and s.path == path), None)


def take_samples(
    cfg: Config,
    path: Path,
    times: list[float],
    deinterlace: bool,
    crop_opt: Any,
    tile_size: tuple[int, int],
) -> list[Sample]:
    """Grab the frames, find the picture area over all of them, cut and classify them."""
    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:  # ffmpeg does the work
        frames = list(
            tqdm(
                pool.map(lambda t: grab_frame(path, t, deinterlace), times),
                total=len(times),
                desc=f"scout {bar_label(path.stem)}",
                unit="frame",
                leave=False,
            )
        )
    got = [(t, f) for t, f in zip(times, frames, strict=True) if f is not None]
    if not got:
        return []
    pcfg = cfg["prepare"]
    w, h = got[0][1].size
    if crop_opt in (None, "auto"):
        crop = detect_crop_grey(
            (np.asarray(f.convert("L"), dtype=np.float32) for _, f in got),
            float(pcfg["crop"]["luma_threshold"]),
            max(0, round(int(pcfg["crop"]["margin_px"]) * w / 1920)),
        )
    elif crop_opt == "none":
        crop = (0, 0, w, h)
    else:  # given in the film's own pixels; the samples are smaller
        scale = w / (probe_width(path) or w)
        crop = tuple(round(int(v) * scale) for v in crop_opt)  # type: ignore[assignment]
    x, y, cw, ch = crop
    samples = []
    for t, frame in got:
        # A frame of another size (resolution change mid-film) is used whole.
        same = frame.size == (w, h)
        picture = frame.crop((x, y, x + cw, y + ch)) if same else frame
        samples.append(Sample(t, cover(picture, tile_size)))
    # The filters of prepare; sharpness and dedupe do not carry over to small samples.
    rough = copy.deepcopy({k: pcfg[k] for k in ("filters", "dedupe")})
    rough["filters"]["min_sharpness"] = 0
    rough["dedupe"]["enabled"] = False
    reasons = reject_reasons([measure(np.asarray(s.tile)) for s in samples], rough)
    grid = int(cfg["index"]["grid"])
    for s, reason in zip(samples, reasons, strict=True):
        s.reason = reason
        if not reason:
            s.features = grid_features(np.asarray(s.tile), grid)
    return samples


def compare(
    scouting: Scouting,
    target: Target,
    library_best: np.ndarray,
    bad: float,
    ranges: list[str] | None,
) -> None:
    """Fill in what the usable samples improve over the library, per colour range."""
    usable = scouting.usable
    rows, cols, dim = target.features.shape
    flat = target.features.reshape(-1, dim)
    if not usable:
        return
    feats = np.stack([s.features for s in usable]).astype(np.float32)  # type: ignore[misc]
    _, nearest = cKDTree(feats).query(flat, k=1, workers=-1)
    own = best_delta(flat, feats, nearest)
    after = np.minimum(library_best, own)
    lab = flat.reshape(len(flat), -1, 3).mean(axis=1)
    names = [colour_name(v) for v in lab]
    wanted = [i for i, n in enumerate(names) if not ranges or any(r.lower() in n for r in ranges)]
    groups: dict[str, list[int]] = defaultdict(list)
    for i in wanted:
        if library_best[i] > bad:
            groups[names[i]].append(i)
    out = []
    for name, ids in groups.items():
        idx = np.array(ids)
        improved = int((after[idx] <= library_best[idx] - MIN_GAIN).sum())
        out.append(
            RangeGain(
                name, len(ids), improved, float(library_best[idx].mean()), float(after[idx].mean())
            )  # fmt: skip
        )
    out.sort(key=lambda g: -(g.before - g.after) * g.poor)
    scouting.ranges = out
    poor = np.array([i for ids in groups.values() for i in ids], dtype=int)
    gains = library_best[poor] - after[poor] if poor.size else np.zeros(0)
    # Only clear improvements count, so the ranking agrees with the cells reported.
    gains = np.where(gains >= MIN_GAIN, gains, 0.0)
    scouting.gain = float(gains.sum())
    # Which samples bring that gain: each improved cell counts for its best sample.
    per_sample = np.zeros(len(usable))
    for j, g in zip(nearest[poor], gains, strict=True):
        per_sample[j] += g
    order = np.argsort(-per_sample)
    scouting.helpful = [(usable[j], float(per_sample[j])) for j in order if per_sample[j] > 0]


def sample_film(
    cfg: Config,
    path: Path,
    layout: Layout,
    n: int,
    skips: tuple[float | None, float | None],
    deinterlace: bool,
) -> Scouting:
    """``n`` samples of the film, cut and classified like tiles; nothing compared yet.

    ``mosaic profile`` uses this too, for a candidate that is not in the library.
    """
    t0 = time.monotonic()
    src = listed_source(cfg, path)
    opts = cfg.extract_options(src) if src else dict(cfg["extract"])
    try:
        duration = probe_duration(path)
    except (subprocess.CalledProcessError, KeyError, ValueError):
        return Scouting(path, 0.0, [], 0.0, error="ffprobe cannot read it as a video")
    start, end = default_skips(duration, opts)
    start = start if skips[0] is None else skips[0]
    end = end if skips[1] is None else skips[1]
    times = sample_times(duration, n, start, end)
    aspect = layout.tile_w_px / layout.tile_h_px
    tile_size = (TILE_WIDTH, max(1, round(TILE_WIDTH / aspect)))
    samples = take_samples(
        cfg, path, times, deinterlace or bool(opts.get("deinterlace")),
        (src.options.get("crop") if src else None), tile_size,
    )  # fmt: skip
    result = Scouting(path, duration, samples, time.monotonic() - t0)
    if not samples:
        result.error = "ffmpeg returned no frames"
    return result


def scout_film(
    cfg: Config,
    path: Path,
    layout: Layout,
    target: Target,
    library_best: np.ndarray,
    n: int,
    skips: tuple[float | None, float | None],
    deinterlace: bool,
    ranges: list[str] | None,
) -> Scouting:
    t0 = time.monotonic()
    result = sample_film(cfg, path, layout, n, skips, deinterlace)
    if result.error is None:
        compare(result, target, library_best, float(cfg["coverage"]["bad_delta_e"]), ranges)
    result.seconds = time.monotonic() - t0
    return result


def report(results: list[Scouting], n: int, ranges: list[str] | None, top: int) -> str:
    """Best candidate first, by the ΔE it gains over the poorly covered cells."""
    lines = []
    for r in sorted(results, key=lambda r: -r.gain):
        name = r.path.name
        if r.error:
            lines.append(f"{name}   skipped: {r.error}")
            continue
        lines.append(
            f"{name}   {len(r.usable)} of {n} samples usable · {_hours(r.duration)} · "
            f"{r.seconds:.0f} s · gain {r.gain:,.0f}"
        )
        shown = [g for g in r.ranges if g.improved][:top]
        if not shown:
            lines.append(
                "    improves no poorly covered cells" + (" of these ranges" if ranges else "")
            )
        for g in shown:
            lines.append(
                f"    {g.name:<26} {g.improved:>5} of {g.poor:<5} poorly covered cells improved"
                f"   mean ΔE {g.before:3.0f} → {g.after:3.0f}"
            )
    return "\n".join(lines)


def _hours(seconds: float) -> str:
    h, m = divmod(round(seconds / 60), 60)
    return f"{h}:{m:02d} h"


def contact_sheet(r: Scouting, count: int = SHEET_SAMPLES) -> Image.Image | None:
    """The samples that help the most, with their time codes: what in the film it is."""
    best = r.helpful[:count]
    if not best:
        return None
    tw, th = best[0][0].tile.size
    cols = min(6, len(best))
    rows = -(-len(best) // cols)
    pad, label = 6, 18
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + label + pad) + pad), "white")
    d = ImageDraw.Draw(sheet)
    font = _font(12)
    for i, (s, _) in enumerate(best):
        x = pad + (i % cols) * (tw + pad)
        y = pad + (i // cols) * (th + label + pad)
        sheet.paste(s.tile, (x, y))
        d.text((x, y + th + 2), timecode(s.time)[:8], fill="black", font=font)
    return sheet
