"""Step 2: crop letterboxing, cut frames to tiles, drop unusable ones and near-duplicates."""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from . import photos as photo_folder
from .config import Config, Layout, Source
from .extract import read_frames
from .imaging import cover, laplacian_variance, luma, saturation

TILES_CSV = "tiles.csv"
META_JSON = "meta.json"
REJECTED = "_rejected"
# What measure() returns, in the order tiles.csv holds it.
METRIC_FIELDS = [
    "mean_luma", "luma_std", "dark_fraction", "bright_fraction", "saturation", "sharpness",
]  # fmt: skip
TILE_FIELDS = [
    "file", "film", "frame", "timestamp_s", "timecode", "status", "reason",
    *METRIC_FIELDS, "phash",
]  # fmt: skip


# Tiles up to this much larger than the picture area provides still count as sharp:
# the pixel size is rounded, and a few percent of interpolation is invisible.
UPSCALE_TOLERANCE = 1.02

# --------------------------------------------------------------------------- crop


def upscale_factor(crop: tuple[int, ...] | list[int], size: tuple[int, int]) -> float:
    """How much ``cover`` enlarges the picture area ``crop`` (x, y, w, h) to a tile
    of ``size``: at most 1 means every tile pixel comes from a frame pixel."""
    w, h = crop[2], crop[3]
    aspect = size[0] / size[1]
    usable_w = min(w, h * aspect)  # the centre crop to the tile's aspect
    return size[0] / usable_w


def max_tile_size(crop: tuple[int, ...] | list[int], aspect: float) -> tuple[int, int]:
    """The largest tile of ``aspect`` that the picture area ``crop`` (x, y, w, h)
    fills without upscaling: the centre crop ``cover`` takes from it."""
    w, h = crop[2], crop[3]
    usable_w = min(w, h * aspect)
    return int(usable_w), int(usable_w / aspect)


def detect_crop(
    frames: list[Path], luma_threshold: float, margin: int, active_share: float = 0.05
) -> tuple[int, int, int, int]:
    """Find the picture area inside black bars of frame files, as (x, y, w, h)."""

    def grey(path: Path) -> np.ndarray:
        with Image.open(path) as im:
            return np.asarray(im.convert("L"), dtype=np.float32)

    return detect_crop_grey((grey(p) for p in frames), luma_threshold, margin, active_share)


def detect_crop_grey(
    frames: Iterable[np.ndarray], luma_threshold: float, margin: int, active_share: float = 0.05
) -> tuple[int, int, int, int]:
    """Find the picture area inside black bars of greyscale frames, as (x, y, w, h).

    A row/column counts as picture if its mean brightness exceeds the threshold
    in at least ``active_share`` of the sampled frames. Bars stay dark in every
    frame, while even a dark film has enough bright frames to light up its rows.
    """
    row_hits = col_hits = None
    count = 0
    for g in frames:
        count += 1
        r = g.mean(axis=1) > luma_threshold
        c = g.mean(axis=0) > luma_threshold
        if row_hits is None:
            row_hits, col_hits = r.astype(np.int32), c.astype(np.int32)
        else:
            row_hits += r
            col_hits += c
    if row_hits is None or col_hits is None:
        raise ValueError("no frames to analyse")
    need = max(1, int(active_share * count))
    rows = np.flatnonzero(row_hits >= need)
    cols = np.flatnonzero(col_hits >= need)
    h, w = len(row_hits), len(col_hits)
    if rows.size == 0 or cols.size == 0:
        return (0, 0, w, h)
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    # Only trim a margin where a bar was actually found.
    if y0 > 0:
        y0 += margin
    if y1 < h:
        y1 -= margin
    if x0 > 0:
        x0 += margin
    if x1 < w:
        x1 -= margin
    return (x0, y0, x1 - x0, y1 - y0)


# ----------------------------------------------------------------------- per tile


@dataclass(frozen=True)
class TileJob:
    frame: Path
    out: Path
    # The picture area of a film frame; None for a photo: all of it, turned upright.
    crop: tuple[int, int, int, int] | None
    size: tuple[int, int]
    quality: int
    hash_size: int


def measure(rgb: np.ndarray) -> dict[str, float]:
    y = luma(rgb)
    return {
        "mean_luma": float(y.mean()),
        "luma_std": float(y.std()),
        "dark_fraction": float((y < 24).mean()),
        "bright_fraction": float((y > 180).mean()),
        "saturation": float(saturation(rgb).mean()),
        "sharpness": laplacian_variance(y),
    }


def looks_like_text(m: dict[str, float], t: dict[str, Any]) -> bool:
    """Credits and title cards: mostly black, colourless, a little bright lettering."""
    return bool(
        t["enabled"]
        and m["dark_fraction"] >= t["dark_fraction"]
        and m["saturation"] <= t["max_saturation"]
        and t["min_bright_fraction"] <= m["bright_fraction"] <= t["max_bright_fraction"]
    )


def classify(m: dict[str, float], f: dict[str, Any]) -> str:
    """Return the reject reason, or '' for a usable tile."""
    if looks_like_text(m, f["text"]):
        return "text"
    if m["mean_luma"] < f["min_mean_luma"] or m["dark_fraction"] > f["max_dark_fraction"]:
        return "dark"
    if m["mean_luma"] > f["max_mean_luma"]:
        return "bright"
    if m["luma_std"] < f["min_luma_std"]:
        return "low_contrast"
    if m["sharpness"] < f["min_sharpness"]:
        return "blurry"
    return ""


def make_tile(job: TileJob) -> dict[str, Any]:
    with Image.open(job.frame) as im:
        if job.crop is None:
            picture = ImageOps.exif_transpose(im).convert("RGB")
        else:
            x, y, w, h = job.crop
            picture = im.convert("RGB").crop((x, y, x + w, y + h))
        tile = cover(picture, job.size)
    tile.save(job.out, quality=job.quality, subsampling=0)
    rgb = np.asarray(tile)
    out: dict[str, Any] = measure(rgb)
    out["phash"] = str(imagehash.phash(tile, hash_size=job.hash_size))
    return out


# ------------------------------------------------------------------------- dedupe


def dedupe(hashes: list[str], order: list[int], max_distance: int) -> set[int]:
    """Greedy near-duplicate removal; earlier entries in ``order`` win.

    Returns the indices that are duplicates of a kept tile.
    """
    if not hashes:
        return set()
    bits = np.stack([imagehash.hex_to_hash(h).hash.reshape(-1) for h in hashes])
    kept: list[int] = []
    dupes: set[int] = set()
    for i in order:
        if kept:
            dist = (bits[kept] != bits[i]).sum(axis=1)
            if dist.min() <= max_distance:
                dupes.add(i)
                continue
        kept.append(i)
    return dupes


def reject_reasons(metrics: list[dict[str, Any]], pcfg: dict[str, Any]) -> list[str]:
    """Reject reason per tile ('' = usable): the filters, then near-duplicates.

    ``metrics`` needs the keys of :func:`measure` plus ``phash``. ``prepare`` calls
    this on fresh measurements; the UI calls it on the rows of ``tiles.csv`` to
    show what other thresholds would keep, without touching an image.
    """
    reasons = [classify(m, pcfg["filters"]) for m in metrics]
    if pcfg["dedupe"]["enabled"]:
        ok = [i for i, r in enumerate(reasons) if not r]
        ok.sort(key=lambda i: -metrics[i]["sharpness"])  # keep the sharpest of a group
        hashes = [m["phash"] for m in metrics]
        for i in dedupe(hashes, ok, int(pcfg["dedupe"]["max_distance"])):
            reasons[i] = "duplicate"
    return reasons


def row_metrics(row: dict[str, str]) -> dict[str, Any]:
    """The measurements of one ``tiles.csv`` row, as :func:`reject_reasons` takes them."""
    out: dict[str, Any] = {k: float(row[k]) for k in METRIC_FIELDS}
    out["phash"] = row["phash"]
    return out


def tile_file(tiles_dir: Path, row: dict[str, str]) -> Path:
    """Where ``prepare`` left the tile of a ``tiles.csv`` row (it may since be deleted)."""
    if row["status"] == "ok":
        return tiles_dir / row["file"]
    return tiles_dir / REJECTED / row["reason"] / row["file"]


# --------------------------------------------------------------------------- main


def _film_frames(
    cfg: Config, source: Source, layout: Layout
) -> tuple[list[dict[str, str]], list[Path], tuple[int, int, int, int], dict[str, Any]]:
    """A film's extracted frames and the one picture area (black bars cropped) of all."""
    pcfg = cfg["prepare"]
    size = (layout.tile_w_px, layout.tile_h_px)
    frames = read_frames(cfg, source.slug)
    frames_dir = cfg.frames_dir(source.slug)
    crop_opt = source.options.get("crop")
    if crop_opt in (None, "auto"):
        n = int(pcfg["crop"]["sample_frames"])
        step = max(1, len(frames) // n)
        sample = [frames_dir / r["file"] for r in frames[::step]]
        crop = detect_crop(
            sample, float(pcfg["crop"]["luma_threshold"]), int(pcfg["crop"]["margin_px"])
        )
        how = f"detected from {len(sample)} frames"
    elif crop_opt == "none":
        with Image.open(frames_dir / frames[0]["file"]) as im:
            crop = (0, 0, *im.size)
        how = "disabled"
    else:
        crop = tuple(int(v) for v in crop_opt)  # type: ignore[assignment]
        how = "from config"
    with Image.open(frames_dir / frames[0]["file"]) as im:
        frame_w, frame_h = im.size
    print(
        f"[{source.slug}] picture area {crop[2]}x{crop[3]} at ({crop[0]},{crop[1]}) "
        f"of {frame_w}x{frame_h} ({how}, aspect {crop[2] / crop[3]:.2f})"
    )
    factor = upscale_factor(crop, size)
    if factor > UPSCALE_TOLERANCE:
        print(
            f"[{source.slug}] warning: tiles of {size[0]}x{size[1]} px are upscaled "
            f"{factor:.2f}x from the picture area; sharp up to {layout.dpi / factor:.0f} dpi"
        )
    paths = [frames_dir / r["file"] for r in frames]
    return frames, paths, crop, {"frame_size": [frame_w, frame_h]}  # type: ignore[return-value]


def _photo_frames(
    cfg: Config, source: Source, layout: Layout
) -> tuple[list[dict[str, str]], list[Path], tuple[int, int, int, int], dict[str, Any]]:
    """The photos of the photo folder as frames: each one whole, turned upright.

    Photos differ in size, so ``meta.json`` gets the picture area of the median
    photo (by how large a tile it fills) as the folder's typical one.
    """
    size = (layout.tile_w_px, layout.tile_h_px)
    files = photo_folder.scan(source.path)
    photos, bad = photo_folder.read_photos(files)
    if bad:
        shown = ", ".join(bad[:5]) + (", ..." if len(bad) > 5 else "")
        print(f"[{source.slug}] {len(bad)} files could not be read and are skipped: {shown}")
    if not photos:
        raise SystemExit(
            f"[{source.slug}] no photos in {source.path}: copy photos there "
            "or switch the photos off in every project (photos.enabled)"
        )
    frames = [
        {
            "file": f"photo_{i:06d}.jpg",
            "frame": p.rel,
            "film": source.name,
            "timestamp_s": "0.000",
            "timecode": p.rel,
        }  # fmt: skip
        for i, p in enumerate(photos, start=1)
    ]
    by_size = sorted(photos, key=lambda p: upscale_factor((0, 0, *p.size), size))
    upscaled = sum(upscale_factor((0, 0, *p.size), size) > UPSCALE_TOLERANCE for p in photos)
    median = by_size[len(by_size) // 2].size
    print(f"[{source.slug}] {len(photos)} photos in {source.path}, median {median[0]}x{median[1]}")
    if upscaled:
        print(
            f"[{source.slug}] warning: {upscaled} photos are smaller than a tile of "
            f"{size[0]}x{size[1]} px and get upscaled"
        )
    extra = {"picture": "median photo", "photos_fingerprint": photo_folder.fingerprint(files)}
    return frames, [p.path for p in photos], (0, 0, *median), extra


def prepare_source(cfg: Config, source: Source, layout: Layout) -> dict[str, int]:
    pcfg = cfg["prepare"]
    size = (layout.tile_w_px, layout.tile_h_px)
    how_frames = _photo_frames if source.is_photos else _film_frames
    frames, paths, crop, extra = how_frames(cfg, source, layout)
    out_dir = cfg.tiles_dir(source.slug)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # --- tiles
    hash_size = int(pcfg["dedupe"]["hash_size"])
    jobs = [
        TileJob(
            frame=path,
            out=out_dir / r["file"],
            crop=None if source.is_photos else crop,
            size=size,
            quality=int(pcfg["jpeg_quality"]),
            hash_size=hash_size,
        )
        for r, path in zip(frames, paths, strict=True)
    ]
    workers = int(pcfg["workers"]) or os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        metrics = list(
            tqdm(
                pool.map(make_tile, jobs, chunksize=16),
                total=len(jobs),
                desc=f"tiles {source.slug}",
                unit="tile",
            )
        )

    # Classify on the values tiles.csv will hold (4 decimals), so the UI, which
    # re-classifies from that file, gets the same result for the same thresholds.
    metrics = [
        {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()} for m in metrics
    ]
    reasons = reject_reasons(metrics, pcfg)
    keep_rejected = bool(pcfg["keep_rejected"])
    for job, reason in zip(jobs, reasons, strict=True):
        if not reason:
            continue
        if keep_rejected:
            dest = out_dir / REJECTED / reason
            dest.mkdir(parents=True, exist_ok=True)
            job.out.replace(dest / job.out.name)
        else:
            job.out.unlink()

    with (out_dir / TILES_CSV).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TILE_FIELDS)
        w.writeheader()
        for r, m, reason in zip(frames, metrics, reasons, strict=True):
            w.writerow(
                {
                    "file": r["file"],
                    "film": r["film"],
                    "frame": r.get("frame", r["file"]),
                    "timestamp_s": r["timestamp_s"],
                    "timecode": r["timecode"],
                    "status": "rejected" if reason else "ok",
                    "reason": reason,
                    **{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in m.items()},
                }
            )
    meta = {
        "film": source.name,
        "tile_w_px": size[0],
        "tile_h_px": size[1],
        "crop": list(crop),
        **extra,
    }
    (out_dir / META_JSON).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    counts = Counter(r or "ok" for r in reasons)
    _report(source.slug, counts, len(frames))
    return dict(counts)


def _report(slug: str, counts: Counter, total: int) -> None:
    print(f"[{slug}] {total} frames:")
    for reason, n in sorted(counts.items(), key=lambda kv: (kv[0] != "ok", -kv[1])):
        label = "usable" if reason == "ok" else f"rejected: {reason}"
        print(f"    {label:<24} {n:>6}  ({n / total:5.1%})")


def read_tiles(cfg: Config, slug: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    d = cfg.tiles_dir(slug)
    if not (d / TILES_CSV).exists():
        raise SystemExit(f"[{slug}] no tiles yet, run 'mosaic prepare' first")
    with (d / TILES_CSV).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    meta = json.loads((d / META_JSON).read_text(encoding="utf-8"))
    return rows, meta


def tile_summary(cfg: Config, layout: Layout) -> None:
    """Usable tiles of the films in the mosaic vs. the cells to fill."""
    total = 0
    for src in cfg.mosaic_sources():
        if (cfg.tiles_dir(src.slug) / TILES_CSV).exists():
            rows, _ = read_tiles(cfg, src.slug)
            total += sum(r["status"] == "ok" for r in rows)
    off = [src.name for src in cfg.sources() if not src.enabled]
    print(
        f"usable tiles over all films: {total} for {layout.cells} cells"
        + (f" -> each tile used ~{layout.cells / total:.1f}x on average" if total else "")
        + (f" (switched off, not counted: {', '.join(off)})" if off else "")
    )
