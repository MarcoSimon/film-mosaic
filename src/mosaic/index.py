"""Step 3: colour features of every usable tile, stored per film for incremental updates."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from . import fileops
from .config import Config, Source
from .imaging import grid_features, rgb_to_lab
from .prepare import TILES_CSV, read_tiles


@dataclass
class TileIndex:
    features: np.ndarray  # (n, grid*grid*3) Lab, float32
    mean_lab: np.ndarray  # (n, 3)
    paths: list[Path]
    films: list[str]
    slugs: list[str]  # the source of every tile
    timestamps: np.ndarray  # seconds
    timecodes: list[str]
    grid: int
    tile_size: tuple[int, int]

    def __len__(self) -> int:
        return len(self.paths)

    def subset(self, slugs: set[str] | frozenset[str]) -> tuple[TileIndex, np.ndarray]:
        """Only the tiles of these sources, and each one's position in this index."""
        ids = np.flatnonzero(np.isin(np.array(self.slugs, dtype=object), list(slugs)))
        part = TileIndex(
            features=self.features[ids],
            mean_lab=self.mean_lab[ids],
            paths=[self.paths[i] for i in ids],
            films=[self.films[i] for i in ids],
            slugs=[self.slugs[i] for i in ids],
            timestamps=self.timestamps[ids],
            timecodes=[self.timecodes[i] for i in ids],
            grid=self.grid,
            tile_size=self.tile_size,
        )
        return part, ids


def mean_lab(rgb: np.ndarray) -> np.ndarray:
    """The Lab colour of a tile's mean RGB: what the index stores as ``mean_lab``."""
    return rgb_to_lab(rgb.reshape(-1, 3).mean(axis=0, keepdims=True).round())[0]


def _features(path: Path, grid: int) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return grid_features(rgb, grid), mean_lab(rgb)


def _fingerprint(cfg: Config, slug: str, grid: int, files: list[str]) -> str:
    """Changes when the tiles are re-prepared, the grid changes or tiles are deleted."""
    data = (cfg.tiles_dir(slug) / TILES_CSV).read_bytes()
    extra = f"|grid={grid}|" + "|".join(files)
    return hashlib.sha256(data + extra.encode()).hexdigest()


def index_path(cfg: Config, slug: str) -> Path:
    return cfg.index_dir / f"{slug}.npz"


def build_source(cfg: Config, source: Source, force: bool = False) -> int:
    grid = int(cfg["index"]["grid"])
    rows, meta = read_tiles(cfg, source.slug)
    tdir = cfg.tiles_dir(source.slug)
    # A usable tile deleted by hand from the tiles folder is left out.
    ok = [r for r in rows if r["status"] == "ok" and (tdir / r["file"]).exists()]
    fp = _fingerprint(cfg, source.slug, grid, [r["file"] for r in ok])
    out = index_path(cfg, source.slug)
    if out.exists() and not force:
        with np.load(out, allow_pickle=False) as old:
            if str(old["fingerprint"]) == fp:
                print(f"[{source.slug}] index up to date ({len(old['files'])} tiles)")
                return len(old["files"])

    removed = sum(r["status"] == "ok" for r in rows) - len(ok)
    if removed:
        print(f"[{source.slug}] {removed} usable tiles were deleted by hand, left out")
    paths = [tdir / r["file"] for r in ok]
    workers = os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(
            tqdm(
                pool.map(partial(_features, grid=grid), paths, chunksize=32),
                total=len(paths),
                desc=f"index {source.slug}",
                unit="tile",
            )
        )
    feats = (
        np.stack([f for f, _ in res]).astype(np.float32)
        if res
        else np.zeros((0, grid * grid * 3), np.float32)
    )
    means = (
        np.stack([m for _, m in res]).astype(np.float32) if res else np.zeros((0, 3), np.float32)
    )
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    # Written beside and renamed into place: a running settings page reloads when an
    # index file changes, and must never read one halfway through.
    part = out.with_name(out.stem + ".part.npz")
    np.savez(
        part,
        features=feats,
        mean_lab=means,
        files=np.array([r["file"] for r in ok]),
        film=np.array(source.name),
        timestamps=np.array([float(r["timestamp_s"]) for r in ok]),
        timecodes=np.array([r["timecode"] for r in ok]),
        grid=np.array(grid),
        tile_size=np.array([meta["tile_w_px"], meta["tile_h_px"]]),
        fingerprint=np.array(fp),
    )
    fileops.replace(part, out)
    print(f"[{source.slug}] indexed {len(ok)} tiles -> {out}")
    return len(ok)


def load_index(
    cfg: Config,
    expected_tile_size: tuple[int, int] | None = None,
    sources: list[Source] | None = None,
) -> TileIndex:
    """Concatenate the per-film indexes of ``sources``: by default those in the mosaic.

    The settings page passes every source, switched-off films included, so it can
    switch them on and off without loading the library again.
    """
    grid = int(cfg["index"]["grid"])
    if sources is None:
        sources = cfg.mosaic_sources()
        if not sources:
            raise SystemExit(
                f"project {cfg.project}: every source is switched off: "
                "take a film off its films_off list"
            )
    parts = []
    for src in sources:
        p = index_path(cfg, src.slug)
        if not p.exists():
            print(f"[{src.slug}] not indexed, skipped")
            continue
        with np.load(p, allow_pickle=False) as z:
            parts.append((src, {k: z[k] for k in z.files}))
    if not parts:
        raise SystemExit("no index found, run 'mosaic index' first")

    feats, means, paths, films, slugs, ts, tcs = [], [], [], [], [], [], []
    size = None
    for src, z in parts:
        if int(z["grid"]) != grid:
            raise SystemExit(
                f"[{src.slug}] indexed with grid {int(z['grid'])}, re-run 'mosaic index'"
            )
        tsize = tuple(int(v) for v in z["tile_size"])
        if size is None:
            size = tsize
        elif tsize != size:
            raise SystemExit(
                f"[{src.slug}] tiles are {tsize}, others {size}: "
                "re-run 'mosaic prepare' for all films"
            )
        tdir = cfg.tiles_dir(src.slug)
        feats.append(z["features"])
        means.append(z["mean_lab"])
        paths += [tdir / str(f) for f in z["files"]]
        films += [str(z["film"])] * len(z["files"])
        slugs += [src.slug] * len(z["files"])
        ts.append(z["timestamps"])
        tcs += [str(t) for t in z["timecodes"]]

    assert size is not None
    if expected_tile_size and size != tuple(expected_tile_size):
        raise SystemExit(
            f"tiles were prepared at {size[0]}x{size[1]} px but the configuration now needs "
            f"{expected_tile_size[0]}x{expected_tile_size[1]} px: re-run 'mosaic prepare' and "
            "'mosaic index'"
        )
    return TileIndex(
        features=np.concatenate(feats),
        mean_lab=np.concatenate(means),
        paths=paths,
        films=films,
        slugs=slugs,
        timestamps=np.concatenate(ts),
        timecodes=tcs,
        grid=grid,
        tile_size=size,
    )
