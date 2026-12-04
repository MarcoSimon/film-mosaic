"""Map the target image onto the grid and choose a tile for every cell."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm

from .config import PHOTOS_SLUG, Layout, TargetCrop
from .imaging import crop_box, rgb_to_lab
from .index import TileIndex


@dataclass
class Target:
    image: Image.Image  # cropped to the grid's aspect, original resolution
    grid_rgb: np.ndarray  # (rows, cols, g, g, 3) uint8: what each cell should look like
    features: np.ndarray  # (rows, cols, g*g*3) Lab
    # Where ``image`` lies in the target file, and the crop that was asked for,
    # with its zoom limited to ``max_zoom``.
    size: tuple[int, int] = (0, 0)
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    crop: TargetCrop = field(default_factory=TargetCrop)
    max_zoom: float = 1.0


def max_zoom(size: tuple[int, int], layout: Layout, grid: int) -> float:
    """The largest zoom at which the crop still has a target pixel per sampled point.

    Matching samples the target down to ``cols * grid`` x ``rows * grid`` px; a
    smaller crop would feed the cells upscaled, blurred target pixels.
    """
    aspect = layout.grid_w_px / layout.grid_h_px
    w, h = size
    full_w = min(w, h * aspect)
    return max(1.0, min(full_w / (layout.cols * grid), full_w / aspect / (layout.rows * grid)))


def load_target(path: Path, layout: Layout, grid: int, crop: TargetCrop | None = None) -> Target:
    """The target cut to the grid's aspect where ``crop`` says, centred by default."""
    crop = crop or TargetCrop()
    with Image.open(path) as im:
        im = im.convert("RGB")
    limit = max_zoom(im.size, layout, grid)
    crop = replace(crop, zoom=min(crop.zoom, limit))
    box = crop_box(im.size, layout.grid_w_px / layout.grid_h_px, (crop.cx, crop.cy), crop.zoom)
    img = im.crop(box)
    img.load()
    rows, cols = layout.rows, layout.cols
    small = np.asarray(img.resize((cols * grid, rows * grid), Image.Resampling.BOX))
    cells = small.reshape(rows, grid, cols, grid, 3).transpose(0, 2, 1, 3, 4)
    feats = rgb_to_lab(cells).reshape(rows, cols, grid * grid * 3).astype(np.float32)
    return Target(
        image=img,
        grid_rgb=np.ascontiguousarray(cells),
        features=feats,
        size=im.size,
        box=box,
        crop=crop,
        max_zoom=limit,
    )


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean CIE76 colour difference over the raster of two feature vectors (..., g*g*3)."""
    a = a.reshape(*a.shape[:-1], -1, 3)
    b = b.reshape(*b.shape[:-1], -1, 3)
    return np.linalg.norm(a - b, axis=-1).mean(axis=-1)


def best_delta(
    cells: np.ndarray, tiles: np.ndarray, nearest: np.ndarray | None = None
) -> np.ndarray:
    """ΔE of the best tile for every cell (n, g*g*3), ignoring the repetition rules.

    The best tile is the nearest in feature space, as ``assign`` picks it first;
    ``nearest`` passes those positions when they are known already.
    """
    if nearest is None:
        _, nearest = cKDTree(tiles).query(cells, k=1, workers=-1)
    return delta_e(cells, tiles[nearest])


@dataclass
class Assignment:
    tiles: np.ndarray  # (rows, cols) tile index
    delta: np.ndarray  # (rows, cols) mean ΔE between cell and chosen tile
    best_delta: np.ndarray  # (rows, cols) ΔE of the best tile ignoring repetition rules
    max_uses: int | None
    relaxed: dict[str, int] = field(default_factory=dict)

    def uses(self) -> np.ndarray:
        return np.bincount(self.tiles.reshape(-1))


def effective_max_uses(requested: int | None, cells: int, tiles: int) -> int | None:
    """Resolve the per-tile use limit.

    ``None``/0 means unlimited. The limit is a fixed number on purpose: one
    derived from the library size tightens with every film added, so a larger
    library could produce a *worse* match. A limit too low to fill the grid at
    all is raised to the minimum that can.
    """
    if isinstance(requested, str):
        raise SystemExit(f"render.max_uses_per_tile must be a number or null, got {requested!r}")
    if not requested:
        return None
    need = math.ceil(cells / tiles)
    if requested < need:
        print(
            f"max_uses_per_tile={requested} cannot fill {cells} cells with {tiles} tiles; "
            f"raised to {need}"
        )
        return need
    return int(requested)


def assign(
    target: Target,
    index: TileIndex,
    max_uses: int | None,
    min_distance: int,
    candidates: int,
    seed: int,
    same_shot_s: float = 0.0,
) -> Assignment:
    """Choose a tile per cell, best colour match first, under the repetition rules.

    Cells are visited in random order so no region gets first pick of the best
    tiles. A tile is allowed in a cell if it has uses left and does not already
    sit within ``min_distance - 1`` cells (Chebyshev distance) of it. Frames of one
    film at most ``same_shot_s`` seconds apart count as the same tile there: a slow
    shot gives many frames that look alike but are no pHash duplicates. Photos never
    do. If none of the nearest ``candidates`` fit, the search widens to the whole
    library; only if that fails too are the rules relaxed (use limit first, then
    distance).
    """
    rows, cols, dim = target.features.shape
    n = len(index)
    flat = target.features.reshape(-1, dim)
    tree = cKDTree(index.features)
    k = min(candidates, n)
    dist, cand = tree.query(flat, k=k, workers=-1)
    if k == 1:
        dist, cand = dist[:, None], cand[:, None]
    best = best_delta(flat, index.features, cand[:, 0]).reshape(rows, cols)

    limit = effective_max_uses(max_uses, rows * cols, n)
    uses = np.zeros(n, dtype=np.int32)
    chosen = np.full((rows, cols), -1, dtype=np.int64)
    relaxed = {"widened": 0, "use_limit": 0, "distance": 0}
    d = max(0, int(min_distance) - 1)
    rng = np.random.default_rng(seed)
    shot = max(0.0, float(same_shot_s))
    # One code per film; photos (and any source without a time axis) get -1.
    slugs = sorted({s for s in index.slugs if s != PHOTOS_SLUG})
    code_of = {s: i for i, s in enumerate(slugs)}
    film = np.array([code_of.get(s, -1) for s in index.slugs], dtype=np.int32)
    ts = np.asarray(index.timestamps, dtype=np.float64)

    def too_close(options: np.ndarray, nearby: np.ndarray) -> np.ndarray:
        """Per option: is it, or a frame of its shot, already within the distance?"""
        hit = np.isin(options, nearby)
        if shot > 0 and nearby.size:
            f = film[options][:, None]
            same = (f >= 0) & (f == film[nearby][None, :])
            same &= np.abs(ts[options][:, None] - ts[nearby][None, :]) <= shot
            hit |= same.any(axis=1)
        return hit

    def pick(options: np.ndarray, nearby: np.ndarray, check_uses: bool, check_dist: bool) -> int:
        ok = np.ones(len(options), dtype=bool)
        if check_uses and limit is not None:
            ok &= uses[options] < limit
        if check_dist and nearby.size:
            ok &= ~too_close(options, nearby)
        i = int(np.argmax(ok))
        return int(options[i]) if ok[i] else -1

    full_order: np.ndarray | None = None
    for cell in tqdm(rng.permutation(rows * cols), desc="matching", unit="cell", leave=False):
        r, c = divmod(int(cell), cols)
        if d:
            win = chosen[max(0, r - d) : r + d + 1, max(0, c - d) : c + d + 1]
            nearby = np.unique(win[win >= 0])
        else:
            nearby = np.empty(0, dtype=np.int64)
        t = pick(cand[cell], nearby, True, True)
        if t < 0 and k < n:
            relaxed["widened"] += 1
            _, wide = tree.query(flat[cell], k=n)
            full_order = np.atleast_1d(wide)
            t = pick(full_order, nearby, True, True)
        else:
            full_order = cand[cell]
        if t < 0:
            relaxed["use_limit"] += 1
            t = pick(full_order, nearby, False, True)
        if t < 0:
            relaxed["distance"] += 1
            t = int(full_order[0])
        chosen[r, c] = t
        uses[t] += 1

    delta = delta_e(flat, index.features[chosen.reshape(-1)]).reshape(rows, cols)
    return Assignment(chosen, delta, best, limit, {k: v for k, v in relaxed.items() if v})


def describe(a: Assignment, n_tiles: int) -> str:
    u = a.uses()
    used = int((u > 0).sum())
    lines = [
        f"tiles used     {used} of {n_tiles} ({used / n_tiles:.0%}), "
        f"max {int(u.max())}x per tile"
        + (f" (limit {a.max_uses})" if a.max_uses else " (no limit)"),
        f"colour error   mean ΔE {a.delta.mean():.1f}, median {np.median(a.delta):.1f}, "
        f"95% {np.percentile(a.delta, 95):.1f}  (best possible: mean {a.best_delta.mean():.1f})",
    ]
    if a.relaxed:
        lines.append("rules relaxed  " + ", ".join(f"{k}: {v} cells" for k, v in a.relaxed.items()))
    return "\n".join(lines)
