"""Coverage analysis: which colours of the target does the tile library fail to match?

Two heatmaps over the target image:
  * ``coverage_library.jpg``: ΔE of the best tile for each cell, ignoring the
    repetition rules. Red here means *no film in the library has this colour*.
  * ``coverage_mosaic.jpg``: ΔE of the tile actually chosen. The difference to
    the first map is what the repetition rules cost.
Plus ``coverage_gaps.png``/terminal list: poorly covered cells grouped into
named colour ranges, i.e. what kind of footage is missing.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Layout
from .imaging import lab_to_rgb
from .matching import Assignment, Target

# Traffic-light scale: green = well covered, yellow = borderline, red = missing.
_HEAT = np.array(
    [[26, 152, 80], [145, 207, 96], [254, 224, 139], [252, 141, 89], [215, 48, 39],
     [165, 0, 38]],
    dtype=np.float64,
)  # fmt: skip

_HUES = [
    (40, "red"), (70, "orange"), (105, "yellow"), (165, "green"),
    (225, "teal"), (290, "blue"), (345, "purple"), (360, "red"),
]  # fmt: skip


def heat_color(v: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB."""
    v = np.clip(v, 0, 1) * (len(_HEAT) - 1)
    lo = np.floor(v).astype(int)
    hi = np.minimum(lo + 1, len(_HEAT) - 1)
    f = (v - lo)[..., None]
    return (_HEAT[lo] * (1 - f) + _HEAT[hi] * f).astype(np.uint8)


def colour_name(lab: np.ndarray) -> str:
    L, a, b = (float(x) for x in lab)
    light = "dark" if L < 35 else "light" if L > 70 else "mid"
    chroma = np.hypot(a, b)
    if chroma < 10:
        return {"dark": "black / dark grey", "mid": "grey", "light": "white / light grey"}[light]
    hue = np.degrees(np.arctan2(b, a)) % 360
    name = next(n for limit, n in _HUES if hue < limit)
    strength = "muted " if chroma < 25 else ""
    return f"{light} {strength}{name}"


def heatmap(
    target: Target, layout: Layout, values: np.ndarray, vmax: float, alpha: float, width: int
) -> Image.Image:
    """ΔE per cell over the target in grey, ``width`` px wide.

    It is drawn over the whole grid, then cut to the wallpaper like the print: in
    ``crop`` mode the grid overshoots the wallpaper, so the border cells show only
    in part and the map has the wallpaper's shape, not the grid's.
    """
    base = target.image
    # The grid is drawn wider than ``width`` by its overshoot, so the cut map is ``width`` wide.
    grid_width = round(width * layout.grid_w_px / layout.width_px)
    width, height = grid_width, round(grid_width * base.height / base.width)
    base = base.resize((width, height), Image.Resampling.LANCZOS)
    # The target in grey, so the overlay colour is the only colour in the picture.
    grey = np.asarray(base.convert("L").convert("RGB"), dtype=np.float32)
    norm = np.clip(values / vmax, 0, 1)
    cells = Image.fromarray(heat_color(norm)).resize((width, height), Image.Resampling.NEAREST)
    # Well covered cells stay see-through, poor ones get the full overlay strength.
    a = (
        np.asarray(
            Image.fromarray((norm * 255).astype(np.uint8)).resize(
                (width, height), Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )[..., None]
        / 255
    )
    a = alpha * (0.35 + 0.65 * a)
    out = grey * (1 - a) + np.asarray(cells, dtype=np.float32) * a
    img = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    if layout.crop_x or layout.crop_y:
        sx, sy = width / layout.grid_w_px, height / layout.grid_h_px
        x0, y0 = round(layout.crop_x * sx), round(layout.crop_y * sy)
        cut_w = min(round(layout.width_px * sx), width - x0)
        cut_h = min(round(cut_w * layout.height_px / layout.width_px), height - y0)
        img = img.crop((x0, y0, x0 + cut_w, y0 + cut_h))
    return _with_legend(img, vmax)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _with_legend(img: Image.Image, vmax: float) -> Image.Image:
    bar_h, pad = max(24, img.height // 40), 12
    font = _font(bar_h)
    canvas = Image.new("RGB", (img.width, img.height + bar_h * 3 + pad), "white")
    canvas.paste(img, (0, 0))
    grad = heat_color(np.linspace(0, 1, img.width // 2))[None].repeat(bar_h, axis=0)
    x0, y0 = pad, img.height + pad
    canvas.paste(Image.fromarray(grad), (x0, y0))
    d = ImageDraw.Draw(canvas)
    d.text((x0, y0 + bar_h + 4), "dE 0 (perfect)", fill="black", font=font)
    label = f"dE {vmax:.0f}+ (poor)"
    tw = d.textlength(label, font=font)
    d.text((x0 + img.width // 2 - tw, y0 + bar_h + 4), label, fill="black", font=font)
    return canvas


def cell_colours(target: Target) -> tuple[np.ndarray, list[str]]:
    """Every cell's mean Lab colour (cells, 3) and its colour range name, row by row."""
    features = target.features.reshape(-1, target.features.shape[-1])
    lab = features.reshape(len(features), -1, 3).mean(axis=1)
    return lab, [colour_name(v) for v in lab]


def gaps(
    target: Target, values: np.ndarray, bad: float
) -> list[tuple[str, int, float, np.ndarray]]:
    """Group the poorly covered cells by named colour range, worst first."""
    rows, cols = values.shape
    lab = cell_colours(target)[0].reshape(rows, cols, 3)
    groups: dict[str, list[tuple[float, np.ndarray]]] = defaultdict(list)
    for r, c in zip(*np.nonzero(values > bad), strict=True):
        groups[colour_name(lab[r, c])].append((float(values[r, c]), lab[r, c]))
    out = []
    for name, items in groups.items():
        ds = np.array([d for d, _ in items])
        mean_lab = np.mean([v for _, v in items], axis=0)
        out.append((name, len(items), float(ds.mean()), mean_lab))
    out.sort(key=lambda g: -g[1] * g[2])
    return out


def gaps_image(groups: list[tuple[str, int, float, np.ndarray]], total: int) -> Image.Image:
    row_h, sw, width = 56, 120, 900
    font = _font(26)
    img = Image.new("RGB", (width, max(1, len(groups)) * row_h + 20), "white")
    d = ImageDraw.Draw(img)
    if not groups:
        d.text((20, 15), "No poorly covered cells.", fill="black", font=font)
    for i, (name, n, mean, lab) in enumerate(groups):
        y = 10 + i * row_h
        d.rectangle((20, y, 20 + sw, y + row_h - 10), fill=tuple(int(v) for v in lab_to_rgb(lab)))
        d.text(
            (40 + sw, y + 10),
            f"{name}: {n} cells ({n / total:.1%}), mean dE {mean:.0f}",
            fill="black",
            font=font,
        )
    return img


def analyse(
    target: Target,
    layout: Layout,
    assignment: Assignment,
    ccfg: dict,
    out_dir: Path,
    width: int = 2400,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bad = float(ccfg["bad_delta_e"])
    vmax = bad * 1.5
    alpha = float(ccfg["alpha"])
    heatmap(target, layout, assignment.best_delta, vmax, alpha, width).save(
        out_dir / "coverage_library.jpg", quality=90
    )
    heatmap(target, layout, assignment.delta, vmax, alpha, width).save(
        out_dir / "coverage_mosaic.jpg", quality=90
    )

    rows, cols = assignment.delta.shape
    lab = target.features.reshape(rows, cols, -1, 3).mean(axis=2)
    with (out_dir / "coverage.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "col", "L", "a", "b", "colour", "best_delta_e", "chosen_delta_e"])
        for r in range(rows):
            for c in range(cols):
                L, a, b = lab[r, c]
                w.writerow(
                    [r + 1, c + 1, f"{L:.1f}", f"{a:.1f}", f"{b:.1f}", colour_name(lab[r, c]),
                     f"{assignment.best_delta[r, c]:.1f}", f"{assignment.delta[r, c]:.1f}"]
                )  # fmt: skip

    total = rows * cols
    groups = gaps(target, assignment.best_delta, bad)
    top = groups[: int(ccfg["top_gaps"])]
    gaps_image(top, total).save(out_dir / "coverage_gaps.png")

    poor_lib = int((assignment.best_delta > bad).sum())
    poor_mos = int((assignment.delta > bad).sum())
    print(f"poorly covered (ΔE > {bad:g}): library {poor_lib} cells ({poor_lib / total:.1%}), "
          f"mosaic {poor_mos} cells ({poor_mos / total:.1%})")  # fmt: skip
    if top:
        print("missing colour ranges (worst first) - footage to look for:")
        for name, n, mean, _ in top:
            print(f"    {name:<26} {n:>5} cells  mean ΔE {mean:4.0f}")
    print(f"heatmaps       {out_dir / 'coverage_library.jpg'}, coverage_mosaic.jpg")
    print(f"gaps           {out_dir / 'coverage_gaps.png'}, coverage.csv")
