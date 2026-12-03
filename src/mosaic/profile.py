"""``mosaic profile``: which colour ranges each film supplies, without a target.

The tiles of a film are counted over the named colour ranges of
``coverage.colour_name``, the names ``coverage`` and ``scout`` report. Films in
the library are read from their index (the ``mean_lab`` of every usable tile),
so it takes about a second and opens no image. A video file that is not in the
library is profiled from the samples ``scout`` takes, through the same
``sample_film``, and marked as an estimate.

It counts each tile by its *mean* colour: a tile half lawn, half sky is one mixed
tone. A profile says whether a film has green, not whether it matches a given
cell; that stays ``scout``'s job, with a target.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .coverage import _font, colour_name
from .imaging import lab_to_rgb


@dataclass
class Range:
    name: str
    tiles: int
    mean_lab: np.ndarray  # of the tiles in this range: the colour it is drawn in


@dataclass
class Profile:
    name: str
    tiles: int  # usable tiles, or usable samples of an estimate
    ranges: list[Range] = field(default_factory=list)  # most tiles first
    estimate: bool = False
    note: str = ""  # e.g. "switched off"
    error: str | None = None

    def matching(self, words: list[str] | None) -> list[Range]:
        """The ranges whose name contains one of these words (all without words)."""
        if not words:
            return self.ranges
        return [r for r in self.ranges if any(w.lower() in r.name for w in words)]

    def count(self, words: list[str] | None) -> int:
        return sum(r.tiles for r in self.matching(words))

    def share(self, words: list[str] | None) -> float:
        return self.count(words) / self.tiles if self.tiles else 0.0


def profile(name: str, labs: np.ndarray, estimate: bool = False, note: str = "") -> Profile:
    """Group the tiles' mean Lab colours by named colour range."""
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for lab in labs:
        groups[colour_name(lab)].append(lab)
    ranges = [Range(n, len(v), np.mean(v, axis=0)) for n, v in groups.items()]
    ranges.sort(key=lambda r: (-r.tiles, r.name))
    return Profile(name, len(labs), ranges, estimate, note)


def _pct(part: int, total: int) -> str:
    if not total or not part:
        return "0 %"
    share = 100 * part / total
    return "<1 %" if share < 0.5 else f"{share:.0f} %"


def report(profiles: list[Profile], words: list[str] | None, top: int) -> str:
    """One line per film. With ``words``, ranked by the share of tiles in those ranges."""
    if words:
        profiles = sorted(profiles, key=lambda p: (p.error is not None, -p.share(words)))
    labels = [p.name + (" (*)" if p.estimate else "") for p in profiles]
    width = max((len(s) for s in labels), default=0) + 2
    lines = []
    for p, label in zip(profiles, labels, strict=True):
        head = f"{label:<{width}}"
        if p.error:
            lines.append(f"{head}skipped: {p.error}")
            continue
        unit = "usable samples" if p.estimate else "tiles"
        note = f"   ({p.note})" if p.note else ""
        if not p.tiles:
            lines.append(f"{head}no usable {unit.removeprefix('usable ')}{note}")
            continue
        shown = p.matching(words)
        parts = " · ".join(f"{r.name} {_pct(r.tiles, p.tiles)}" for r in shown[:top])
        more = " · …" if len(shown) > top else ""
        if words:
            n = p.count(words)
            lines.append(
                f"{head}{_pct(n, p.tiles):>5}  {n:>6,} of {p.tiles:<6,} {unit}   "
                f"{parts or '-'}{more}{note}"
            )
        else:
            lines.append(f"{head}{p.tiles:>7,} {unit}   {parts}{more}{note}")
    return "\n".join(lines)


def bar_image(p: Profile, width: int = 900) -> Image.Image:
    """The film's ranges as one bar in their own colours, with a legend below."""
    bar_h, row_h, sw, pad = 60, 40, 80, 20
    font = _font(22)
    img = Image.new("RGB", (width, pad * 3 + bar_h + max(1, len(p.ranges)) * row_h), "white")
    d = ImageDraw.Draw(img)
    title = p.name + (" (estimated from samples)" if p.estimate else "")
    d.text((pad, pad // 2), title, fill="black", font=font)
    top = pad * 2
    if not p.tiles:
        d.text((pad, top), "No usable tiles.", fill="black", font=font)
        return img
    x, span = float(pad), width - 2 * pad
    for r in p.ranges:
        w = span * r.tiles / p.tiles
        colour = tuple(int(v) for v in lab_to_rgb(r.mean_lab))
        d.rectangle((round(x), top, round(x + w), top + bar_h), fill=colour)
        x += w
    for i, r in enumerate(p.ranges):
        y = top + bar_h + pad + i * row_h
        colour = tuple(int(v) for v in lab_to_rgb(r.mean_lab))
        d.rectangle((pad, y, pad + sw, y + row_h - 8), fill=colour)
        d.text(
            (2 * pad + sw, y + 6),
            f"{r.name}: {r.tiles:,} ({_pct(r.tiles, p.tiles)})",
            fill="black",
            font=font,
        )
    return img


def save_bars(profiles: list[Profile], out: Path, slugs: list[str]) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for p, slug in zip(profiles, slugs, strict=True):
        if p.error:
            continue
        path = out / f"{slug}.png"
        bar_image(p).save(path)
        saved.append(path)
    return saved
