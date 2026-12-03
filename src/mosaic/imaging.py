"""Colour science and small image helpers shared by every step."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

Image.MAX_IMAGE_PIXELS = None
# HEIC/HEIF, the format phones save photos in; every module that opens images imports this one.
register_heif_opener()

# sRGB (D65) -> XYZ
_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8-range sRGB (..., 3) to CIELAB (..., 3)."""
    xyz = srgb_to_linear(rgb) @ _RGB2XYZ.T / _WHITE
    eps = 216 / 24389
    kappa = 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB (..., 3) to uint8 sRGB (..., 3), clipped."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    eps = 216 / 24389
    kappa = 24389 / 27

    def inv(f: np.ndarray) -> np.ndarray:
        return np.where(f**3 > eps, f**3, (116 * f - 16) / kappa)

    xyz = np.stack([inv(fx), inv(fy), inv(fz)], axis=-1) * _WHITE
    lin = np.clip(xyz @ np.linalg.inv(_RGB2XYZ).T, 0, 1)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255), 0, 255).astype(np.uint8)


def center_crop_to_aspect(img: Image.Image, aspect: float) -> Image.Image:
    """Largest centred crop of ``img`` with width/height == ``aspect``."""
    w, h = img.size
    if w / h > aspect:
        nw = round(h * aspect)
        x0 = (w - nw) // 2
        return img.crop((x0, 0, x0 + nw, h))
    nh = round(w / aspect)
    y0 = (h - nh) // 2
    return img.crop((0, y0, w, y0 + nh))


def crop_box(
    size: tuple[int, int],
    aspect: float,
    center: tuple[float, float] = (0.5, 0.5),
    zoom: float = 1.0,
) -> tuple[int, int, int, int]:
    """A crop of width/height ``aspect`` from an image of ``size``, as a pixel box.

    ``zoom`` 1 is the largest crop that fits, ``zoom`` 2 one half as wide. The crop
    is centred on ``center`` (fractions of the image) and moved back inside the
    image where that would cross an edge. Centred at zoom 1 it is exactly the crop
    of ``center_crop_to_aspect``.
    """
    w, h = size
    nw, nh = (h * aspect, h) if w / h > aspect else (w, w / aspect)
    nw, nh = max(1, min(w, round(nw / zoom))), max(1, min(h, round(nh / zoom)))
    x0 = min(max(math.floor(center[0] * w - nw / 2), 0), w - nw)
    y0 = min(max(math.floor(center[1] * h - nh / 2), 0), h - nh)
    return x0, y0, x0 + nw, y0 + nh


def cover(
    img: Image.Image, size: tuple[int, int], resample=Image.Resampling.LANCZOS
) -> Image.Image:
    """Crop centrally to the aspect of ``size`` and resize to it."""
    cropped = center_crop_to_aspect(img, size[0] / size[1])
    return cropped.resize(size, resample, reducing_gap=3.0)


def grid_features(rgb: np.ndarray, grid: int) -> np.ndarray:
    """Mean Lab colour of a ``grid`` x ``grid`` raster over an RGB image, flattened.

    The image is averaged in pixel blocks (area average), which is what the eye
    sees at a distance. Works on (H, W, 3) arrays of any size >= grid.
    """
    small = Image.fromarray(rgb).resize((grid, grid), Image.Resampling.BOX)
    return rgb_to_lab(np.asarray(small)).reshape(-1)


def luma(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def saturation(rgb: np.ndarray) -> np.ndarray:
    """Chroma (max - min) / 255 per pixel.

    Deliberately not HSV saturation: that divides by the brightness and turns the
    noise in near-black pixels into strong "colour", which would hide credits.
    """
    rgb = rgb.astype(np.float32)
    return (rgb.max(axis=-1) - rgb.min(axis=-1)) / 255.0


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian: a cheap, well-known sharpness score."""
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())
