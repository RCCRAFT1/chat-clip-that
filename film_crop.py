#!/usr/bin/env python3
"""
film_crop.py - auto-straighten and crop film camera scans (3FR, ARW, DNG, other RAW, TIFF/JPEG/PNG).
Output: 16-bit TIFF, linear DNG (raw-editable), JPEG or PNG.

Pipeline
  1. Load (RAW via rawpy -> 16-bit RGB) and analyse a ~1600 px copy, exposure-normalised.
  2. Surround: black holder/mask, white light table, or none (already-cropped scan).
  3. Angle: line fit to the TOP edge of the film -> 0 deg (bottom edge / min-area rect as
     fallbacks), then fine-tuned to the chosen frame's own top edge when its bottom edge agrees.
  4. Border classes: surround, near-black, and - on negatives only - clear film base and
     anything brighter than it. Negative vs slide is detected (orange C41 mask, black gap
     lines, base lines) or forced with --film.
  5. Frames: column/row profiles split the strip at gaps. A gap must be mostly border, have
     sharp straight edges in the image, and be narrow (or perfectly blank, e.g. leader), so
     skies, shadows and tree lines are never mistaken for gaps; a solid full-height gap needs
     only one clean side (snow or sky next to clear base shows no step). LARGEST frame wins.
  6. Edges snap to straight full-length boundaries - but only where what is cut off is border
     or featureless, never across a faint seam in the picture - leftover border is trimmed,
     each edge is polished at FULL resolution, any straight line left along an edge is
     removed, and a small safety trim (--trim, 0.6%) is taken off every side.
  7. Rounded / soft frame corners (disposable and point-and-shoot 35mm) are cleared at full
     resolution, trimming whichever side(s) lose the least picture.
  8. The clean area is trimmed (centred, never enlarged) to an exact aspect ratio - by
     default ('auto') the film format's own shape: 3:2 for 35mm, 5:4 for 6x7, 1:1 for 6x6,
     4:3 for 6x4.5 ... (portrait frames flipped) - then rotation + crop are applied in one warp.

Usage
  python film_crop.py scan.3FR                     -> scan_crop.tif (16-bit) next to the input
  python film_crop.py scans/ -o out/ -f dng         -> linear DNGs for Lightroom / Negative Lab Pro
  python film_crop.py scans/ -o out/ --debug        -> whole folder, plus detection overlays
  python film_crop.py slide.ARW --film positive     -> force slide (positive) handling
  python film_crop.py scan.3FR --aspect 5:4         -> force one ratio on every frame (default auto)
  python film_crop.py scan.3FR --aspect none        -> keep the detected frame shape
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

RAW_EXTS = {".3fr", ".arw", ".fff", ".nef", ".cr2", ".cr3", ".dng", ".raf", ".orf", ".rw2", ".pef", ".iiq"}
IMG_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ANALYSIS_LONG_SIDE = 1600  # px; analysis resolution


# --------------------------------------------------------------------------- I/O
def load_image(path: Path, linear: bool = False) -> np.ndarray:
    """
    Return an RGB image (uint8 or uint16). RAW files (3FR, ARW, DNG, ...) are developed with
    the camera / scanner white balance into sRGB primaries. `linear=True` gives 16-bit
    linear-light data instead of gamma-encoded (used for DNG output).
    """
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1.0, 1.0) if linear else (2.222, 4.5),
            )
        return rgb
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        # OpenCV builds without WebP etc. -> fall back to Pillow
        from PIL import Image

        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if linear:   # sRGB-encoded file -> linear light
        f = to_float(rgb)
        f = np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4)
        rgb = (np.clip(f, 0, 1) * 65535 + 0.5).astype(np.uint16)
    return rgb


# XYZ (D65) -> linear sRGB: the DNG ColorMatrix for linear sRGB-primaries data
_XYZ_TO_SRGB = ((3.2404542, -1.5371385, -0.4985314),
                (-0.9692660, 1.8760108, 0.0415560),
                (0.0556434, -0.2040259, 1.0572252))


def save_dng(path: Path, rgb16_linear: np.ndarray, source_name: str = "") -> None:
    """
    Write a linear DNG (PhotometricInterpretation = LinearRaw): 16-bit, white-balanced,
    linear sRGB-primaries RGB. Opens as a raw file in Lightroom / Camera Raw / Negative Lab
    Pro, Capture One, darktable, Apple Photos / Preview.
    """
    import tifffile

    data = np.ascontiguousarray(rgb16_linear.astype(np.uint16))
    srat = [int(round(v * 10000)) for row in _XYZ_TO_SRGB for v in row]
    color_matrix = [x for v in srat for x in (v, 10000)]
    BYTE, ASCII, SHORT, LONG, RATIONAL, SRATIONAL = 1, 2, 3, 4, 5, 10
    tags = [
        (50706, BYTE, 4, (1, 4, 0, 0), True),                   # DNGVersion
        (50707, BYTE, 4, (1, 1, 0, 0), True),                   # DNGBackwardVersion
        (50708, ASCII, 0, "film_crop linear sRGB", True),       # UniqueCameraModel
        (50721, SRATIONAL, 9, tuple(color_matrix), True),       # ColorMatrix1
        (50778, SHORT, 1, 21, True),                            # CalibrationIlluminant1 = D65
        (50728, RATIONAL, 3, (1, 1, 1, 1, 1, 1), True),         # AsShotNeutral (balanced)
        (50717, LONG, 3, (65535, 65535, 65535), True),          # WhiteLevel
        (50714, LONG, 3, (0, 0, 0), True),                      # BlackLevel
        (50730, SRATIONAL, 1, (0, 1), True),                    # BaselineExposure
        (274, SHORT, 1, 1, True),                               # Orientation
    ]
    if source_name:
        tags.append((270, ASCII, 0, f"cropped by film_crop from {source_name}", True))
    tifffile.imwrite(str(path), data, photometric=34892, planarconfig="contig",
                     software="film_crop", subfiletype=0, extratags=tags, metadata=None,
                     rowsperstrip=64)


def save_image(path: Path, rgb: np.ndarray, quality: int = 95) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ext = path.suffix.lower()
    params = []
    if ext in (".jpg", ".jpeg"):
        if bgr.dtype != np.uint8:
            bgr = (bgr / 257).astype(np.uint8)
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext in (".tif", ".tiff"):
        params = [cv2.IMWRITE_TIFF_COMPRESSION, 5]  # LZW
    if not cv2.imwrite(str(path), bgr, params):
        raise IOError(f"could not write {path}")


def to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


# --------------------------------------------------------------------- analysis
@dataclass
class Result:
    angle: float            # degrees applied (counter-clockwise positive, OpenCV convention)
    angle_source: str
    rect: tuple             # (x, y, w, h) in rotated analysis coords
    scale: float            # analysis / full-res
    rot_matrix: np.ndarray  # 2x3 rotation for the analysis image (expanded canvas)
    canvas: tuple           # (w, h) of rotated analysis canvas
    candidates: list        # all frame candidates found [(x, y, w, h)]
    warnings: list


def rotation_matrix(w: int, h: int, angle: float):
    """Rotation about the image centre with the canvas expanded to fit."""
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(math.ceil(h * s + w * c)), int(math.ceil(h * c + w * s))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return M, (nw, nh)


def luminance(rgb_f: np.ndarray) -> np.ndarray:
    return (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]).astype(np.float32)


def detect_surround(img: np.ndarray, lum: np.ndarray, lab: np.ndarray):
    """
    Work out what surrounds the film (black holder/mask, white light table, or nothing) and
    return (film_mask, kind, black_thr, envelope_mask, windows_mask).

    The surround is whatever dominates the outer 2% band of the scan. Only surround-coloured
    areas connected to the scan edge count, so dark or bright areas inside the picture are safe.
    """
    h, w = lum.shape
    b = max(3, int(0.02 * min(h, w)))
    band = np.zeros((h, w), bool)
    band[:b], band[-b:], band[:, :b], band[:, -b:] = True, True, True, True

    l8 = cv2.GaussianBlur(np.clip(lum * 255, 0, 255).astype(np.uint8), (5, 5), 0)
    otsu, _ = cv2.threshold(l8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = l8[l8 < otsu], l8[l8 >= otsu]
    bg_med = float(np.median(lo)) if lo.size else 0.0
    fg_med = float(np.median(hi)) if hi.size else 255.0
    dark_thr = (bg_med + 0.30 * (fg_med - bg_med)) / 255.0

    chroma = np.hypot(lab[..., 1], lab[..., 2])
    dark = l8 / 255.0 < dark_thr
    light = (lum > 0.85) & (chroma < 14)
    dark_frac, light_frac = dark[band].mean(), light[band].mean()

    dark_level = float(np.median(lum[band & dark])) if (band & dark).any() else 1.0
    if dark_frac >= 0.5 and dark_frac >= light_frac and dark_level < 0.15:
        kind, smask = "dark", dark
        black_thr = (bg_med + 0.20 * (fg_med - bg_med)) / 255.0
    elif light_frac >= 0.5:
        # light table / flatbed backlight: adapt to its actual level so pale picture areas at
        # the frame edge (thin negative, snow, sky) are not swallowed into the surround, and
        # drop isolated bright specks so they cannot link picture highlights to it
        lvl = float(np.median(lum[band & light]))
        light = (lum > max(0.85, lvl - 0.05)) & (chroma < 14)
        light = cv2.morphologyEx(light.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        kind, smask = "light", light
        black_thr = 0.06
    else:
        return np.ones((h, w), np.uint8), "none", 0.03, np.ones((h, w), np.uint8), np.ones((h, w), np.uint8)

    # surround = surround-coloured pixels connected to the scan edge
    sm = cv2.morphologyEx(smask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels = cv2.connectedComponents(sm, connectivity=8)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    surround = np.isin(labels, edge_labels[edge_labels > 0])

    m = (~surround).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.ones((h, w), np.uint8), "none", 0.03, np.ones((h, w), np.uint8), np.ones((h, w), np.uint8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (labels == big).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    film = np.zeros_like(m)
    cv2.drawContours(film, cnts, -1, 1, thickness=cv2.FILLED)
    if film.mean() < 0.05:
        return np.ones((h, w), np.uint8), "none", 0.03, np.ones((h, w), np.uint8), np.ones((h, w), np.uint8)
    # envelope: convex hull of every sizeable window (slide frames split by black gaps,
    # holders with bars). Used to judge film type over the whole strip.
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.1 * stats[big, cv2.CC_STAT_AREA]]
    pts = np.vstack([np.column_stack(np.nonzero(labels == i)[::-1]) for i in keep])
    env = np.zeros_like(m)
    cv2.fillConvexPoly(env, cv2.convexHull(pts.astype(np.int32)), 1)
    windows = np.isin(labels, keep).astype(np.uint8)
    return film, kind, black_thr, env, windows


def fit_edge_angle(mask: np.ndarray, edge: str):
    """Fit a line to the top or bottom edge of a mask; return (angle_deg, rms_residual_px) or None."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    width = x1 - x0
    if width < 50:
        return None
    # use the central 70% of the width -> avoids rounded holder corners
    cols = np.arange(int(x0 + 0.15 * width), int(x1 - 0.15 * width))
    sub = mask[:, cols]
    has = sub.any(axis=0)
    if edge == "top":
        e = np.argmax(sub, axis=0).astype(np.float32)
    else:
        e = (sub.shape[0] - 1 - np.argmax(sub[::-1], axis=0)).astype(np.float32)
    cols, e = cols[has].astype(np.float32), e[has]
    if cols.size < 30:
        return None
    # film running off the scan: the "edge" is just the image border -> no information
    if np.mean((e <= 1) | (e >= mask.shape[0] - 2)) > 0.5:
        return None
    # robust: iteratively reject outliers
    keep = np.ones_like(cols, bool)
    for _ in range(4):
        p = np.polyfit(cols[keep], e[keep], 1)
        r = e - np.polyval(p, cols)
        sd = max(1.0, 2.5 * np.std(r[keep]))
        keep = np.abs(r) < sd
    p = np.polyfit(cols[keep], e[keep], 1)
    rms = float(np.sqrt(np.mean((e[keep] - np.polyval(p, cols[keep])) ** 2)))
    # OpenCV angle convention: positive = counter-clockwise. A top edge going down to the
    # right (slope > 0) needs a counter-clockwise turn -> angle = +atan(slope).
    return math.degrees(math.atan(p[0])), rms


def local_std(lum: np.ndarray, k: int = 7) -> np.ndarray:
    mu = cv2.blur(lum, (k, k))
    return np.sqrt(np.maximum(cv2.blur(lum * lum, (k, k)) - mu * mu, 0))


def _line_fraction(mask, inside, level=0.9, fringe=0.01):
    """Share of rows / columns (inside the film) where `mask` covers >= level of the line."""
    ys, xs = np.nonzero(inside)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ins, m = inside[y0:y1, x0:x1], (mask & inside)[y0:y1, x0:x1]
    col = m.sum(0) / np.maximum(ins.sum(0), 1)
    row = m.sum(1) / np.maximum(ins.sum(1), 1)
    fc, fr = int(fringe * len(col)), int(fringe * len(row))
    col, row = col[fc:len(col) - fc], row[fr:len(row) - fr]
    return max((col >= level).mean(), (row >= level).mean())


def detect_polarity(inside, black, base, base_lab):
    """
    negative: frame gaps / rebate are clear base -> straight, full-length lines of base colour,
              or the base has the orange C41 mask.
    positive: gaps are black -> full-length black lines inside the film.
    Nothing conclusive -> 'positive', i.e. only black / surround is treated as border, which
    can never cut picture content away.
    """
    orange = base_lab[1] > 8 and base_lab[2] > 18     # C41 mask: red-orange base
    if orange:
        return "negative"
    if _line_fraction(black, inside, 0.85) > 0.01:
        return "positive"
    if _line_fraction(base, inside, 0.9) > 0.01:
        return "negative"
    return "positive"


def classify(rgb_f, lum, lab, film, kind, black_thr, polarity="auto", env=None):
    """
    Build the border mask (True = not picture) and decide negative vs positive.

    border = outside the film
           | near-black                      (slide gaps, holder edges)
           | surround colour inside the film (light-table light through gaps / holes)
           | negative only: clear film base  (smooth, brightest material on the strip)
           | negative only: brighter than base (sprocket holes, light leaks round the film)
    """
    inside = film > 0
    black = lum < black_thr
    border = ~inside | black
    if kind == "light":
        border |= (lum > 0.9) & (np.hypot(lab[..., 1], lab[..., 2]) < 12)
    if kind == "none":
        border |= (lum > 0.99) & (np.hypot(lab[..., 1], lab[..., 2]) < 8)
        return border, "unknown", None

    sd = local_std(lum)
    usable = inside & ~border
    if usable.sum() < 500:
        return border, "unknown", None

    # clear film base candidate: the brightest smooth material on the film
    smooth = sd < np.percentile(sd[usable], 40)
    cand = usable & smooth
    if cand.sum() < 100:
        cand = usable
    hi = np.percentile(lum[cand], 97)
    base_rgb = np.median(rgb_f[cand & (lum >= hi)], axis=0)
    base_lab = cv2.cvtColor(base_rgb.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
    d = lab - base_lab
    dist = np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    base_sd = float(np.median(sd[cand & (lum >= hi)]))
    base = (dist < 12.0) & (sd < 3.0 * base_sd + 0.006)
    base = cv2.morphologyEx(base.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    if polarity == "auto":
        polarity = detect_polarity(env > 0 if env is not None else inside, black, base, base_lab)

    if polarity == "negative":
        base_l = float(0.299 * base_rgb[0] + 0.587 * base_rgb[1] + 0.114 * base_rgb[2])
        brighter = (lum >= min(base_l + 0.03, 0.985)) & (sd < 0.03)
        border = border | base | brighter
    return border, polarity, base_rgb


def runs(flags: np.ndarray):
    """[(start, end_exclusive)] of True runs."""
    f = np.concatenate([[False], flags, [False]]).astype(np.int8)
    d = np.diff(f)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def gap_segments(prof, length, gap_frac=0.6, min_frac=0.08, max_gap=0.25, solid=0.97,
                 allow_solid=True, edge_ok=None, blank_ok=None):
    """
    Split a 1-D border profile into picture segments.

    A run of border-ish lines counts as a real gap / rebate only if
      * it is mostly border (max >= 0.75, mean >= 0.6),
      * its inner sides are SHARP steps (film frame edges are; tree lines, shadows and skies
        ramp up gradually) - checked on the profile and, via `edge_ok`, in the image itself,
      * it is narrow (<= max_gap of the length), or - along the strip only - perfectly
        uniform (blank leader / blank frame).
    Anything else is picture content and is kept.
    """
    n = len(prof)
    ramp = max(3, int(0.015 * length))
    is_gap = prof >= gap_frac
    # bridge short dips inside a gap (dust, a bright line along the film edge)
    for d0, d1 in runs(~is_gap):
        if d0 > 0 and d1 < n and d1 - d0 <= ramp:
            is_gap[d0:d1] = True
    for g0, g1 in runs(is_gap):
        seg = prof[g0:g1]
        ok = seg.max() >= 0.75 and seg.mean() >= 0.6
        wide = (g1 - g0) > max_gap * length
        if wide and not (allow_solid and seg.mean() >= solid
                         and (blank_ok is None or blank_ok(g0, g1))):
            ok = False      # wide gaps are only allowed as blank (featureless) leader / frames
        # a solid, narrow gap (frame gap / rebate of clear base or black, full height) is
        # unmistakable: one clean side is enough. Next to snow, sky or a fogged frame end the
        # other side can show almost no colour step.
        solid_gap = seg.mean() >= 0.75 and seg.max() >= 0.9 and (g1 - g0) <= 0.16 * length
        side_ok = []
        # each side facing picture must be a sharp step: the "shoulder" of partly-border
        # lines (0.35..0.6) just outside the run must be short.
        for start, step in ((g0 - 1, -1), (g1, +1)):
            i, shoulder = start, 0
            while 0 <= i < n and 0.35 <= prof[i] < gap_frac:
                shoulder += 1
                i += step
            good = shoulder <= ramp
            # picture-facing side: the image must show a straight colour step there
            if good and edge_ok is not None and 0 <= i < n and prof[i] < 0.35:
                # the colour step can sit at the gap's edge or, with a soft shoulder, where
                # the shoulder meets the picture
                good = edge_ok(g0 if step < 0 else g1) or (shoulder > 2 and edge_ok(i + 1 if step < 0 else i))
            side_ok.append(good)
        if solid_gap:
            ok = ok and any(side_ok)
        else:
            ok = ok and all(side_ok)
        if not ok:
            is_gap[g0:g1] = False
    return [(a, b) for a, b in runs(~is_gap) if b - a >= min_frac * length]


def step_coherence(img, axis, pos, lo, hi, thr=0.06, d=2, search=3):
    """Fraction of lines along a boundary at `pos` that show a colour step (best of +-search)."""
    best = 0.0
    n = img.shape[1] if axis == 0 else img.shape[0]
    for p in range(pos - search, pos + search + 1):
        a, b = p - d, p + d
        if a < 0 or b >= n:
            continue
        if axis == 0:   # vertical boundary at column p, sampled over rows lo:hi
            diff = np.abs(img[lo:hi, b] - img[lo:hi, a]).sum(axis=1)
        else:           # horizontal boundary at row p, sampled over columns lo:hi
            diff = np.abs(img[b, lo:hi] - img[a, lo:hi]).sum(axis=1)
        best = max(best, float((diff > thr).mean()))
    return best


def find_frames(border: np.ndarray, film: np.ndarray, img: np.ndarray, min_step=0.4):
    """Split the strip into frames using column and row border profiles."""
    ys, xs = np.nonzero(film)
    fy0, fy1, fx0, fx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    region = border[fy0:fy1, fx0:fx1]
    W, H = fx1 - fx0, fy1 - fy0

    out = []
    # split along the strip (its long axis) first, then drop the rebate across it
    axis = 0 if W >= H else 1
    prof = np.convolve(region.mean(axis=axis), np.ones(3) / 3, mode="same")
    length = W if axis == 0 else H
    o1, o2 = (fx0, fy0) if axis == 0 else (fy0, fx0)        # offsets along / across the strip
    span = (fy0, fy1) if axis == 0 else (fx0, fx1)
    edge1 = lambda p: step_coherence(img, axis, o1 + p, *span) >= min_step
    sd = local_std(luminance(img))

    def blank1(g0, g1):
        """Blank leader / unexposed frame: featureless film, not thin-negative picture."""
        reg = sd[fy0:fy1, fx0 + g0:fx0 + g1] if axis == 0 else sd[fy0 + g0:fy0 + g1, fx0:fx1]
        return reg.size > 0 and float(np.median(reg)) < 0.004

    for a0, a1 in gap_segments(prof, length, edge_ok=edge1, blank_ok=blank1):
        sub = region[:, a0:a1] if axis == 0 else region[a0:a1, :]
        prof2 = np.convolve(sub.mean(axis=1 - axis), np.ones(3) / 3, mode="same")
        length2 = H if axis == 0 else W
        span2 = (o1 + a0, o1 + a1)
        edge2 = lambda p, span2=span2: step_coherence(img, 1 - axis, o2 + p, *span2) >= min_step
        for b0, b1 in gap_segments(prof2, length2, max_gap=0.2, allow_solid=False, edge_ok=edge2):
            if axis == 0:
                x, y, w, h = fx0 + a0, fy0 + b0, a1 - a0, b1 - b0
            else:
                x, y, w, h = fx0 + b0, fy0 + a0, b1 - b0, a1 - a0
            out.append((int(x), int(y), int(w), int(h)))
    uniq = []
    for r in sorted(out, key=lambda r: -r[2] * r[3]):
        if not any(_iou(r, u) > 0.8 for u in uniq):
            uniq.append(r)
    return uniq, (int(fx0), int(fy0), int(W), int(H))


def _iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


def tighten(rect, border, max_edge_frac=0.04, max_chunk_frac=0.3, chunks=12, max_shrink=0.04,
            snapped=(), snapped_shrink=0.006):
    """
    Move each edge inward until that edge line contains (almost) no border pixels - both
    overall and in every section of it, so a thin wedge of rebate along one end of an
    edge (frame not quite parallel) is also removed.
    """
    x, y, w, h = rect
    x0, y0, x1, y1 = x, y, x + w, y + h
    # a side already snapped to a straight frame edge only needs a few lines more: anything
    # deeper that still looks like "border" is picture content (thin shadows on a negative
    # match clear base). The full-resolution polish removes any thin wedge left there.
    lim = {sd: int((snapped_shrink if sd in snapped else max_shrink) * (h if sd in ("top", "bottom") else w))
           for sd in ("top", "bottom", "left", "right")}
    sx0 = sx1 = sy0 = sy1 = 0

    def dirty(line):
        line = line.reshape(line.shape[0], -1) if line.ndim > 1 else line[None]
        v = line.mean(axis=0)
        if v.mean() > max_edge_frac:
            return True
        parts = np.array_split(v, chunks)
        return max(p.mean() for p in parts if p.size) > max_chunk_frac

    changed = True
    while changed:
        changed = False
        if sy0 < lim["top"] and dirty(border[y0:y0 + 2, x0:x1]):
            y0 += 1; sy0 += 1; changed = True
        if sy1 < lim["bottom"] and dirty(border[y1 - 2:y1, x0:x1]):
            y1 -= 1; sy1 += 1; changed = True
        if sx0 < lim["left"] and dirty(border[y0:y1, x0:x0 + 2].T):
            x0 += 1; sx0 += 1; changed = True
        if sx1 < lim["right"] and dirty(border[y0:y1, x1 - 2:x1].T):
            x1 -= 1; sx1 += 1; changed = True
    hit = [n for n, s_ in (("top", sy0), ("bottom", sy1), ("left", sx0), ("right", sx1))
           if n not in snapped and s_ >= lim[n]]
    return (x0, y0, x1 - x0, y1 - y0), hit


def _innermost_peak(coh, level, inner_is_high, accept=None):
    """Innermost local maximum of the coherence profile that exceeds `level` (and that
    `accept(pos)` agrees with, when given)."""
    n = coh.size
    peaks = [i for i in range(n)
             if coh[i] > level and coh[i] >= coh[max(0, i - 2):i + 3].max()]
    if not peaks:
        return None
    # collapse plateaus to their centre
    groups, cur = [], [peaks[0]]
    for i in peaks[1:]:
        if i - cur[-1] <= 1:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    order = groups[::-1] if inner_is_high else groups
    for g in order:
        pos = int(round(np.mean(g)))
        if accept is None or accept(pos):
            return pos
    return None


def refine_edges(rot: np.ndarray, rect, outward=0.01, inward=0.05, coherence=0.55, thr=0.06,
                 border=None):
    """
    Snap each side of the rectangle to the innermost straight boundary near it.

    A real frame edge (film rebate, holder edge, light-leak band) is a colour step that runs
    across the WHOLE side, so most columns (for top/bottom) show a step at the same row.
    Picture content rarely does, so it is ignored. With a `border` mask, a step inside the
    frame is only taken if what it would cut off (between it and the frame edge) is mostly
    border: faint seams in the picture (overlapping exposures, scanner lines) are skipped.
    """
    x, y, w, h = rect
    H, W = rot.shape[:2]
    if border is not None:
        lb = cv2.GaussianBlur(luminance(rot), (0, 0), 1.0)
        gx = np.abs(cv2.Sobel(lb, cv2.CV_32F, 1, 0, ksize=3))     # change along x
        gy = np.abs(cv2.Sobel(lb, cv2.CV_32F, 0, 1, ksize=3))     # change along y
    xs0, xs1 = x + int(0.05 * w), x + int(0.95 * w)
    ys0, ys1 = y + int(0.05 * h), y + int(0.95 * h)

    def cut_ok(side, p):
        if border is None:
            return True
        if side == "top":
            strip = border[y:p, xs0:xs1]
        elif side == "bottom":
            strip = border[p:y + h, xs0:xs1]
        elif side == "left":
            strip = border[ys0:ys1, x:p]
        else:
            strip = border[ys0:ys1, p:x + w]
        if strip.size == 0:
            return True
        depth_ = min(strip.shape)
        side_len = w if side in ("left", "right") else h
        if depth_ <= max(8, int(0.01 * side_len)) or strip.mean() >= 0.5:
            return True       # the blurred frame-edge transition itself, or border
        # a deeper cut must remove something featureless (rebate, leak band, fog, carrier
        # shadow), never textured picture. Texture is measured ALONG the side only: edges
        # parallel to it (rebate / carrier / frame edges) are not texture.
        along = gx if side in ("top", "bottom") else gy
        sl = {"top": (slice(y, p), slice(xs0, xs1)), "bottom": (slice(p, y + h), slice(xs0, xs1)),
              "left": (slice(ys0, ys1), slice(x, p)), "right": (slice(ys0, ys1), slice(p, x + w))}[side]
        inner = along[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
        a_strip = float(np.mean(along[sl]))
        return a_strip < 0.5 * float(np.mean(inner)) and a_strip < 0.017   # featureless outright
    blur = cv2.GaussianBlur(rot, (0, 0), 1.0)
    found = {}

    def coherent_steps(strip, axis_len_first):
        # strip: (L, N, 3) - L positions along the search direction, N samples across the side
        d = 2
        diff = np.abs(strip[2 * d:] - strip[:-2 * d]).sum(axis=2)  # colour step at each position
        diff = np.pad(diff, ((d, d), (0, 0)))
        diff = cv2.dilate(diff.astype(np.float32), np.ones((3, 1), np.uint8))  # tolerate slight bow
        return (diff > thr).mean(axis=1)

    # top / bottom: search rows, sample the middle 90% of the width
    xs0, xs1 = x + int(0.05 * w), x + int(0.95 * w)
    for side in ("top", "bottom"):
        if side == "top":
            a, b = max(0, y - int(outward * h)), min(H, y + int(inward * h))
        else:
            a, b = max(0, y + h - int(inward * h)), min(H, y + h + int(outward * h))
        if b - a < 10:
            continue
        coh = coherent_steps(blur[a:b, xs0:xs1], True)
        pos = _innermost_peak(coh, coherence, inner_is_high=(side == "top"),
                              accept=lambda p, side=side, a=a: cut_ok(side, a + p))
        if pos is not None:
            found[side] = a + pos

    # left / right: search columns, sample the middle 90% of the height
    ys0, ys1 = y + int(0.05 * h), y + int(0.95 * h)
    for side in ("left", "right"):
        if side == "left":
            a, b = max(0, x - int(outward * w)), min(W, x + int(inward * w))
        else:
            a, b = max(0, x + w - int(inward * w)), min(W, x + w + int(outward * w))
        if b - a < 10:
            continue
        strip = blur[ys0:ys1, a:b].transpose(1, 0, 2)
        coh = coherent_steps(strip, True)
        pos = _innermost_peak(coh, coherence, inner_is_high=(side == "left"),
                              accept=lambda p, side=side, a=a: cut_ok(side, a + p))
        if pos is not None:
            found[side] = a + pos

    x0, y0, x1, y1 = x, y, x + w, y + h
    pad = 3  # step past the (blurred) transition itself
    if "top" in found:
        y0 = found["top"] + pad
    if "bottom" in found:
        y1 = found["bottom"] - pad
    if "left" in found:
        x0 = found["left"] + pad
    if "right" in found:
        x1 = found["right"] - pad
    if x1 - x0 < 0.8 * w or y1 - y0 < 0.8 * h:  # failsafe: refinement went wild, ignore it
        return rect, {}
    return (x0, y0, x1 - x0, y1 - y0), found


def analyse(rgb: np.ndarray, inset: float = 0.0025, max_angle: float = 15.0,
            angle_override: float | None = None, polarity: str = "auto"):
    warnings = []
    H, W = rgb.shape[:2]
    scale = min(1.0, ANALYSIS_LONG_SIDE / max(H, W))
    small = cv2.resize(to_float(rgb), (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    # exposure-independent: bring the brightest material (base / light) to ~1.0
    ref = np.percentile(small.max(axis=2), 99.5)  # brightest channel -> no colour clipping
    if ref > 1e-4:
        small = np.clip(small / ref, 0, 1)

    # ---- 1. what surrounds the film, and where is the film
    lum = luminance(small)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    film, kind, black_thr, env, windows = detect_surround(small, lum, lab)
    if kind == "none":
        warnings.append("no holder/light-table surround found - treating the scan as already "
                        "framed; only thin straight borders are trimmed")

    # ---- 2. angle from the TOP edge of the film (fallbacks: bottom edge, min-area rect)
    if angle_override is not None:
        angle, src = angle_override, "manual"
    elif kind == "none":
        angle, src = 0.0, "none (no film edge visible)"
    else:
        angle, src = 0.0, "none"
        edge_src = film
        if kind == "dark" and env.sum() > film.sum() * 1.15:
            # several windows (e.g. slide frames split by black gaps): fit across all of them
            edge_src = windows
        top = fit_edge_angle(edge_src, "top")
        bot = fit_edge_angle(edge_src, "bottom")
        if top and abs(top[0]) <= max_angle and top[1] < 3.0:
            angle, src = top[0], f"top edge (rms {top[1]:.2f}px)"
            if bot and abs(bot[0] - top[0]) > 1.0:
                warnings.append(f"top/bottom edges disagree ({top[0]:.2f} vs {bot[0]:.2f} deg); used top")
        elif bot and abs(bot[0]) <= max_angle and bot[1] < 3.0:
            angle, src = bot[0], f"bottom edge (rms {bot[1]:.2f}px)"
            warnings.append("top edge unusable, straightened from the bottom edge")
        else:
            cnts, _ = cv2.findContours(film, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                (_, _), (_, _), a = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
                a = a - 90 if a > 45 else a
                if abs(a) <= max_angle:
                    angle, src = a, "min-area rectangle"
            warnings.append("film edges not straight enough for a line fit; angle from min-area rectangle")

    def frame_at(angle):
        """Rotate the analysis copy by `angle` and find the frame. Returns a dict."""
        notes = []
        M, (cw, ch) = rotation_matrix(sw, sh, angle)
        fill = (1.0, 1.0, 1.0) if kind == "light" else (0.0, 0.0, 0.0)
        rot = cv2.warpAffine(small, M, (cw, ch), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        # classify on a lightly denoised copy so film grain / scanner noise does not matter
        rden = cv2.GaussianBlur(rot, (0, 0), 1.5)
        rlum = luminance(rden)
        rlab = cv2.cvtColor(rden, cv2.COLOR_RGB2LAB)
        rfilm = cv2.warpAffine(film, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)
        if kind != "none":
            rfilm = cv2.erode(rfilm, np.ones((3, 3), np.uint8))  # drop interpolation fringe
        renv = cv2.warpAffine(env, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)
        border, pol, base_rgb = classify(rden, rlum, rlab, rfilm, kind, black_thr, polarity, renv)

        # candidate frames; failsafe: keep the LARGEST picture area
        if kind == "none":
            cands, best = [], (0, 0, cw, ch)
        else:
            cands, film_bb = find_frames(border, rfilm, rden)
            if not cands:
                notes.append("no frame gaps detected; cropping to the film area")
                best = film_bb
            else:
                best = max(cands, key=lambda r: r[2] * r[3])
                if len(cands) > 1:
                    areas = sorted((r[2] * r[3] for r in cands), reverse=True)
                    if areas[1] > 0.85 * areas[0]:
                        notes.append("several frames of similar size; kept the largest - check result")

        # snap to the frame edges, make sure no border is left, then a small safety inset
        rect, snapped = refine_edges(rot, best, inward=0.03 if kind == "none" else 0.05,
                                     border=border if kind != "none" else None)
        rect, hit = tighten(rect, border, max_shrink=0.02 if kind == "none" else 0.04,
                            snapped=tuple(snapped))
        if hit:
            notes.append(f"edge tightening hit its limit on: {', '.join(hit)}")
        x, y, w, h = rect
        dx, dy = int(round(inset * w)), int(round(inset * h))
        rect = (x + dx, y + dy, w - 2 * dx, h - 2 * dy)
        return dict(M=M, size=(cw, ch), rot=rot, rden=rden, border=border, pol=pol, base=base_rgb,
                    cands=cands, best=best, rect=rect, notes=notes)

    f = frame_at(angle)

    # ---- 6. fine-tune: level the chosen frame's own TOP edge (bottom edge as fallback)
    if angle_override is not None or kind == "none":
        pass
    else:
        # A genuine residual tilt shows on BOTH the top and bottom edge of the frame; requiring
        # agreement rejects false slopes (two nearby parallel edges, picture content).
        dt = frame_edge_tilt(f["rden"], f["best"], "top")
        db = frame_edge_tilt(f["rden"], f["best"], "bottom")
        if dt and db and abs(dt[0] - db[0]) < 0.15 and 0.03 <= abs(dt[0]) <= 1.5:
            f2 = frame_at(angle + dt[0])
            r2, r1 = f2["rect"], f["rect"]
            if r2[2] * r2[3] >= 0.9 * r1[2] * r1[3]:   # failsafe: must still find the frame
                angle += dt[0]
                src += f"; frame top edge {dt[0]:+.3f} (bottom agrees {db[0]:+.3f})"
                f = f2

    res = Result(angle, src, f["rect"], scale, f["M"], f["size"], f["cands"], warnings + f["notes"])
    res.film_kind, res.polarity, res.norm = kind, f["pol"], float(ref) if ref > 1e-4 else 1.0
    res.base_rgb = f["base"] if f["pol"] == "negative" else None
    res.black_thr = black_thr
    return res, f["rot"], f["border"]


def frame_edge_tilt(img, rect, side="top", band=0.03, min_cols=0.5):
    """
    Residual tilt of one edge of the frame itself: per column, find the strongest colour step
    near that edge, robust-fit a line through those points.
    Returns (angle_deg, rms_px) or None if the edge is not clear enough.
    """
    x, y, w, h = rect
    H = img.shape[0]
    c0, c1 = x + int(0.1 * w), x + int(0.9 * w)
    yc = y if side == "top" else y + h
    r0, r1 = max(2, yc - int(band * h)), min(H - 3, yc + int(band * h))
    if r1 - r0 < 6 or c1 - c0 < 50:
        return None
    sub = img[r0 - 2:r1 + 2, c0:c1]
    diff = np.abs(sub[4:] - sub[:-4]).sum(axis=2)           # (rows, cols) colour step
    strength = diff.max(axis=0)
    # innermost strong step = the picture boundary (outer ones are rebate / holder edges)
    strong = diff >= np.maximum(0.5 * strength, 0.08)[None, :]
    if side == "top":
        pos = (strong.shape[0] - 1 - np.argmax(strong[::-1], axis=0)).astype(np.float32)
    else:
        pos = np.argmax(strong, axis=0).astype(np.float32)
    keep = strength > 0.08
    if keep.mean() < min_cols:
        return None
    xs = np.arange(c0, c1, dtype=np.float32)[keep]
    ys = pos[keep]
    inl = np.ones_like(xs, bool)
    for _ in range(5):
        p = np.polyfit(xs[inl], ys[inl], 1)
        r = ys - np.polyval(p, xs)
        inl = np.abs(r) < max(1.0, 2.0 * np.std(r[inl]))
    if inl.sum() < min_cols * (c1 - c0):
        return None
    p = np.polyfit(xs[inl], ys[inl], 1)
    rms = float(np.sqrt(np.mean((ys[inl] - np.polyval(p, xs[inl])) ** 2)))
    if rms > 1.0:
        return None
    return math.degrees(math.atan(p[0])), rms


def _warp_region(rgb, res, x, y, w, h):
    """Full-resolution pixels of an (x, y, w, h) region given in rotated analysis coords."""
    s = res.scale
    Mf = res.rot_matrix.copy()
    Mf[:, 2] = Mf[:, 2] / s - np.array([x / s, y / s])
    out_w, out_h = max(1, int(math.floor(w / s + 1e-6))), max(1, int(math.floor(h / s + 1e-6)))
    return Mf, (out_w, out_h)


# standard film frame shapes (long:short): 6x6, 6x7 / 4x5, 6x4.5, 35mm / 6x9, 6x12, XPan / 6x17
FILM_RATIOS = ((1, 1), (5, 4), (4, 3), (3, 2), (2, 1), (65, 24), (3, 1))


def parse_aspect(text):
    """'5:4' -> (5, 4); 'auto' -> 'auto'; 'none' / '' -> None."""
    if not text or str(text).lower() in ("none", "off", "free"):
        return None
    if str(text).lower() == "auto":
        return "auto"
    a, b = str(text).replace("x", ":").split(":")
    a, b = int(a), int(b)
    if a <= 0 or b <= 0:
        raise ValueError(f"bad aspect ratio {text!r}")
    return (max(a, b), min(a, b))


def enforce_aspect(res, aspect):
    """
    Shrink the crop (never grow it - growing could bring border back) to an exact aspect
    ratio, centred on the clean picture area. The long side of the ratio follows the frame:
    a landscape frame gets 5:4, a portrait frame 4:5. Output pixel size is an exact multiple.
    """
    if aspect is None:
        return
    s = res.scale
    x, y, w, h = [float(v) for v in res.rect]
    W, H = math.floor(w / s + 1e-6), math.floor(h / s + 1e-6)     # full-res pixels available
    if aspect == "auto":
        # the film format's own shape: nearest standard ratio, if the frame is close to one
        r = max(W, H) / max(1, min(W, H))
        best = min(FILM_RATIOS, key=lambda q: abs(math.log(r * q[1] / q[0])))
        if abs(math.log(r * best[1] / best[0])) > 0.08:
            return
        aspect = best
    a, b = aspect if W >= H else (aspect[1], aspect[0])          # (width units, height units)
    k = min(W // a, H // b)
    if k < 1:
        return
    nW, nH = k * a, k * b
    nw, nh = nW * s, nH * s
    res.rect = (x + (w - nw) / 2.0, y + (h - nh) / 2.0, nw, nh)
    res.aspect = (a, b)
    res.aspect_trim = (W - nW, H - nH)


def polish_edges(rgb, res, margin=0.002):
    """
    Full-resolution edge polish. The analysis runs at ~1600 px, so a frame edge that is off
    by a fraction of a degree can leave a sliver of rebate a few full-res pixels wide.
    For each side, a thin band around the edge is warped at full resolution; per column the
    innermost sharp step that has smooth (border-like) material on its outer side is the
    picture boundary. The edge moves to just inside the most inward of those (95th pct).
    """
    s = res.scale
    if s >= 0.999:
        return
    x, y, w, h = [float(v) for v in res.rect]
    norm = getattr(res, "norm", 1.0)
    d = max(2, int(round(0.6 / s)))           # step distance (full-res px)
    sigma = max(1.0, 0.4 / s)
    out_band = max(6.0, 0.02 * min(w, h))     # analysis px searched outside the edge
    in_band = 1.5                             # ... and inside it
    new = {}
    for side in ("top", "bottom", "left", "right"):
        if side == "top":
            reg = (x, y - out_band, w, out_band + in_band)
        elif side == "bottom":
            reg = (x, y + h - in_band, w, out_band + in_band)
        elif side == "left":
            reg = (x - out_band, y, out_band + in_band, h)
        else:
            reg = (x + w - in_band, y, out_band + in_band, h)
        Mf, size = _warp_region(rgb, res, *reg)
        band = cv2.warpAffine(rgb, Mf, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        band = np.clip(to_float(band) / norm, 0, 1)
        if side in ("left", "right"):
            band = np.ascontiguousarray(band.transpose(1, 0, 2))   # rows = across the edge
        if side in ("bottom", "right"):
            band = band[::-1]                                     # row 0 = outermost
        band = cv2.GaussianBlur(band, (0, 0), sigma)
        L = band.shape[0]
        if L < 2 * d + 4:
            continue
        cols = slice(int(0.03 * band.shape[1]), int(0.97 * band.shape[1]), 2)
        b = band[:, cols]
        diff = np.zeros(b.shape[:2], np.float32)
        diff[d:L - d] = np.abs(b[2 * d:] - b[:-2 * d]).sum(axis=2)
        lum = luminance(b)
        strength = diff.max(axis=0)
        strong = diff >= np.maximum(0.5 * strength, 0.10)[None, :]
        pos = (L - 1 - np.argmax(strong[::-1], axis=0))           # innermost strong step
        valid = strength >= 0.12
        # outer side of the step must be smooth (rebate / gap / black), not picture texture
        for i in np.nonzero(valid)[0]:
            p = pos[i]
            seg = lum[max(0, p - 2 * d - 6):max(1, p - d), i]
            if seg.size < 3 or seg.std() > 0.03:
                valid[i] = False
        if valid.mean() < 0.2:
            continue
        # the boundary may be a slight wedge (frame not exactly parallel): fit a line through
        # it and use its deepest end, so the whole edge is cleared
        cx = np.nonzero(valid)[0].astype(np.float32)
        py = pos[valid].astype(np.float32)
        inl = np.ones_like(cx, bool)
        for _ in range(4):
            fit = np.polyfit(cx[inl], py[inl], 1)
            r = py - np.polyval(fit, cx)
            inl = np.abs(r) < max(2.0, 2.5 * np.std(r[inl]))
        deepest = max(np.polyval(fit, 0), np.polyval(fit, len(valid) - 1))
        deepest = min(deepest, float(np.percentile(py, 99)) + 2)        # never trust a wild fit
        side_len = (w if side in ("top", "bottom") else h) / s          # full-res length of edge
        edge = float(max(deepest, np.percentile(py[inl], 90))) + d + max(3.0, margin * side_len)
        moved = edge * s - out_band                                   # analysis px, + = inward
        moved = float(np.clip(moved, -2.0, 0.03 * (h if side in ("top", "bottom") else w)))
        new[side] = moved
    x0, y0, x1, y1 = x, y, x + w, y + h
    y0 += new.get("top", 0.0)
    y1 -= new.get("bottom", 0.0)
    x0 += new.get("left", 0.0)
    x1 -= new.get("right", 0.0)
    res.rect = (x0, y0, x1 - x0, y1 - y0)
    res.polished = new
    clear_corners(rgb, res)


def clear_corners(rgb, res, depth=0.08, zone=0.25, margin=3.0, max_depth=0.05):
    """
    Rounded / soft frame corners (disposable and point-and-shoot 35mm cameras, some
    medium-format backs) leave a curved sliver of rebate in a corner that no straight edge
    fit can see. At full resolution, for each side walk inward from the crop edge: a column
    whose edge pixel is border material (clear base on a negative, near-black otherwise) and
    that stays border material up to a sharp step is an intrusion of that depth.

    Each corner can be cleared by trimming either side, or a bit of both; the cheapest
    combination in picture area lost is used. An intrusion along a whole side (a wedge)
    trims that side.
    """
    s = res.scale
    if s >= 0.999:
        return
    norm = getattr(res, "norm", 1.0)
    base = getattr(res, "base_rgb", None)
    base_lab = None
    if base is not None:
        base_lab = cv2.cvtColor(np.asarray(base, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
    dark_thr = max(0.04, min(0.12, getattr(res, "black_thr", 0.06)))
    d = max(2, int(round(0.6 / s)))
    sigma = max(1.0, 0.4 / s)
    x, y, w, h = [float(v) for v in res.rect]
    o = 1.0                                    # analysis px of context outside the edge
    prof, ok = {}, {}
    for side in ("top", "bottom", "left", "right"):
        perp = h if side in ("top", "bottom") else w
        D = depth * perp
        if side == "top":
            reg = (x, y - o, w, o + D)
        elif side == "bottom":
            reg = (x, y + h - D, w, o + D)
        elif side == "left":
            reg = (x - o, y, o + D, h)
        else:
            reg = (x + w - D, y, o + D, h)
        Mf, size = _warp_region(rgb, res, *reg)
        band = cv2.warpAffine(rgb, Mf, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        band = np.clip(to_float(band) / norm, 0, 1)
        if side in ("left", "right"):
            band = np.ascontiguousarray(band.transpose(1, 0, 2))  # columns run top -> bottom
        if side in ("bottom", "right"):
            band = band[::-1]                                  # row 0 = outermost
        band = cv2.GaussianBlur(band, (0, 0), sigma)
        L, N = band.shape[:2]
        e = int(round(o / s))                                  # row of the crop edge
        if L < e + 4 * d or N < 20:
            continue
        lum = luminance(band)
        like = lum < dark_thr
        if base_lab is not None:
            lab = cv2.cvtColor(band, cv2.COLOR_RGB2LAB)
            dl = lab - base_lab                            # lightness falls off near edges
            dist = np.sqrt((0.5 * dl[..., 0]) ** 2 + dl[..., 1] ** 2 + dl[..., 2] ** 2)
            like |= dist < 8.0
        diff = np.zeros((L, N), np.float32)
        diff[d:L - d] = np.abs(band[2 * d:] - band[:-2 * d]).sum(axis=2)
        # run of border material starting at the crop edge, per column
        notlike = ~like[e:]
        run = np.where(notlike.any(axis=0), np.argmax(notlike, axis=0), L - e)
        valid = like[e] & (run < L - e - d)
        # the run must end on a sharp step (the frame edge), not fade into picture
        cidx = np.arange(N)
        end = np.clip(e + run, 0, L - 1)
        win = np.stack([diff[np.clip(end + k, 0, L - 1), cidx] for k in range(-d, d + 1)])
        peak = win.max(axis=0)
        valid &= peak >= 0.10
        # clear the whole (soft) transition, not just where "border colour" stops
        go = valid.copy()
        for _ in range(8 * d):
            nxt = np.clip(e + run + 1, 0, L - 1)
            go &= (nxt < L - 1) & (diff[nxt, cidx] >= np.maximum(0.03, 0.2 * peak))
            if not go.any():
                break
            run = run + go
        p = np.where(valid, run, 0).astype(np.float32)
        p = cv2.medianBlur(p.reshape(-1, 1), 5).ravel()        # drop isolated columns
        prof[side], ok[side] = p, valid

    trim = {}

    def need(side, amount):
        trim[side] = max(trim.get(side, 0.0), amount)

    # a wedge / sliver along (most of) a whole side
    other = {"top": "left", "bottom": "left", "left": "top", "right": "top"}
    for side, v in ok.items():
        if v.mean() >= 0.6:
            dep = float(np.percentile(prof[side][v], 99))
            if other[side] in prof and dep <= 0.015 * prof[other[side]].size:   # thin only
                need(side, dep + d + margin)

    # corners: (side A, corner at A's start?, side B, corner at B's start?)
    corners = (("top", True, "left", True), ("top", False, "right", True),
               ("bottom", True, "left", False), ("bottom", False, "right", False))
    for A, a_start, B, b_start in corners:
        if A not in prof or B not in prof:
            continue
        options = []
        for P, p_start, Q in ((A, a_start, B), (B, b_start, A)):
            p, v = prof[P], ok[P]
            z = max(5, int(zone * p.size))
            pz, vz = (p[:z], v[:z]) if p_start else (p[::-1][:z], v[::-1][:z])
            near = vz[: max(3, z // 10)]
            if near.mean() < 0.5 or vz.sum() < 5:
                continue
            # a rounded corner is one continuous intrusion starting at the corner, deepest
            # there and getting shallower away from it, and shallow (a few % of the frame).
            # Base-like picture details touching the edge do not look like that.
            gw = max(6, z // 15)                               # a real break in the curve
            gaps = np.convolve(~vz, np.ones(gw), mode="valid") >= gw
            stop = int(np.argmax(gaps)) if gaps.any() else z
            if stop < 5:
                continue
            pz, vz = pz[:stop].copy(), vz[:stop]
            q = max(2, stop // 4)
            head, tail_ = pz[:q][vz[:q]], pz[-q:][vz[-q:]]
            if head.size == 0 or (tail_.size and np.median(tail_) > 0.7 * np.median(head)):
                continue
            # and a smooth curve: picture edges touching the crop edge are jagged
            tv, dv = np.nonzero(vz)[0].astype(np.float32), pz[vz]
            if tv.size >= 8:
                fit = np.polyval(np.polyfit(tv, dv, 2), tv)
                if np.sqrt(np.mean((dv - fit) ** 2)) > max(3.0, 0.15 * dv.max()):
                    continue
            perp_px = prof[Q].size                     # full-res length of the other side
            if pz.max() > max_depth * perp_px:
                continue
            # trim Q by t (drops the first t columns of P), then P by the deepest remaining
            tail = np.append(np.maximum.accumulate(pz[::-1])[::-1], 0.0)
            ts = np.arange(tail.size, dtype=np.float32)
            dp = np.where(tail > 0, tail + d + margin, 0.0)
            dq = np.where(ts > 0, ts + margin, 0.0)
            cost = dp * prof[P].size + dq * prof[Q].size        # full-res px^2 lost
            i = int(np.argmin(cost))
            options.append((cost[i], P, float(dp[i]), Q, float(dq[i])))
        if options:
            _, P, ap, Q, aq = min(options)
            need(P, ap)
            need(Q, aq)
    trim = {k: v for k, v in trim.items() if v > 0}
    if not trim:
        return
    moved = {k: v * s for k, v in trim.items()}               # full-res px -> analysis px
    x0, y0, x1, y1 = x, y, x + w, y + h
    y0 += moved.get("top", 0.0)
    y1 -= moved.get("bottom", 0.0)
    x0 += moved.get("left", 0.0)
    x1 -= moved.get("right", 0.0)
    res.rect = (x0, y0, x1 - x0, y1 - y0)
    res.corners = {k: round(v) for k, v in trim.items()}


def strip_edge_lines(rgb, res, max_frac=0.015, thr=0.08, coverage=0.5):
    """
    Last check on the finished crop, at full resolution: a straight line along an edge that
    differs from the picture just inside it (rebate edge, carrier shadow, the red/dark line a
    frame edge leaves) is trimmed off. Per column, the line's depth is how far from the edge
    the pixels differ from the picture just inside; it counts only if it ends in a sharp step
    and most of the edge shows it (gradients such as light leaks and skies do not).
    """
    s = res.scale
    norm = getattr(res, "norm", 1.0)
    x, y, w, h = [float(v) for v in res.rect]
    Mf, size = _warp_region(rgb, res, x, y, w, h)
    img = cv2.warpAffine(rgb, Mf, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(np.clip(to_float(img) / norm, 0, 1), (0, 0), 1.0)
    trims = {}
    for side in ("top", "bottom", "left", "right"):
        b = img if side in ("top", "bottom") else img.transpose(1, 0, 2)
        if side in ("bottom", "right"):
            b = b[::-1]
        L = b.shape[0]
        K = max(4, int(max_frac * L))
        if 3 * K >= L:
            continue
        ref = np.median(b[K:2 * K], axis=0)                    # picture just inside, per column
        cols = slice(int(0.02 * b.shape[1]), int(0.98 * b.shape[1]))
        bb = b[:, cols]
        off = np.abs(bb[:K] - ref[None, cols]).sum(axis=2) > thr   # (K, N) differs from inside
        # per column: depth of the line = rows differing from the inside, starting at the edge
        depth = np.where((~off).any(axis=0), np.argmax(~off, axis=0), K)
        n = depth.size
        ci = np.arange(n)
        lo = np.clip(depth - 2, 0, None)
        hi = np.clip(depth + 2, 0, L - 1)
        step = np.abs(bb[hi, ci] - bb[lo, ci]).sum(axis=1)
        # a real line: touches the edge, ends in a sharp step, and is thinner than the band
        good = (depth >= 1) & (depth < K) & (step > 0.75 * thr)
        if good.mean() >= coverage:
            # the line is straight (maybe a slight wedge): robust line fit through the depths,
            # trim to its deepest end - picture details touching the edge are outliers
            cx, py = ci[good].astype(np.float32), depth[good].astype(np.float32)
            inl = np.ones_like(cx, bool)
            for _ in range(5):
                fit = np.polyfit(cx[inl], py[inl], 1)
                r = py - np.polyval(fit, cx)
                inl = np.abs(r) < max(1.5, 2.0 * np.std(r[inl]))
            deepest = max(np.polyval(fit, 0), np.polyval(fit, n - 1))
            deepest = min(deepest, float(np.percentile(py, 95)))
            trims[side] = int(math.ceil(deepest)) + max(2, int(0.001 * L))
    if trims:
        x0, y0, x1, y1 = x, y, x + w, y + h
        y0 += trims.get("top", 0) * s
        y1 -= trims.get("bottom", 0) * s
        x0 += trims.get("left", 0) * s
        x1 -= trims.get("right", 0) * s
        res.rect = (x0, y0, x1 - x0, y1 - y0)
        res.edge_lines = trims


def safety_trim(res, frac):
    """Crop in a further `frac` of the short side on every side (same pixel count each side)."""
    if frac <= 0:
        return
    x, y, w, h = [float(v) for v in res.rect]
    t = frac * min(w, h)
    res.rect = (x + t, y + t, w - 2 * t, h - 2 * t)
    res.safety_px = int(round(t / res.scale))


def warp_crop(img: np.ndarray, res: Result) -> np.ndarray:
    """Rotate + crop any full-resolution image of the scan with the final geometry."""
    Mf, size = _warp_region(img, res, *res.rect)
    return cv2.warpAffine(img, Mf, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def apply_full(rgb: np.ndarray, res: Result, polish: bool = True, aspect=None,
               trim: float = 0.0) -> np.ndarray:
    """Polish the edges at full resolution, strip leftover edge lines, apply the safety trim,
    fix the aspect ratio, then rotate + crop in one warp."""
    if polish:
        polish_edges(rgb, res)
        strip_edge_lines(rgb, res)
    safety_trim(res, trim)
    enforce_aspect(res, aspect)
    Mf, size = _warp_region(rgb, res, *res.rect)
    return cv2.warpAffine(rgb, Mf, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def debug_overlay(rot: np.ndarray, border: np.ndarray, res: Result) -> np.ndarray:
    vis = np.clip(rot * 255, 0, 255).astype(np.uint8).copy()
    tint = vis.copy()
    tint[border] = (0.5 * tint[border] + [0, 0, 127]).astype(np.uint8)  # border -> blue tint
    vis = tint
    for (x, y, w, h) in res.candidates:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 200, 0), 2)
    x, y, w, h = [int(round(v)) for v in res.rect]
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(vis, f"angle {res.angle:+.3f} deg", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)
    return vis


# --------------------------------------------------------------------------- batch
def list_inputs(paths) -> list[Path]:
    """Scan files (RAW / images) from files and folders, skipping our own outputs."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(q for q in p.iterdir() if q.suffix.lower() in RAW_EXTS | IMG_EXTS
                            and not q.stem.endswith(("_crop", "_debug")) and not q.name.startswith("."))
        else:
            files.append(p)
    return files


def crop_file(path: Path, dest_dir: Path | None, fmt: str | None = None, *, aspect="auto",
              trim=0.006, inset=0.0025, max_angle=15.0, angle=None, film="auto",
              debug_file=False) -> dict:
    """
    Crop one scan and save it. Returns a dict with the saved path, the 8-bit-able output and
    debug images (numpy), the Result and a human-readable report (list of lines).
    Raises on unreadable input.
    """
    rgb = load_image(path)
    res, rot, border = analyse(rgb, inset=inset, max_angle=max_angle,
                               angle_override=angle, polarity=film)
    out = apply_full(rgb, res, aspect=parse_aspect(aspect), trim=trim)
    dbg = debug_overlay(rot, border, res)          # drawn after the crop -> shows the final box

    dest_dir = Path(dest_dir) if dest_dir else path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = fmt if fmt else (".tif" if path.suffix.lower() in RAW_EXTS else path.suffix.lower())
    ext = ext if ext.startswith(".") else "." + ext
    ext = {".jpeg": ".jpg", ".tiff": ".tif", ".webp": ".png"}.get(ext.lower(), ext.lower())
    stem = path.name[: -len(path.suffix)] if path.suffix else path.name
    for inner in (".tif", ".tiff", ".jpg", ".jpeg", ".png"):        # 'scan.tif.dng' -> 'scan'
        if stem.lower().endswith(inner):
            stem = stem[: -len(inner)]
    dest = dest_dir / f"{stem}_crop{ext}"
    if ext == ".dng":
        # same geometry, linear-light pixels: a raw-editable file for Lightroom / NLP etc.
        save_dng(dest, warp_crop(load_image(path, linear=True), res), path.name)
    else:
        save_image(dest, out)

    lines = [f"rotation : {res.angle:+.3f} deg  ({res.angle_source})",
             f"film     : {res.polarity}, surround {res.film_kind}; "
             f"{len(res.candidates)} frame candidate(s), kept largest"]
    if getattr(res, "edge_lines", None):
        lines.append("edges    : leftover edge line removed - trimmed "
                     + ", ".join(f"{k} {v} px" for k, v in res.edge_lines.items()))
    if getattr(res, "safety_px", 0):
        lines.append(f"trim     : extra {res.safety_px} px safety crop on every side ({trim:g})")
    if getattr(res, "corners", None):
        lines.append("corners  : rounded/soft frame corner cleared - trimmed "
                     + ", ".join(f"{k} {v} px" for k, v in res.corners.items()))
    if getattr(res, "aspect", None):
        tw, th = res.aspect_trim
        lines.append(f"aspect   : {res.aspect[0]}:{res.aspect[1]} "
                     f"(trimmed {tw} px width, {th} px height, centred)")
    lines.append(f"output   : {out.shape[1]} x {out.shape[0]}  -> {dest}")
    lines += [f"warning  : {w}" for w in res.warnings]
    dbg_path = None
    if debug_file:
        dbg_path = dest_dir / f"{stem}_debug.jpg"
        save_image(dbg_path, dbg)
        lines.append(f"debug    : {dbg_path}")
    return dict(dest=dest, out=out, debug=dbg, debug_path=dbg_path, res=res, report=lines,
                norm=res.norm)


# --------------------------------------------------------------------------- CLI
def process(path: Path, outdir: Path | None, fmt: str, args) -> bool:
    print(f"\n== {path.name}")
    try:
        r = crop_file(path, outdir, fmt, aspect=args.aspect, trim=args.trim, inset=args.inset,
                      max_angle=args.max_angle, angle=args.angle, film=args.film,
                      debug_file=args.debug)
    except Exception as e:  # noqa: BLE001
        print(f"   ! failed: {e}")
        return False
    for line in r["report"]:
        print("   " + line)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Straighten and crop film scans (3FR/ARW/TIFF/JPEG).")
    ap.add_argument("inputs", nargs="+", type=Path, help="files or folders")
    ap.add_argument("-o", "--outdir", type=Path, help="output folder (default: next to input)")
    ap.add_argument("-f", "--format", choices=["tif", "dng", "jpg", "png"],
                    help="output format: tif (16-bit), dng (linear DNG, raw-editable), jpg, png "
                         "(default: tif for RAW input)")
    ap.add_argument("--trim", type=float, default=0.006,
                    help="extra safety crop on every side after detection, as a fraction of the "
                         "short side (default 0.006 = 0.6%%; 0 to disable)")
    ap.add_argument("--inset", type=float, default=0.0025,
                    help="extra safety crop per side as a fraction of the frame (default 0.0025)")
    ap.add_argument("--film", choices=["auto", "negative", "positive"], default="auto",
                    help="film type; auto detects slides by their black frame gaps (default auto)")
    ap.add_argument("--aspect", default="auto",
                    help="output aspect ratio, e.g. 5:4, 3:2, 1:1; 'auto' = the film format's own "
                         "shape (3:2 for 35mm, 1:1 for 6x6, 5:4 for 6x7 ...); 'none' = keep the "
                         "detected frame shape (default auto; portrait frames get e.g. 2:3 / 4:5)")
    ap.add_argument("--max-angle", type=float, default=15.0, help="largest tilt to correct (deg)")
    ap.add_argument("--angle", type=float, help="force a rotation angle (deg, CCW positive)")
    ap.add_argument("--debug", action="store_true", help="also write an overlay showing detection")
    args = ap.parse_args(argv)

    files = list_inputs(args.inputs)
    if not files:
        print("no input files found")
        return 1
    fmt = f".{args.format}" if args.format else None
    ok = sum(process(f, args.outdir, fmt, args) for f in files)
    print(f"\n{ok}/{len(files)} processed")
    return 0 if ok == len(files) else 2


if __name__ == "__main__":
    sys.exit(main())
