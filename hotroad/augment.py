"""Geometric and photometric augmentation (NumPy / OpenCV only).

Geometry is applied to the image by warping and to the labels analytically (the
centreline coordinates are transformed, then re-rasterised), so targets never get
blurred by interpolation. Matrices are in the corner convention (see hotroad.io).

The test tiles come from regions and imagery sources that are absent from training,
so the photometric part deliberately covers colour casts, haze, blur, lower native
resolution, sensor noise and JPEG artefacts.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def random_affine(rng: np.random.Generator, src_hw: Tuple[int, int], out_hw: Tuple[int, int],
                  rotate: str = "any", scale: Tuple[float, float] = (0.8, 1.25), flip: bool = True,
                  centre_box: Optional[Tuple[float, float, float, float]] = None):
    """Random similarity transform. Returns (2x3 matrix source->output, zoom factor).

    centre_box (x0, y0, x1, y1): draw the window centre uniformly inside this source rectangle
    (used with a mosaic source, where the surroundings of the box are real imagery)."""
    sh, sw = src_hw
    oh, ow = out_hw
    zoom = float(np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1]))))
    if rotate == "any":
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
    elif rotate == "d4":
        theta = float(rng.integers(4)) * np.pi / 2.0
    else:
        theta = 0.0
    c, s = np.cos(theta), np.sin(theta)
    lin = zoom * np.array([[c, -s], [s, c]])
    if flip and rng.random() < 0.5:
        lin = lin @ np.diag([-1.0, 1.0])
    # keep the output window inside the source whenever the source is large enough
    if centre_box is not None:
        cx = float(rng.uniform(centre_box[0], centre_box[2]))
        cy = float(rng.uniform(centre_box[1], centre_box[3]))
    else:
        ext = np.abs(np.linalg.inv(lin)) @ np.array([ow / 2.0, oh / 2.0])
        cx = float(rng.uniform(ext[0], sw - ext[0])) if sw > 2 * ext[0] else sw / 2.0
        cy = float(rng.uniform(ext[1], sh - ext[1])) if sh > 2 * ext[1] else sh / 2.0
    shift = np.array([ow / 2.0, oh / 2.0]) - lin @ np.array([cx, cy])
    return np.hstack([lin, shift[:, None]]), zoom


def apply_affine(lines: Sequence[np.ndarray], mat: np.ndarray) -> List[np.ndarray]:
    lin, shift = mat[:, :2], mat[:, 2]
    return [np.asarray(ln, dtype=np.float64) @ lin.T + shift for ln in lines]


def warp_image(img: np.ndarray, mat: np.ndarray, out_hw: Tuple[int, int], src_valid: Optional[np.ndarray] = None):
    """Warp an image with a corner-convention matrix. Returns (image, valid mask uint8).

    src_valid marks the source pixels that hold imagery (default: all of them)."""
    oh, ow = out_hw
    lin, shift = mat[:, :2], mat[:, 2]
    # OpenCV indexes pixel centres with integers: p_idx = p_corner - 0.5
    idx = np.hstack([lin, (shift + lin @ np.array([0.5, 0.5]) - 0.5)[:, None]])
    zoom = float(np.sqrt(abs(np.linalg.det(lin))))
    if zoom < 0.8:                                    # shrinking: low-pass first to avoid aliasing
        img = cv2.GaussianBlur(img, (0, 0), 0.5 * (1.0 / zoom - 1.0) + 0.3)
    out = cv2.warpAffine(img, idx, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.ones(img.shape[:2], dtype=np.uint8) if src_valid is None else src_valid.astype(np.uint8)
    valid = cv2.warpAffine(ones, idx, (ow, oh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, valid


# ----------------------------------------------------------------------------
# photometry
# ----------------------------------------------------------------------------
def photometric(rng: np.random.Generator, img: np.ndarray, strength: float = 1.0, degrade: float = 1.0) -> np.ndarray:
    """uint8 RGB -> uint8 RGB with random appearance changes.

    degrade scales how often detail is destroyed (resampling from a coarser grid, blur, noise, JPEG):
    1 = the original setting meant for unseen imagery sources, 0 = colour changes only."""
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    k = float(strength)
    if rng.random() < 0.8:                            # exposure, contrast, gamma
        mean = float(x.mean())
        x = (x - mean) * (1.0 + k * rng.uniform(-0.3, 0.3)) + mean
        x = x * (1.0 + k * rng.uniform(-0.25, 0.25)) + k * rng.uniform(-0.08, 0.08)
        if rng.random() < 0.5:
            x = np.clip(x, 0.0, 1.0) ** float(np.exp(k * rng.uniform(-0.35, 0.35)))
    if rng.random() < 0.6:                            # white balance / colour cast
        x = x * (1.0 + k * rng.uniform(-0.12, 0.12, size=3)).astype(np.float32)
    if rng.random() < 0.6:                            # saturation (sometimes fully grey)
        gray = (x @ _LUMA)[..., None]
        factor = 0.0 if rng.random() < 0.05 else 1.0 + k * rng.uniform(-0.45, 0.45)
        x = gray + (x - gray) * factor
    if rng.random() < 0.15:                           # haze
        a = k * rng.uniform(0.05, 0.3)
        x = x * (1.0 - a) + a * rng.uniform(0.6, 1.0)
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    r = rng.random() / max(float(degrade), 1e-6) if degrade > 0 else 2.0
    if r < 0.25:                                      # imagery that was upsampled from a coarser source
        f = float(rng.uniform(0.4, 0.85))
        small = cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        interp = cv2.INTER_LINEAR if rng.random() < 0.5 else cv2.INTER_CUBIC
        x = cv2.resize(small, (w, h), interpolation=interp)
    elif r < 0.40:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.4, 1.6)))
    elif r < 0.50:                                    # over-sharpened orthophotos
        x = x + float(rng.uniform(0.3, 1.0)) * (x - cv2.GaussianBlur(x, (0, 0), 1.0))
    if rng.random() < 0.3 * degrade:
        x = x + rng.normal(0.0, rng.uniform(0.005, 0.03), x.shape).astype(np.float32)
    out = (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if rng.random() < 0.25 * degrade:                 # JPEG blocks
        ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        if ok:
            out = np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])
    return out


def cutout(rng: np.random.Generator, img: np.ndarray, max_holes: int = 3,
           size: Tuple[int, int] = (12, 56)) -> np.ndarray:
    """Hide a few rectangles (tree crowns, vehicles, shadows). Labels stay, so the model
    has to carry a road across the gap, which is what the connectivity metrics reward."""
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(int(rng.integers(1, max_holes + 1))):
        bh, bw = int(rng.integers(size[0], size[1])), int(rng.integers(size[0], size[1]))
        y0, x0 = int(rng.integers(0, max(1, h - bh))), int(rng.integers(0, max(1, w - bw)))
        patch = out[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
        fill = patch.mean(axis=(0, 1)) * rng.uniform(0.5, 1.1) + rng.normal(0, 8, patch.shape)
        out[y0:y0 + bh, x0:x0 + bw] = np.clip(fill, 0, 255).astype(np.uint8)
    return out


def occlude_roads(rng: np.random.Generator, img: np.ndarray, lines: Sequence[np.ndarray], max_n: int = 3,
                  length: Tuple[int, int] = (16, 64), width: Tuple[int, int] = (12, 30),
                  valid: Optional[np.ndarray] = None, min_contrast: float = 28.0,
                  log: Optional[list] = None) -> np.ndarray:
    """Cover stretches of labelled road with texture taken from the same image; the labels stay.

    The roads the models miss are mostly alleys under roof overhangs and tree crowns: nothing of the road shows, and
    the label still runs there. Random rectangles (cutout) almost never fall on a road (roads are ~5% of the pixels)
    and a flat fill looks like nothing in the imagery. Here each cover is a rectangle laid along the road, filled
    half of the time with the strip that lies beside it (the neighbouring roofs slid over the alley) and otherwise
    with a road-free piece from elsewhere in the image (a roof, a tree, a yard). A cover is only laid when its
    texture has no labelled road and no blank imagery in it and differs in colour from the road surface it hides
    (mean RGB at least `min_contrast` apart) - sliding more of the same dirt over a dirt road hides nothing.
    `log` receives the corner points of every cover laid (for figures)."""
    h, w = img.shape[:2]
    usable = [np.asarray(ln, dtype=np.float64) for ln in lines if len(ln) >= 2]
    if not usable:
        return img
    road = np.zeros((h, w), dtype=np.uint8)
    cv2.polylines(road, [np.round(ln * 16 - 8).astype(np.int32).reshape(-1, 1, 2) for ln in usable], False, 1, 9, cv2.LINE_8, 4)
    ok = np.ones((h, w), dtype=np.uint8) if valid is None else (valid > 0).astype(np.uint8)
    seg_len = [np.hypot(*np.diff(ln, axis=0).T) for ln in usable]
    total = np.array([sl.sum() for sl in seg_len])
    if total.sum() <= 0:
        return img
    out = img.copy()
    for _ in range(int(rng.integers(1, max_n + 1))):
        k = int(rng.choice(len(usable), p=total / total.sum()))
        ln, sl = usable[k], seg_len[k]
        arc = float(rng.uniform(0.0, total[k]))
        j = int(min(np.searchsorted(np.cumsum(sl), arc), len(sl) - 1))
        if sl[j] <= 0:
            continue
        t = (ln[j + 1] - ln[j]) / sl[j]
        n = np.array([-t[1], t[0]])
        p0 = ln[j] + t * (arc - (np.cumsum(sl)[j] - sl[j]))
        if not (0 <= p0[0] < w and 0 <= p0[1] < h):
            continue
        half_l, half_w = 0.5 * float(rng.uniform(*length)), 0.5 * float(rng.uniform(*width))
        corners = np.array([p0 + a * half_l * t + b * half_w * n for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(corners * 16 - 8).astype(np.int32), 255, cv2.LINE_AA, 4)
        area = float((mask > 127).sum())
        if area < 20:
            continue
        shifts = []
        if rng.random() < 0.5:                                # the strip beside the road, either side, nearest first
            side = 1.0 if rng.random() < 0.5 else -1.0
            for extra in (float(rng.uniform(2.0, 10.0)), float(rng.uniform(10.0, 26.0))):
                for sgn in (side, -side):
                    shifts.append(-sgn * n * (2.0 * half_w + extra))
        for _ in range(8):                                    # or a piece from somewhere else
            q = np.array([rng.uniform(0, w), rng.uniform(0, h)])
            shifts.append(p0 - q)
        inside = mask > 127
        core = inside & (road > 0)                            # the road surface under the cover
        surface = out[core if core.any() else inside].reshape(-1, 3).astype(np.float32).mean(0)
        for d in shifts:                                      # out(x) = img(x - d) inside the mask
            mat = np.array([[1.0, 0.0, d[0]], [0.0, 1.0, d[1]]])
            src_road = cv2.warpAffine(road, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=1)
            src_ok = cv2.warpAffine(ok, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            if src_road[inside].mean() > 0.04 or src_ok[inside].mean() < 0.98:
                continue
            moved = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            if float(np.linalg.norm(moved[inside].reshape(-1, 3).astype(np.float32).mean(0) - surface)) < min_contrast:
                continue
            if log is not None:
                log.append(corners)
            alpha = (cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255.0)[..., None]
            out = (out.astype(np.float32) * (1.0 - alpha) + moved.astype(np.float32) * alpha + 0.5).astype(np.uint8)
            break
    return out
