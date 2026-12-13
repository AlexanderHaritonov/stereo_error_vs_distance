"""Heatmap panel: ratio at every pixel, for display only.

Pixels without a LiDAR return get interpolated LiDAR depth, so their ratio is an estimate for visualization purposes.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from car_labels import CarLabel
from depth_cache import CachedFrame
from stereo_error import SKIP_COLS, SubpixelError
from visualization import _put_text, draw_boxes_with_labels, draw_panel_label

EDGE_TOL = 0.15  # blank if the nearest LiDAR depths differ by more (object edge)
DIM = 1  # background image brightness
ALPHA = 0.4  # heatmap opacity over the background
CAR_COLOR = (0, 220, 255)  # RGB, apart from the class colors
LABEL = "stereo error / expected error"
LABEL_COLOR = (255, 150, 0)  # orange with black outline: readable on bright sky and at night
# |ratio| color classes: (upper bound, RGB color, legend text)
RATIO_COLOR_CLASSES = (
    (1, (0, 140, 0), "< 1: as theory"),
    (3, (255, 220, 0), "1-3"),
    (np.inf, (230, 0, 0), "> 3: stereo fails"),
)


def dense_ratio(cached: CachedFrame, sub: SubpixelError, k=3):
    """Ratio at every pixel of a frame, (H, W), NaN = blank.

    LiDAR depth at pixels without a return: 1/dist^2-weighted mean of the k nearest returns.
    Blank: left SKIP_COLS, above the topmost LiDAR row (sky), object edges, no SGBM disparity.
    """
    disparity = cached.disparity
    H, W = disparity.shape
    v, u, z = cached.lidar_v, cached.lidar_u, cached.lidar_z
    fB = cached.fB

    top = np.full(W, H)
    np.minimum.at(top, u, v)
    has = top < H
    top = np.interp(np.arange(W), np.flatnonzero(has), top[has])

    vv, uu = np.mgrid[0:H, 0:W]
    valid = (uu >= SKIP_COLS) & (vv >= top[uu]) & (disparity > 0)
    pv, pu = vv[valid], uu[valid]

    dist, idx = cKDTree(np.c_[v, u]).query(np.c_[pv, pu], k=k)
    zn = z[idx]
    exact = dist[:, 0] == 0
    w = 1 / np.maximum(dist, 1e-6) ** 2
    z_dense = np.where(exact, zn[:, 0], (w * zn).sum(1) / w.sum(1))
    edge = ~exact & (zn.max(1) > (1 + EDGE_TOL) * zn.min(1))

    ratio = np.full((H, W), np.nan, dtype=np.float32)
    d_lidar = fB / z_dense
    ratio[pv, pu] = np.where(edge, np.nan, sub.error_ratio(disparity[pv, pu] - d_lidar))
    return ratio


def draw_heatmap(image, ratio, car_labels: list[CarLabel] = ()):
    """Color |ratio| by RATIO_COLOR_CLASSES over the dimmed RGB image; blank pixels show the image only.
    car_labels: from car_labels.frame_car_labels()."""
    out = (image * DIM).astype(np.uint8)
    a = np.abs(ratio)
    lower = 0
    for upper, color, _ in RATIO_COLOR_CLASSES:
        m = (a >= lower) & (a < upper)
        out[m] = (ALPHA * np.array(color) + (1 - ALPHA) * out[m]).astype(np.uint8)
        lower = upper
    if car_labels:
        out = draw_boxes_with_labels(out, [c.box for c in car_labels], [c.text for c in car_labels], CAR_COLOR)
    out = draw_panel_label(out, LABEL, LABEL_COLOR, outline=(0, 0, 0))
    return draw_legend(out)


def draw_legend(image):
    """Color swatches with text, top-left corner below the panel label; black outlines, readable on sky and dark."""
    out = image.copy()
    x = 6
    for i, (_, color, text) in enumerate(RATIO_COLOR_CLASSES):
        y = 26 + 18 * i
        cv2.rectangle(out, (x - 1, y - 1), (x + 13, y + 13), (0, 0, 0), 1)
        cv2.rectangle(out, (x, y), (x + 12, y + 12), color, -1)
        _put_text(out, text, (x + 18, y + 11), 0.9, (255, 255, 255), outline=(0, 0, 0))
    return out
