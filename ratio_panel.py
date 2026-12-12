"""Heatmap panel: ratio at every pixel, for display only.

Pixels without a LiDAR return get interpolated LiDAR depth, so their ratio is an estimate for visualization purposes.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from stereo_error import SKIP_COLS, error_ratio
from visualization import draw_boxes_with_labels

EDGE_TOL = 0.15  # blank if the nearest LiDAR depths differ by more (object edge)
DIM = 0.4  # background image brightness
ALPHA = 0.75  # heatmap opacity over the background
CAR_COLOR = (0, 220, 255)  # RGB, apart from the class colors
# |ratio| color classes: (upper bound, RGB color, legend text)
RATIO_COLOR_CLASSES = (
    (1, (0, 200, 0), "< 1: as theory"),
    (3, (255, 220, 0), "1-3"),
    (np.inf, (230, 0, 0), "> 3: stereo fails"),
)


def dense_ratio(npz, sigma_d, b_d, k=3):
    """Ratio at every pixel of a cached frame, (H, W), NaN = blank.

    LiDAR depth at pixels without a return: 1/dist^2-weighted mean of the k nearest returns.
    Blank: left SKIP_COLS, above the topmost LiDAR row (sky), object edges, no SGBM disparity.
    """
    disparity = npz["disparity"]
    H, W = disparity.shape
    v, u, z = npz["lidar_v"], npz["lidar_u"], npz["lidar_z"]
    fB = float(npz["fx"] * npz["baseline"])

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
    ratio[pv, pu] = np.where(edge, np.nan, error_ratio(disparity[pv, pu] - d_lidar, sigma_d, b_d))
    return ratio


def draw_heatmap(image, ratio, car_labels=()):
    """Color |ratio| by RATIO_COLOR_CLASSES over the dimmed RGB image; blank pixels show the image only.
    car_labels: [(box, text)] from car_labels.frame_car_labels()."""
    out = (image * DIM).astype(np.uint8)
    a = np.abs(ratio)
    lower = 0
    for upper, color, _ in RATIO_COLOR_CLASSES:
        m = (a >= lower) & (a < upper)
        out[m] = (ALPHA * np.array(color) + (1 - ALPHA) * out[m]).astype(np.uint8)
        lower = upper
    if car_labels:
        boxes, texts = zip(*car_labels)
        out = draw_boxes_with_labels(out, boxes, texts, CAR_COLOR)
    return draw_legend(out)


def draw_legend(image):
    """Color swatches with text, top-right corner."""
    out = image.copy()
    x = out.shape[1] - 150
    for i, (_, color, text) in enumerate(RATIO_COLOR_CLASSES):
        y = 10 + 18 * i
        cv2.rectangle(out, (x, y), (x + 12, y + 12), color, -1)
        cv2.putText(out, text, (x + 18, y + 11), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    return out
