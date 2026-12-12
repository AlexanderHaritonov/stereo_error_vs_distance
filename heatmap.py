"""Heatmap panel: ratio at every pixel, for display only.

Pixels without a LiDAR return get interpolated LiDAR depth, so their ratio is an estimate for visualization purposes.
"""
import numpy as np
from scipy.spatial import cKDTree

from stereo_error import SKIP_COLS, error_ratio

EDGE_TOL = 0.15  # blank if the nearest LiDAR depths differ by more (object edge)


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
