"""Sub-pixel noise vs distance in fine bins of LiDAR disparity.

The noise is not flat as the theory says: it has waves with peaks near whole-pixel disparities.
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_frame import DPI, GRID, NOISE_COLOR, TEXT, TEXT_2
from stats import MIN_BAND_PIXELS
from stereo_error import StereoErrors, SubpixelError

DISPARITY_BIN = 0.1  # px, bin of LiDAR disparity
Z_RANGE = (25.0, 80.0)  # m, LiDAR distance shown
SIZE = (1200, 675)  # px


def disparity_bins(err: StereoErrors, bin_width=DISPARITY_BIN, z_range=Z_RANGE,
                   min_pixels=MIN_BAND_PIXELS) -> tuple[np.ndarray, np.ndarray]:
    """Bin center of LiDAR disparity (px) and sigma_d (px) per bin, for bins within z_range."""
    d_min, d_max = err.fB / z_range[1], err.fB / z_range[0]
    keep = (err.d_lidar >= d_min) & (err.d_lidar < d_max)
    b = np.floor(err.d_lidar[keep] / bin_width).astype(int)
    order = np.argsort(b, kind="stable")
    b, delta_d = b[order], err.delta_d[keep][order]
    ids, starts, counts = np.unique(b, return_index=True, return_counts=True)

    center, sigma_d = [], []
    for i, s, n in zip(ids, starts, counts):
        if n < min_pixels:
            continue
        center.append((i + 0.5) * bin_width)
        sigma_d.append(SubpixelError.from_delta_d(delta_d[s:s + n]).sigma_d)
    return np.array(center), np.array(sigma_d)


def draw_waves(err: StereoErrors, sub: SubpixelError, size=SIZE):
    """Waves plot as an RGB image; size = (width, height) px."""
    d, sigma_d = disparity_bins(err)
    z = err.fB / d

    w, h = size
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes((0.08, 0.12, 0.88, 0.72))

    for n in range(math.ceil(d.min()), math.floor(d.max()) + 1):
        z_n = err.fB / n
        ax.axvline(z_n, color=TEXT_2, lw=1, ls=":", alpha=0.6)
        ax.annotate(f"{n} px", (z_n, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", color=TEXT_2, fontsize=9)
    ax.axhline(sub.sigma_d, color=TEXT_2, lw=1.5, ls="--",
               label=f"whole drive: {sub.sigma_d:.2f} px (theory: flat)")
    ax.plot(z, sigma_d, "-o", color=NOISE_COLOR, lw=1.5, ms=3.5,
            label=f"measured, {DISPARITY_BIN:g} px bins of LiDAR disparity")

    ax.set_xlim(*Z_RANGE)
    ax.set_ylim(0, sigma_d.max() * 1.1)
    ax.set_xlabel("LiDAR distance (m); dotted: whole-pixel LiDAR disparity", color=TEXT_2, fontsize=11)
    ax.set_ylabel("sub-pixel noise sigma_d (px)", color=TEXT_2, fontsize=11)
    ax.set_title("Stereo noise comes in waves: peaks near whole-pixel disparities",
                 color=TEXT, fontsize=13, loc="left", pad=24)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.legend(loc="lower left", frameon=False, labelcolor=TEXT, fontsize=10)

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img
