"""Final video frame: noise and bias of the stereo depth error per distance band, with the theory curves."""
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stereo_error import MAD_TO_SIGMA, StereoErrors, SubpixelError

BAND_WIDTH = 2.0  # m, LiDAR distance band
MIN_BAND_PIXELS = 100  # bands with fewer LiDAR pixels are left out
NOISE_COLOR, BIAS_COLOR = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
DPI = 100


@dataclass
class BandStats:
    """Per band of LiDAR distance, one entry per band kept."""
    center: np.ndarray  # m
    noise: np.ndarray   # measured noise of e_z (m)
    bias: np.ndarray    # measured bias of e_z (m)
    n: np.ndarray       # pixel count


def band_stats(err: StereoErrors, band_width=BAND_WIDTH, min_band_pixels=MIN_BAND_PIXELS) -> BandStats:
    band = (err.z_lidar // band_width).astype(int)
    order = np.argsort(band)
    band, e = band[order], err.e_z[order]
    ids, starts, counts = np.unique(band, return_index=True, return_counts=True)

    rows = []
    for i, s, n in zip(ids, starts, counts):
        if n < min_band_pixels:
            continue
        e_i = e[s:s + n]
        bias = np.median(e_i)
        noise = np.median(np.abs(e_i - bias)) / MAD_TO_SIGMA
        rows.append(((i + 0.5) * band_width, noise, bias, n))
    return BandStats(*map(np.array, zip(*rows)))


def print_band_stats(err: StereoErrors, sub: SubpixelError, band_width=BAND_WIDTH, min_band_pixels=MIN_BAND_PIXELS):
    """Measured and theory noise and bias per band (m), one line per band."""
    bands = band_stats(err, band_width, min_band_pixels)
    fB = err.fB
    print(f"{'band (m)':>11} {'pixels':>8} {'noise':>6} {'theory':>6} {'bias':>6} {'theory':>6}")
    for c, n, noise, bias in zip(bands.center, bands.n, bands.noise, bands.bias):
        lo, hi = c - band_width / 2, c + band_width / 2
        print(f"{lo:5g}-{hi:<5g} {n:8d} {noise:6.2f} {sub.expected_sigma_z(c, fB):6.2f} "
              f"{bias:+6.2f} {sub.expected_bias_z(c, fB):+6.2f}")


def draw_final_frame(err: StereoErrors, sub: SubpixelError, size, band_width=BAND_WIDTH, min_band_pixels=MIN_BAND_PIXELS):
    """Bands plot as an RGB image; size = (width, height) px."""
    bands = band_stats(err, band_width, min_band_pixels)
    fB = err.fB
    z = np.linspace(0, bands.center.max() + band_width / 2, 200)

    w, h = size
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes((0.07, 0.12, 0.86, 0.78))

    for key, color, theory, name in (
        ("noise", NOISE_COLOR, sub.expected_sigma_z(z, fB), "noise"),
        ("bias", BIAS_COLOR, sub.expected_bias_z(z, fB), "bias"),
    ):
        ax.plot(z, theory, color=color, lw=2, label=f"{name}, theory")
        ax.plot(bands.center, getattr(bands, key), "o", color=color, ms=6, mec="white", mew=1, label=f"{name}, measured")
        ax.annotate(name, (z[-1], theory[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=11)

    ax.set_xlim(0, z[-1])
    ax.set_ylim(min(0, bands.bias.min()) * 1.1, max(bands.noise.max(), sub.expected_sigma_z(z[-1], fB)) * 1.05)
    ax.set_xlabel("LiDAR distance (m)", color=TEXT_2, fontsize=11)
    ax.set_ylabel("stereo depth error (m)", color=TEXT_2, fontsize=11)
    ax.set_title(f"Stereo depth error vs distance, {band_width:g} m bands", color=TEXT, fontsize=13, loc="left")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT, fontsize=10)

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img
