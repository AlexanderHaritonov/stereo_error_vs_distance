"""Final video frame: noise and bias of the stereo depth error per distance band, with the theory curves."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stats import BandStats
from stereo_error import SubpixelError

NOISE_COLOR, BIAS_COLOR = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
DPI = 100


def draw_final_frame(bands: BandStats, sub: SubpixelError, fB, size):
    """Bands plot as an RGB image; size = (width, height) px."""
    band_width = bands.band_width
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
