"""SGBM depth panel: colorized depth with a color legend (m), same scale 0..vmax in every frame."""
import cv2
import numpy as np

from visualization import depth_to_color, draw_panel_label

LEGEND_W, LEGEND_H = 200, 10  # color bar size (px)
LEGEND_TICKS = 5


def draw_depth_panel(depth_map, vmax, label="stereo depth (SGBM)"):
    """Colorized depth map (m) with panel label and legend; no depth (<= 0) = black."""
    out = draw_panel_label(depth_to_color(depth_map, vmax), label)
    return draw_depth_legend(out, vmax)


def draw_depth_legend(image, vmax):
    """Horizontal color bar 0..vmax m with tick labels, top-right corner, on a dark background."""
    out = image.copy()
    x = out.shape[1] - LEGEND_W - 30
    y = 10

    cv2.rectangle(out, (x - 8, y - 6), (x + LEGEND_W + 26, y + LEGEND_H + 20), (0, 0, 0), -1)
    centers = (np.arange(LEGEND_W) + 0.5) / LEGEND_W * vmax
    out[y:y + LEGEND_H, x:x + LEGEND_W] = depth_to_color(centers[None, :], vmax)

    for t in np.linspace(0, vmax, LEGEND_TICKS):
        tx = x + int(round(t / vmax * (LEGEND_W - 1)))
        cv2.line(out, (tx, y + LEGEND_H), (tx, y + LEGEND_H + 3), (255, 255, 255), 1)
        text = f"{t:g}"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 0.9, 1)
        cv2.putText(out, text, (tx - tw // 2, y + LEGEND_H + 15), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    cv2.putText(out, "m", (x + LEGEND_W + 12, y + LEGEND_H + 15), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    return out
