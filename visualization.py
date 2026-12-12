import cv2
import numpy as np
from matplotlib import colormaps

# HSV lookup table, violet (index 0) to red (index 255);
# hsv cut off at HSV_CUT, before it wraps back to red, so near and far never share a color
HSV_CUT = 0.75
_HSV_LUT = (colormaps["hsv"](np.linspace(HSV_CUT, 0, 256))[:, :3] * 255).astype(np.uint8)

def depth_to_color(depth_map, vmax):
    """Colorize a dense depth map:
    near = high index (red end), far = low index (violet end),
    normalized by vmax and vectorized over the whole map."""
    normalized = np.clip(depth_map, 0, vmax) / vmax
    idx = ((1.0 - normalized) * 255).astype(np.uint8)
    color = _HSV_LUT[idx].copy()
    color[depth_map <= 0] = 0  # invalid (no depth) -> blank
    return color

def overlay_points_on_image(image, pts_2d, depths, vmax):
    """Draw a filled circle at each 2D point, colored by depth."""
    out = image.copy()
    normalized = np.clip(depths, 0, vmax) / vmax
    idx = ((1.0 - normalized) * 255).astype(np.uint8)
    colors = _HSV_LUT[idx]
    for (x, y), color in zip(pts_2d, colors):
        cv2.circle(out, (int(np.round(x)), int(np.round(y))), 2,
                   color=tuple(int(c) for c in color), thickness=-1)
    return out

LABEL_FONT_SCALE = 0.9
LABEL_OFFSET_STEP = 12  # px nudge tried once before skipping an overlapping label

def draw_boxes_with_labels(image, boxes, texts, color=(255, 40, 30)):
    """Rectangle + label above it, for each box; labels on a dark background, over all boxes.
    If a label collides with an already-drawn label, nudge it up by LABEL_OFFSET_STEP once;
    if it still collides, skip it. Earlier labels win."""
    out = image.copy()
    drawn_rects = []

    def text_rect(x, y, text):
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, LABEL_FONT_SCALE, 1)
        return (x, y - th - baseline, x + tw, y + baseline)

    def overlaps(a, b):
        return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]

    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    for (x1, y1, _, _), text in zip(boxes, texts):
        y = y1 - 4
        rect = text_rect(x1, y, text)
        if any(overlaps(rect, r) for r in drawn_rects):
            y -= LABEL_OFFSET_STEP
            rect = text_rect(x1, y, text)
            if any(overlaps(rect, r) for r in drawn_rects):
                continue  # still colliding -- skip this label

        cv2.rectangle(out, rect[:2], rect[2:], (0, 0, 0), -1)
        cv2.putText(out, text, (x1, y), cv2.FONT_HERSHEY_PLAIN, LABEL_FONT_SCALE, color, 1)
        drawn_rects.append(rect)

    return out

def draw_panel_label(image, text, color=(255, 255, 255)):
    """Small label in a panel's top-left corner."""
    out = image.copy()
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_PLAIN, 0.9, color, 1)
    return out
