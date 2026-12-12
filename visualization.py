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

def _put_text(image, text, org, scale, color, outline=None):
    """Text starting at org = (x, y of the baseline) (in place).
    outline: color drawn around the letters, keeps the text readable over other content."""
    x, y = org
    if outline is not None:
        # the same text shifted by 1 px in all 8 directions; a thicker putText is wider in OpenCV 5, so it wouldn't line up
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
            cv2.putText(image, text, (x + dx, y + dy), cv2.FONT_HERSHEY_PLAIN, scale, outline, 1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_PLAIN, scale, color, 1)

def draw_panel_label(image, text, color=(255, 255, 255), outline=None, legend=None):
    """Small label in a panel's top-left corner.
    outline: color drawn around the letters, keeps the label readable over other content."""
    out = image.copy()
    x, y, scale = 6, 18, 0.9
    _put_text(out, text, (x, y), scale, color, outline)
    if legend is not None:
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, scale, 1)[0][0] + 12
        draw_legend(out, legend, (x, y), color, outline)
    return out

LEGEND_SCALE = 0.7  # font scale of the legends, as the BEV grid labels
LEGEND_SWATCH = 8   # side of a color square and height of a color ramp (px)

def draw_legend(image, entries, org, color=(0, 0, 0), outline=None, ramp_width=50, size=1):
    """One-line legend (in place), starting at org = (x, y of the text baseline).
    entries: (swatch, text) pairs, each drawn as the swatch followed by the text.
    swatch: an RGB color for a square, (N, 3) colors for a ramp of ramp_width px, or None for text only.
    outline: color drawn around the letters and the swatches."""
    x, y = org
    font_scale, swatch_size = LEGEND_SCALE * size, round(LEGEND_SWATCH * size)
    for swatch, text in entries:
        if swatch is not None:
            swatch = np.asarray(swatch)
            is_ramp = swatch.ndim == 2
            width = ramp_width if is_ramp else swatch_size
            # a ramp is resampled to its width; a single color fills the square
            colors = swatch[np.linspace(0, len(swatch) - 1, width).astype(int)] if is_ramp else swatch
            if outline is not None:
                cv2.rectangle(image, (x - 1, y - swatch_size - 1), (x + width, y), outline, 1)
            image[y - swatch_size:y, x:x + width] = colors
            x += width + round(3 * size)
        _put_text(image, text, (x, y), font_scale, color, outline)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, font_scale, 1)[0][0] + round(10 * size)
