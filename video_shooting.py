import os
import time
from contextlib import contextmanager

import cv2

from data_loading import DataLoader
from depth_cache import available_frames
from depth_panel import draw_depth_panel
from stereo_2_depth import get_depth_and_disparity

@contextmanager
def timed(label):
    t0 = time.time()
    yield
    print(f"  {label}: {(time.time() - t0) * 1000:.0f}ms")

def _count_frames(root_folder):
    """Upper bound for the frame loop: the highest frame index present in any of image_02/image_03/velodyne_points."""
    max_index = -1
    for subdir, ext in (("image_02", ".png"), ("image_03", ".png"), ("velodyne_points", ".bin")):
        data_dir = os.path.join(root_folder, subdir, "data")
        for f in os.listdir(data_dir):
            if f.endswith(ext):
                max_index = max(max_index, int(f[:10]))
    return max_index + 1

def _build_frame(dl, frame_number, vmax):
    # Placeholder: camera image above the SGBM depth panel. The panels from PLAN.md replace this.
    left, right = dl.load_stereo_pair(frame_number)

    with timed("stereo depth"):
        stereo_depth_map, _ = get_depth_and_disparity(left, right, dl.fx, dl.baseline)

    stereo_panel = draw_depth_panel(stereo_depth_map, vmax)
    return cv2.vconcat([left, stereo_panel])

def frame_size(root_folder):
    """(width, height) of a video frame: camera image above the depth panel, as _build_frame stacks them."""
    left, _ = DataLoader(root_folder).load_stereo_pair(available_frames(root_folder)[0])
    h, w = left.shape[:2]
    return w, 2 * h

def render_frames(root_folder, vmax=80):
    """RGB video frame for every frame in root_folder."""
    dl = DataLoader(root_folder)
    frames_cnt = _count_frames(root_folder)

    frames = []
    for idx in range(frames_cnt):
        print(idx + 1, "of", frames_cnt)
        try:
            frames.append(_build_frame(dl, idx, vmax))
        except (FileNotFoundError, cv2.error):
            print(f"skipping frame {idx}: missing image or lidar file")
    return frames

def write_video(frames, output_path, fps=10):
    """RGB frames, all of the same size, into an mp4."""
    h, w = frames[0].shape[:2]
    for i, frame in enumerate(frames):
        if frame.shape[:2] != (h, w):
            raise ValueError(f"frame {i} is {frame.shape[1]}x{frame.shape[0]} px, expected {w}x{h}")

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"MP4V"), fps, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"could not open video writer for {output_path}")

    for frame in frames:
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()
