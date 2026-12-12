import argparse
import os
import time
from contextlib import contextmanager

import cv2

from data_loading import DataLoader
from depth_panel import draw_depth_panel
from final_frame import BAND_WIDTH, MIN_BAND_PIXELS, draw_final_frame, print_band_stats
from stereo_2_depth import get_depth_and_disparity
from stereo_error import drive_errors, subpixel_error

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

def make_video(root_folder, output_dir="output", fps=10, vmax=80, cache_dir="cache", final_seconds=5,
               band_width=BAND_WIDTH, min_band_pixels=MIN_BAND_PIXELS):
    """Render every frame in root_folder into output_dir/<sequence name>.mp4,
    then the final frame (bands plot) for final_seconds."""
    err = drive_errors(root_folder, cache_dir)
    sigma_d, b_d = subpixel_error(err["delta_d"])
    print(f"sigma_d = {sigma_d:.3f} px, b_d = {b_d:+.3f} px")
    print_band_stats(err, sigma_d, b_d, band_width, min_band_pixels)

    dl = DataLoader(root_folder)
    frames_cnt = _count_frames(root_folder)

    result_video = []
    for idx in range(frames_cnt):
        print(idx + 1, "of", frames_cnt)
        try:
            result_video.append(_build_frame(dl, idx, vmax))
        except (FileNotFoundError, cv2.error):
            print(f"skipping frame {idx}: missing image or lidar file")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, os.path.basename(root_folder.rstrip("/")) + ".mp4")

    h, w = result_video[0].shape[:2]
    final = draw_final_frame(err, sigma_d, b_d, (w, h), band_width, min_band_pixels)
    result_video += [final] * (fps * final_seconds)

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"MP4V"), fps, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"could not open video writer for {output_path}")

    for frame in result_video:
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()

    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the stereo error video for one KITTI Raw drive.")
    parser.add_argument("root_folder", help="KITTI Raw sync folder, e.g. ../kitty_data/drive1/2011_09_26_drive_0001_sync")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--vmax", type=float, default=80, help="far end of the depth color scale (m)")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--final-seconds", type=int, default=5, help="how long the final frame is shown")
    parser.add_argument("--band-width", type=float, default=BAND_WIDTH, help="distance band of the final plot (m)")
    parser.add_argument("--min-band-pixels", type=int, default=MIN_BAND_PIXELS,
                        help="bands with fewer LiDAR pixels are left out")
    args = parser.parse_args()

    output_path = make_video(args.root_folder, args.output_dir, args.fps, args.vmax, args.cache_dir,
                             args.final_seconds, args.band_width, args.min_band_pixels)
    print(f"wrote {output_path}")
