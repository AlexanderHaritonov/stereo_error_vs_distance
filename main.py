"""Whole run for one KITTI Raw drive:
stereo error at LiDAR pixels, sigma_d and b_d,
band stats, 
final frame (saved as png)
and the video with the final frame at the end."""

import argparse
import os

import cv2

from final_frame import BAND_WIDTH, MIN_BAND_PIXELS, draw_final_frame, print_band_stats
from stereo_error import drive_errors, subpixel_error
from video_shooting import frame_size, render_frames, write_video


def main(root_folder, output_dir="output", cache_dir="cache", fps=10, vmax=80, final_seconds=5,
         band_width=BAND_WIDTH, min_band_pixels=MIN_BAND_PIXELS):
    name = os.path.basename(root_folder.rstrip("/"))
    os.makedirs(output_dir, exist_ok=True)

    print("stereo and LiDAR depth per frame (cached), errors at LiDAR pixels")
    err = drive_errors(root_folder, cache_dir)

    sigma_d, b_d = subpixel_error(err["delta_d"])
    print(f"sigma_d = {sigma_d:.3f} px, b_d = {b_d:+.3f} px")

    print_band_stats(err, sigma_d, b_d, band_width, min_band_pixels)

    final = draw_final_frame(err, sigma_d, b_d, frame_size(root_folder), band_width, min_band_pixels)
    final_path = os.path.join(output_dir, f"{name}_final.png")
    cv2.imwrite(final_path, cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    print(f"wrote {final_path}")

    frames = render_frames(root_folder, vmax)
    video_path = os.path.join(output_dir, f"{name}.mp4")
    write_video(frames + [final] * (fps * final_seconds), video_path, fps)
    print(f"wrote {video_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stereo error stats, final frame and video for one KITTI Raw drive.")
    parser.add_argument("root_folder", help="KITTI Raw sync folder, e.g. ../kitty_data/drive1/2011_09_26_drive_0001_sync")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--vmax", type=float, default=80, help="far end of the depth color scale (m)")
    parser.add_argument("--final-seconds", type=int, default=5, help="how long the final frame is shown")
    parser.add_argument("--band-width", type=float, default=BAND_WIDTH, help="distance band of the final plot (m)")
    parser.add_argument("--min-band-pixels", type=int, default=MIN_BAND_PIXELS,
                        help="bands with fewer LiDAR pixels are left out")
    args = parser.parse_args()

    main(args.root_folder, args.output_dir, args.cache_dir, args.fps, args.vmax, args.final_seconds,
         args.band_width, args.min_band_pixels)
