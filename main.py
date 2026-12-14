"""Whole run for one KITTI Raw drive:
stereo error at LiDAR pixels, sigma_d and b_d,
stats (printed and saved as Markdown),
final frame (saved as png),
sub-pixel noise waves plot (saved as png)
and the video with the final frame at the end."""

import argparse
import os

import cv2

from disparity_waves import draw_waves
from final_frame import draw_final_frame
from stats import BAND_WIDTH, MIN_BAND_PIXELS, drive_stats, format_stats
from stereo_error import SubpixelError, drive_errors
from video_shooting import frame_size, render_frames, write_video


def find_sync_folder(drive_folder):
    """The single *_sync folder inside drive_folder, e.g. drive9 -> drive9/2011_09_26_drive_0009_sync."""
    found = [f for f in sorted(os.listdir(drive_folder))
             if f.endswith("_sync") and os.path.isdir(os.path.join(drive_folder, f))]
    if len(found) != 1:
        raise ValueError(f"expected one *_sync folder in {drive_folder}, found {found}")
    return os.path.join(drive_folder, found[0])


def main(root_folder, output_dir="output", cache_dir="cache", fps=10, vmax=80, final_seconds=5,
         band_width=BAND_WIDTH, min_band_pixels=MIN_BAND_PIXELS):
    name = os.path.basename(root_folder.rstrip("/"))
    os.makedirs(output_dir, exist_ok=True)

    print("stereo and LiDAR depth per frame (cached), errors at LiDAR pixels")
    err = drive_errors(root_folder, cache_dir)

    sub = SubpixelError.from_delta_d(err.delta_d)
    stats = drive_stats(root_folder, err, sub, band_width, min_band_pixels)
    report = format_stats(stats)
    print(report)
    stats_path = os.path.join(output_dir, f"{name}_stats.md")
    with open(stats_path, "w") as f:
        f.write(report)
    print(f"wrote {stats_path}")

    final = draw_final_frame(stats.bands, sub, err.fB, frame_size(root_folder))
    final_path = os.path.join(output_dir, f"{name}_final.png")
    cv2.imwrite(final_path, cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    print(f"wrote {final_path}")

    waves = draw_waves(err, sub)
    waves_path = os.path.join(output_dir, f"{name}_waves.png")
    cv2.imwrite(waves_path, cv2.cvtColor(waves, cv2.COLOR_RGB2BGR))
    print(f"wrote {waves_path}")

    frames = render_frames(root_folder, sub, cache_dir, vmax)
    video_path = os.path.join(output_dir, f"{name}.mp4")
    write_video(frames + [final] * (fps * final_seconds), video_path, fps)
    print(f"wrote {video_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stereo error stats, final frame and video for one KITTI Raw drive.")
    parser.add_argument("drive_folder", help="folder with calib/, tracklet_labels.xml and one *_sync folder, "
                                             "e.g. ../kitty_data/drive1")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--vmax", type=float, default=80, help="far end of the depth color scale (m)")
    parser.add_argument("--final-seconds", type=int, default=5, help="how long the final frame is shown")
    parser.add_argument("--band-width", type=float, default=BAND_WIDTH, help="distance band of the stats and the final plot (m)")
    parser.add_argument("--min-band-pixels", type=int, default=MIN_BAND_PIXELS,
                        help="bands with fewer LiDAR pixels with stereo are left out")
    args = parser.parse_args()

    main(find_sync_folder(args.drive_folder), args.output_dir, args.cache_dir, args.fps, args.vmax, args.final_seconds,
         args.band_width, args.min_band_pixels)
