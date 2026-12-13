import cv2

from bev_panel import draw_frame_bev
from car_labels import frame_car_labels, load_cars
from constants import BEV_PARAMS
from data_loading import DataLoader
from depth_cache import CachedFrame, available_frames, load_cache
from depth_panel import draw_depth_panel
from ratio_panel import dense_ratio, draw_heatmap
from stereo_error import SubpixelError, frame_errors
from tracklets import Tracklet


def _build_frame(dl: DataLoader, cars: list[Tracklet], frame, cached: CachedFrame, sub: SubpixelError, vmax):
    """Left 4/5: ratio heatmap with car labels (2/3 of the height) above the SGBM depth panel (1/3).
    Right 1/5: BEV panel, full height."""
    left, _ = dl.load_stereo_pair(frame)
    labels = frame_car_labels(cars, frame, frame_errors(cached, frame), dl, left.shape[:2])
    heatmap = draw_heatmap(left, dense_ratio(cached, sub), labels)

    h, w = left.shape[:2]
    depth = cv2.resize(cached.stereo_depth(), (w, h // 2), interpolation=cv2.INTER_NEAREST)
    main_view = cv2.vconcat([heatmap, draw_depth_panel(depth, vmax)])
    return cv2.hconcat([main_view, draw_frame_bev(cached, dl.P)])


def frame_size(root_folder):
    """(width, height) of a video frame, as _build_frame lays it out."""
    left, _ = DataLoader(root_folder).load_stereo_pair(available_frames(root_folder)[0])
    h, w = left.shape[:2]
    return w + BEV_PARAMS.W, h + h // 2


def render_frames(root_folder, sub: SubpixelError, cache_dir="cache", vmax=80):
    """RGB video frame for every cached frame of the drive."""
    dl = DataLoader(root_folder)
    cars = load_cars(root_folder)

    frames = []
    for frame, cached in load_cache(root_folder, cache_dir):
        if frame % 10 == 0:
            print("frame", frame)
        frames.append(_build_frame(dl, cars, frame, cached, sub, vmax))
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
