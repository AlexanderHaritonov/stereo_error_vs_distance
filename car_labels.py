"""Car labels for the ratio panel: stereo vs LiDAR median depth over each car's LiDAR pixels.

Cars come from the drive's tracklet_labels.xml (hand-labelled 3D boxes).
The error is raw z_stereo - z_lidar, not bias-corrected, so the bias stays visible.
"""
import os
from dataclasses import dataclass

import numpy as np

from data_loading import DataLoader
from lidar_fusion import project_velo_to_image
from stereo_error import StereoErrors
from tracklets import Pose, Tracklet, parse_tracklets

CAR_TYPES = ("Car", "Van")
MIN_PIXELS = 20  # LiDAR pixels with stereo needed for a label
DEPTH_MARGIN = 0.5  # m around the box's depth range; LiDAR pixels outside it are background


@dataclass
class CarLabel:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 (px)
    text: str


def load_cars(root_folder) -> list[Tracklet]:
    """Car tracklets of the drive; tracklet_labels.xml is next to the sync folder."""
    path = os.path.join(os.path.dirname(root_folder.rstrip("/")), "tracklet_labels.xml")
    return [t for t in parse_tracklets(path) if t.objectType in CAR_TYPES]


def box_corners(t: Tracklet, pose: Pose):
    """The 8 box corners (8, 3), Velodyne frame."""
    x = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * t.l / 2
    y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * t.w / 2
    z = np.array([0, 0, 0, 0, 1, 1, 1, 1]) * t.h
    c, s = np.cos(pose.rz), np.sin(pose.rz)
    return np.c_[c * x - s * y + pose.tx, s * x + c * y + pose.ty, z + pose.tz]


def frame_car_masks(cars: list[Tracklet], frame, u, v, z_lidar, dl: DataLoader, image_shape):
    """Box (x1, y1, x2, y2) and pixel mask of each car in the frame with at least MIN_PIXELS LiDAR pixels;
    u, v, z_lidar: the frame's LiDAR pixels with stereo (N,), the masks are (N,)."""
    H, W = image_shape
    found = []
    for t in cars:
        i = frame - t.first_frame
        if not 0 <= i < len(t.poses) or t.poses[i].occlusion == 2:
            continue
        uvz = project_velo_to_image(box_corners(t, t.poses[i]), dl.P, dl.R0, dl.V2C)
        if (uvz[:, 2] <= 0).any():
            continue
        x1, y1 = np.maximum(np.floor(uvz[:, :2].min(0)).astype(int), 0)
        x2, y2 = np.minimum(np.ceil(uvz[:, :2].max(0)).astype(int), (W - 1, H - 1))
        z_lo, z_hi = uvz[:, 2].min() - DEPTH_MARGIN, uvz[:, 2].max() + DEPTH_MARGIN

        m = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2) & (z_lidar >= z_lo) & (z_lidar <= z_hi)
        if m.sum() >= MIN_PIXELS:
            found.append(((x1, y1, x2, y2), m))
    return found


def frame_car_labels(cars: list[Tracklet], frame, err: StereoErrors, dl: DataLoader, image_shape) -> list[CarLabel]:
    """Labels of the cars in the frame, nearest first; err from frame_errors()."""
    labels = []
    for box, m in frame_car_masks(cars, frame, err.u, err.v, err.z_lidar, dl, image_shape):
        z_l, z_s = np.median(err.z_lidar[m]), np.median(err.z_stereo[m])
        # + 0: -0.0 -> +0.0
        labels.append((z_l, CarLabel(box, f"{round(z_s - z_l, 1) + 0:+.1f} m")))
    return [label for _, label in sorted(labels, key=lambda x: x[0])]
