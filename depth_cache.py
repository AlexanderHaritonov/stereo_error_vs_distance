"""Compute SGBM disparity and LiDAR depth per frame once, cache them as npz.

One file per frame: cache/<drive>/<frame:010d>.npz with the fields of CachedFrame.
"""
import argparse
import os
from dataclasses import dataclass, fields

import numpy as np

from data_loading import DataLoader
from lidar_fusion import get_lidar_depth_and_maps
from stereo_2_depth import get_depth_and_disparity


@dataclass
class CachedFrame:
    """SGBM disparity and LiDAR depth of one frame.

    disparity          (H, W) float32, SGBM disparity in px (<= 0 = invalid)
    lidar_v, lidar_u   (N,) int16, pixel of each LiDAR return (nearest return kept per pixel)
    lidar_z            (N,) float32, camera-frame depth (m)
                       i.e. the sparse LiDAR depth map in COO form: pixel (lidar_v[i], lidar_u[i])
                       has depth lidar_z[i]; lidar_depth() rebuilds the dense map
    fx, baseline       float32 scalars, so depth = fx * baseline / disparity
    """
    disparity: np.ndarray
    lidar_v: np.ndarray
    lidar_u: np.ndarray
    lidar_z: np.ndarray
    fx: np.float32
    baseline: np.float32

    @property
    def fB(self):
        """fx * baseline (px*m)."""
        return float(self.fx * self.baseline)

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path) as npz:
            return cls(**{f.name: npz[f.name] for f in fields(cls)})

    def stereo_depth(self):
        """SGBM depth map (m), 0 = no disparity."""
        d = self.disparity
        z = np.zeros_like(d)
        ok = d > 0
        z[ok] = self.fB / d[ok]
        return z

    def lidar_depth(self):
        """Sparse LiDAR depth map (m), 0 = no return."""
        z = np.zeros(self.disparity.shape, dtype=np.float32)
        z[self.lidar_v, self.lidar_u] = self.lidar_z
        return z


def available_frames(root_folder):
    """Frame indices that have a left image, a right image and a LiDAR scan."""
    sets = []
    for subdir, ext in (("image_02", ".png"), ("image_03", ".png"), ("velodyne_points", ".bin")):
        data_dir = os.path.join(root_folder, subdir, "data")
        sets.append({int(f[:10]) for f in os.listdir(data_dir) if f.endswith(ext)})
    return sorted(set.intersection(*sets))


def cache_dir_for(root_folder, cache_root="cache"):
    return os.path.join(cache_root, os.path.basename(root_folder.rstrip("/")))


def compute_frame(dl: DataLoader, frame) -> CachedFrame:
    left, right = dl.load_stereo_pair(frame)
    _, disparity = get_depth_and_disparity(left, right, dl.fx, dl.baseline)

    _, _, _, _, lidar_map = get_lidar_depth_and_maps(
        dl.load_point_cloud(frame), left.shape[:2], dl.P, dl.R0, dl.V2C
    )
    v, u = np.nonzero(lidar_map)
    return CachedFrame(
        disparity=disparity.astype(np.float32),
        lidar_v=v.astype(np.int16),
        lidar_u=u.astype(np.int16),
        lidar_z=lidar_map[v, u].astype(np.float32),
        fx=np.float32(dl.fx),
        baseline=np.float32(dl.baseline),
    )

def build_cache(root_folder, cache_root="cache", force=False):
    """Fill the cache for one drive.
       Returns the cache folder."""
    dl = DataLoader(root_folder)
    out_dir = cache_dir_for(root_folder, cache_root)
    os.makedirs(out_dir, exist_ok=True)

    frames = available_frames(root_folder)
    for i, frame in enumerate(frames):
        path = os.path.join(out_dir, f"{frame:010d}.npz")
        if os.path.exists(path) and not force:
            continue
        if frame % 10 == 0:
            print(f"{i + 1} of {len(frames)}: frame {frame}")
        compute_frame(dl, frame).save(path)
    return out_dir

def load_cache(root_folder, cache_root="cache"):
    """Yield (frame, CachedFrame) for every cached frame of the drive, in order."""
    out_dir = cache_dir_for(root_folder, cache_root)
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".npz"):
            yield int(f[:10]), CachedFrame.load(os.path.join(out_dir, f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cache SGBM disparity and LiDAR depth for one KITTI Raw drive.")
    parser.add_argument("root_folder", help="KITTI Raw sync folder, e.g. ../kitty_data/drive1/2011_09_26_drive_0001_sync")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--force", action="store_true", help="recompute frames that are already cached")
    args = parser.parse_args()

    print("cached in", build_cache(args.root_folder, args.cache_dir, args.force))
