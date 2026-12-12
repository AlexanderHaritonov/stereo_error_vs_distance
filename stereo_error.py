"""Stereo error at every pixel that has a LiDAR return.

Per pixel:
    d_lidar = fB / z_lidar           disparity LiDAR implies (px)
    delta_d = d_stereo - d_lidar     disparity error (px)
    e_z     = z_stereo - z_lidar     depth error (m)

The left columns (u < numDisparities) are skipped: SGBM has no full disparity range there.
Pixels where SGBM gave no disparity (<= 0) are skipped too.
"""
import argparse

import numpy as np

from depth_cache import build_cache, load_cache
from stereo_2_depth import create_stereo_matcher

SKIP_COLS = create_stereo_matcher().getNumDisparities()  # 208


def frame_errors(npz):
    """Errors of one cached frame, one entry per LiDAR pixel kept."""
    v, u, z_lidar = npz["lidar_v"], npz["lidar_u"], npz["lidar_z"]
    fB = float(npz["fx"] * npz["baseline"])

    d_stereo = npz["disparity"][v, u]
    keep = (u >= SKIP_COLS) & (d_stereo > 0)
    v, u, z_lidar, d_stereo = v[keep], u[keep], z_lidar[keep], d_stereo[keep]

    d_lidar = fB / z_lidar
    z_stereo = fB / d_stereo
    return dict(
        v=v, u=u,
        z_lidar=z_lidar, z_stereo=z_stereo,
        d_lidar=d_lidar, d_stereo=d_stereo,
        delta_d=d_stereo - d_lidar,
        e_z=z_stereo - z_lidar,
        n_lidar=int((npz["lidar_u"] >= SKIP_COLS).sum()),  # LiDAR pixels right of SKIP_COLS, before the SGBM check
    )


def drive_errors(root_folder, cache_root="cache"):
    """Errors of all frames of a drive, concatenated"""
    build_cache(root_folder, cache_root)
    per_frame = []
    for frame, npz in load_cache(root_folder, cache_root):
        err = frame_errors(npz)
        err["frame"] = np.full(len(err["v"]), frame, dtype=np.int32)
        per_frame.append(err)

    out = {k: np.concatenate([e[k] for e in per_frame])
           for k in per_frame[0] if k != "n_lidar"}
    out["n_lidar"] = sum(e["n_lidar"] for e in per_frame)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stereo error at LiDAR pixels for one KITTI Raw drive.")
    parser.add_argument("root_folder", help="KITTI Raw sync folder, e.g. ../kitty_data/drive1/2011_09_26_drive_0001_sync")
    parser.add_argument("--cache-dir", default="cache")
    args = parser.parse_args()

    err = drive_errors(args.root_folder, args.cache_dir)
    n = len(err["delta_d"])
    print(f"LiDAR pixels with stereo: {n} of {err['n_lidar']} ({100 * n / err['n_lidar']:.1f}%)")
    for name, unit in (("delta_d", "px"), ("e_z", "m")):
        q = np.percentile(err[name], [5, 25, 50, 75, 95])
        print(f"{name} ({unit}) percentiles 5/25/50/75/95: " + " ".join(f"{x:+.3f}" for x in q))
