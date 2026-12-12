"""Stereo error at every pixel that has a LiDAR return.

Per pixel:
    d_lidar = fB / z_lidar           disparity LiDAR implies (px)
    delta_d = d_stereo - d_lidar     disparity error (px)
    e_z     = z_stereo - z_lidar     depth error (m)

Whole drive, robust to outliers:
    sigma_d = MAD(delta_d) / MAD_TO_SIGMA  subpixel noise (px); equals the std for a Gaussian
    b_d     = median(delta_d)        disparity bias (px)

Theory, per pixel:
    sigma_z = z_lidar^2 / (fB) * sigma_d   expected depth noise (m)
    b_z     = -z_lidar^2 / (fB) * b_d      expected depth bias (m); minus: larger disparity = nearer
    delta_d - b_d                          bias-corrected disparity error (px)
    ratio   = -(delta_d - b_d) / sigma_d   measured error in units of expected error; > 0: stereo too far
                                           (~ (e_z - b_z) / sigma_z, without the linearization)

The left columns (u < numDisparities) are skipped: SGBM has no full disparity range there.
Pixels where SGBM gave no disparity (<= 0) are skipped too.
"""
import argparse

import numpy as np

from depth_cache import build_cache, load_cache
from stereo_2_depth import create_stereo_matcher

SKIP_COLS = create_stereo_matcher().getNumDisparities()  # 208
MAD_TO_SIGMA = 0.6745  # 75th percentile of the standard normal: MAD = 0.6745 * sigma for a Gaussian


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
        fB=fB,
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
           for k in per_frame[0] if k not in ("n_lidar", "fB")}
    out["n_lidar"] = sum(e["n_lidar"] for e in per_frame)
    out["fB"] = per_frame[0]["fB"]
    return out


def subpixel_error(delta_d):
    """(sigma_d, b_d) in px."""

    # systematic disparity offset; < 0: stereo depth too far
    b_d = float(np.median(delta_d))

    # random disparity noise around b_d (robust std)
    # scales to depth error as z^2/(fB) * sigma_d
    sigma_d = float(np.median(np.abs(delta_d - b_d))) / MAD_TO_SIGMA
    return sigma_d, b_d


def expected_sigma_z(z, fB, sigma_d):
    """Expected depth noise (m) at depth z."""
    return z ** 2 / fB * sigma_d


def expected_bias_z(z, fB, b_d):
    """Expected depth bias (m) at depth z."""
    return -z ** 2 / fB * b_d


def corrected_delta_d(delta_d, b_d):
    """Disparity error (px) per pixel, minus the bias."""
    return delta_d - b_d


def error_ratio(delta_d, sigma_d, b_d):
    """Measured error in units of expected error, per pixel."""
    return -corrected_delta_d(delta_d, b_d) / sigma_d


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

    sigma_d, b_d = subpixel_error(err["delta_d"])
    print(f"sigma_d = {sigma_d:.3f} px, b_d = {b_d:+.3f} px")
    print(f"fB = {err['fB']:.1f} px*m; expected sigma_z at 20 m / 40 m: "
          f"{expected_sigma_z(20, err['fB'], sigma_d):.2f} / {expected_sigma_z(40, err['fB'], sigma_d):.2f} m")

    q = np.percentile(corrected_delta_d(err["delta_d"], b_d), [5, 25, 50, 75, 95])
    print("bias-corrected delta_d (px) percentiles 5/25/50/75/95: " + " ".join(f"{x:+.3f}" for x in q))

    r = np.abs(error_ratio(err["delta_d"], sigma_d, b_d))
    print(f"|ratio| < 1 / 1-3 / > 3: {100 * np.mean(r < 1):.1f} / "
          f"{100 * np.mean((r >= 1) & (r <= 3)):.1f} / {100 * np.mean(r > 3):.1f} %")
