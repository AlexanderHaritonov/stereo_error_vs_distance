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
from dataclasses import dataclass

import numpy as np

from depth_cache import CachedFrame, build_cache, load_cache
from stereo_2_depth import create_stereo_matcher

SKIP_COLS = create_stereo_matcher().getNumDisparities()  # 208
MAD_TO_SIGMA = 0.6745  # 75th percentile of the standard normal: MAD = 0.6745 * sigma for a Gaussian


@dataclass
class StereoErrors:
    """Errors at the LiDAR pixels kept, one entry per pixel (N,); see the module docstring.

    v, u               pixel
    z_lidar, z_stereo  depth (m)
    d_lidar, d_stereo  disparity (px)
    delta_d            disparity error (px)
    e_z                depth error (m)
    frame              frame index, sorted
    z_lidar_all        LiDAR depth (m) of all LiDAR pixels right of SKIP_COLS, before the SGBM check (M,)
    fB                 fx * baseline (px*m)
    """
    v: np.ndarray
    u: np.ndarray
    z_lidar: np.ndarray
    z_stereo: np.ndarray
    d_lidar: np.ndarray
    d_stereo: np.ndarray
    delta_d: np.ndarray
    e_z: np.ndarray
    frame: np.ndarray
    z_lidar_all: np.ndarray
    fB: float

    @property
    def n_lidar(self):
        """LiDAR pixels right of SKIP_COLS, before the SGBM check."""
        return len(self.z_lidar_all)

    @classmethod
    def concatenate(cls, parts: list["StereoErrors"]) -> "StereoErrors":
        """Errors of several frames as one; fB from the first."""
        arrays = ("v", "u", "z_lidar", "z_stereo", "d_lidar", "d_stereo", "delta_d", "e_z", "frame", "z_lidar_all")
        return cls(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in arrays},
                   fB=parts[0].fB)


@dataclass(frozen=True)
class SubpixelError:
    """Disparity error of the whole drive (px)."""
    sigma_d: float  # random disparity noise around b_d (robust std)
    b_d: float      # systematic disparity offset; < 0: stereo depth too far

    @classmethod
    def from_delta_d(cls, delta_d: np.ndarray) -> "SubpixelError":
        b_d = float(np.median(delta_d))
        sigma_d = float(np.median(np.abs(delta_d - b_d))) / MAD_TO_SIGMA
        return cls(sigma_d, b_d)

    def expected_sigma_z(self, z, fB):
        """Expected depth noise (m) at depth z."""
        return z ** 2 / fB * self.sigma_d

    def expected_bias_z(self, z, fB):
        """Expected depth bias (m) at depth z."""
        return -z ** 2 / fB * self.b_d

    def corrected_delta_d(self, delta_d):
        """Disparity error (px) per pixel, minus the bias."""
        return delta_d - self.b_d

    def error_ratio(self, delta_d):
        """Measured error in units of expected error, per pixel."""
        return -self.corrected_delta_d(delta_d) / self.sigma_d


def frame_errors(cached: CachedFrame, frame: int) -> StereoErrors:
    """Errors of one frame, one entry per LiDAR pixel kept."""
    v, u, z_lidar = cached.lidar_v, cached.lidar_u, cached.lidar_z
    fB = cached.fB

    d_stereo = cached.disparity[v, u]
    keep = (u >= SKIP_COLS) & (d_stereo > 0)
    v, u, z_lidar, d_stereo = v[keep], u[keep], z_lidar[keep], d_stereo[keep]

    d_lidar = fB / z_lidar
    z_stereo = fB / d_stereo
    return StereoErrors(
        v=v, u=u,
        z_lidar=z_lidar, z_stereo=z_stereo,
        d_lidar=d_lidar, d_stereo=d_stereo,
        delta_d=d_stereo - d_lidar,
        e_z=z_stereo - z_lidar,
        frame=np.full(len(v), frame, dtype=np.int32),
        z_lidar_all=cached.lidar_z[cached.lidar_u >= SKIP_COLS],
        fB=fB,
    )


def drive_errors(root_folder, cache_root="cache") -> StereoErrors:
    """Errors of all frames of a drive, concatenated"""
    build_cache(root_folder, cache_root)
    return StereoErrors.concatenate([frame_errors(cached, frame)
                                     for frame, cached in load_cache(root_folder, cache_root)])

