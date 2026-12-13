"""Stats of the stereo error of one drive, and their Markdown report.

Noise and bias are robust, as in SubpixelError: bias = median, noise = MAD / MAD_TO_SIGMA.
"""
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from car_labels import frame_car_masks, load_cars
from data_loading import DataLoader
from stereo_2_depth import create_stereo_matcher
from stereo_error import MAD_TO_SIGMA, SKIP_COLS, StereoErrors, SubpixelError

BAND_WIDTH = 2.0  # m, LiDAR distance band
MIN_BAND_PIXELS = 100  # bands with fewer LiDAR pixels with stereo are left out
CAR_BAND_WIDTH = 10.0  # m, bands of cars vs background; wider, as few pixels are on cars
PERCENTILES = (5, 25, 50, 75, 95)
OUTLIER_RATIO = 3  # |ratio| above this: outlier
RELATIVE_LIMITS = (0.05, 0.10)  # noise / z, for the usable range
HEADLINE_DISTANCES = (20, 40)  # m, expected noise and bias here
MAX_DEPTH = 80.0  # m, z_stereo is capped here for the KITTI metrics, as in the KITTI eval
DELTA_1 = 1.25  # KITTI threshold accuracy: max(z_stereo / z_lidar, z_lidar / z_stereo) < DELTA_1
SGBM_PARAMS = ("MinDisparity", "NumDisparities", "BlockSize", "P1", "P2", "Disp12MaxDiff", "UniquenessRatio",
               "SpeckleWindowSize", "SpeckleRange", "PreFilterCap", "Mode")


@dataclass
class DepthMetrics:
    """Standard KITTI depth metrics of z_stereo (capped at MAX_DEPTH) vs z_lidar."""
    abs_rel: float  # mean(abs(e_z) / z_lidar)
    rmse: float     # sqrt(mean(e_z^2)), m
    delta1: float   # share with max(z_stereo / z_lidar, z_lidar / z_stereo) < DELTA_1


@dataclass
class ErrorSummary:
    """StereoErrors of the whole drive in a few numbers."""
    frames: int
    fB: float               # px*m
    n_lidar: int            # LiDAR pixels right of SKIP_COLS
    n: int                  # of them with stereo
    delta_d: np.ndarray     # percentiles (px)
    corrected_delta_d: np.ndarray  # percentiles of delta_d - b_d (px)
    e_z: np.ndarray         # percentiles (m)
    ratio_share: np.ndarray  # share of |ratio| < 1, 1-3, > 3
    metrics: DepthMetrics


@dataclass
class BandStats:
    """Per band of LiDAR distance, one entry per band kept."""
    band_width: float   # m
    center: np.ndarray  # m
    n: np.ndarray       # LiDAR pixels with stereo
    n_lidar: np.ndarray  # LiDAR pixels, before the SGBM check
    noise: np.ndarray   # measured noise of e_z (m)
    bias: np.ndarray    # measured bias of e_z (m)
    outliers: np.ndarray  # share of pixels with |ratio| > OUTLIER_RATIO
    abs_rel: np.ndarray  # KITTI metrics, see DepthMetrics
    rmse: np.ndarray
    delta1: np.ndarray

    def coverage(self):
        """Share of LiDAR pixels with stereo."""
        return self.n / self.n_lidar

    def sigma_d(self, fB):
        """Sub-pixel noise (px) the band's measured noise implies; flat if the theory holds."""
        return self.noise * fB / self.center ** 2

    def b_d(self, fB):
        """Disparity bias (px) the band's measured bias implies; flat if the theory holds."""
        return -self.bias * fB / self.center ** 2

    def noise_vs_theory(self, sub: SubpixelError, fB):
        """Measured noise / expected noise; 1 if the theory holds."""
        return self.noise / sub.expected_sigma_z(self.center, fB)

    def bias_vs_theory(self, sub: SubpixelError, fB):
        """Measured bias / expected bias; 1 if the theory holds."""
        return self.bias / sub.expected_bias_z(self.center, fB)

    def relative_noise(self):
        """Measured noise / distance."""
        return self.noise / self.center


@dataclass
class UsableRange:
    """Distance (m) where noise / z reaches limit."""
    limit: float
    theory: float    # limit * fB / sigma_d
    measured: float  # center of the first band at or over the limit; nan: not reached


@dataclass
class GroupError:
    """Sub-pixel error of a group of pixels."""
    n: int
    sub: SubpixelError


@dataclass
class CarSplit:
    """Pixels on cars (tracklet boxes) vs. the rest."""
    car: GroupError
    background: GroupError


@dataclass
class CarBands:
    """Cars vs background per band of LiDAR distance, bands with car pixels only."""
    band_width: float  # m
    center: np.ndarray  # m
    car: list[GroupError]
    background: list[GroupError]


@dataclass
class FrameErrors:
    """Sub-pixel error per frame, one entry per frame."""
    frame: np.ndarray
    n: np.ndarray
    sigma_d: np.ndarray  # px
    b_d: np.ndarray      # px


@dataclass
class RunParams:
    """What the stats depend on, besides the drive."""
    date: str
    commit: str  # git commit of this code, "+dirty" with uncommitted changes
    band_width: float
    min_band_pixels: int
    sgbm: dict[str, int]


@dataclass
class DriveStats:
    name: str
    run: RunParams
    errors: ErrorSummary
    sub: SubpixelError
    bands: BandStats
    noise_exponent: float  # p in noise ~ z^p over the bands; theory: 2
    usable_range: list[UsableRange]
    cars: CarSplit
    car_bands: CarBands
    frames: FrameErrors


def depth_metrics(z_stereo, z_lidar) -> DepthMetrics:
    z_s = np.minimum(z_stereo, MAX_DEPTH)
    e = z_s - z_lidar
    q = np.maximum(z_s / z_lidar, z_lidar / z_s)
    return DepthMetrics(float(np.mean(np.abs(e) / z_lidar)), float(np.sqrt(np.mean(e ** 2))),
                        float(np.mean(q < DELTA_1)))


def error_summary(err: StereoErrors, sub: SubpixelError) -> ErrorSummary:
    r = np.abs(sub.error_ratio(err.delta_d))
    return ErrorSummary(
        frames=len(np.unique(err.frame)),
        fB=err.fB,
        n_lidar=err.n_lidar,
        n=len(err.delta_d),
        delta_d=np.percentile(err.delta_d, PERCENTILES),
        corrected_delta_d=np.percentile(sub.corrected_delta_d(err.delta_d), PERCENTILES),
        e_z=np.percentile(err.e_z, PERCENTILES),
        ratio_share=np.array([np.mean(r < 1), np.mean((r >= 1) & (r <= OUTLIER_RATIO)), np.mean(r > OUTLIER_RATIO)]),
        metrics=depth_metrics(err.z_stereo, err.z_lidar),
    )


def band_stats(err: StereoErrors, sub: SubpixelError, band_width=BAND_WIDTH,
               min_band_pixels=MIN_BAND_PIXELS) -> BandStats:
    n_lidar = np.bincount((err.z_lidar_all // band_width).astype(int))
    band = (err.z_lidar // band_width).astype(int)
    order = np.argsort(band, kind="stable")
    band, e = band[order], err.e_z[order]
    z_s, z_l = err.z_stereo[order], err.z_lidar[order]
    r = np.abs(sub.error_ratio(err.delta_d))[order]
    ids, starts, counts = np.unique(band, return_index=True, return_counts=True)

    rows = []
    for i, s, n in zip(ids, starts, counts):
        if n < min_band_pixels:
            continue
        e_i = e[s:s + n]
        bias = np.median(e_i)
        noise = np.median(np.abs(e_i - bias)) / MAD_TO_SIGMA
        m = depth_metrics(z_s[s:s + n], z_l[s:s + n])
        rows.append(((i + 0.5) * band_width, n, n_lidar[i], noise, bias, np.mean(r[s:s + n] > OUTLIER_RATIO),
                     m.abs_rel, m.rmse, m.delta1))
    return BandStats(band_width, *map(np.array, zip(*rows)))


def noise_exponent(bands: BandStats) -> float:
    """Slope of log(noise) over log(z)."""
    return float(np.polyfit(np.log(bands.center), np.log(bands.noise), 1)[0])


def usable_range(bands: BandStats, sub: SubpixelError, fB, limits=RELATIVE_LIMITS) -> list[UsableRange]:
    rel = bands.relative_noise()
    out = []
    for limit in limits:
        over = np.flatnonzero(rel >= limit)
        measured = float(bands.center[over[0]]) if len(over) else np.nan
        out.append(UsableRange(limit, limit * fB / sub.sigma_d, measured))
    return out


def car_pixel_mask(root_folder, err: StereoErrors) -> np.ndarray:
    """True for the pixels of err on a car, see car_labels.frame_car_masks."""
    dl = DataLoader(root_folder)
    cars = load_cars(root_folder)
    frames, starts, counts = np.unique(err.frame, return_index=True, return_counts=True)
    image_shape = dl.load_stereo_pair(frames[0])[0].shape[:2]

    mask = np.zeros(len(err.frame), dtype=bool)
    for frame, s, n in zip(frames, starts, counts):
        part = slice(s, s + n)
        for _, m in frame_car_masks(cars, frame, err.u[part], err.v[part], err.z_lidar[part], dl, image_shape):
            mask[part] |= m
    return mask


def group_error(delta_d, min_pixels=1) -> GroupError:
    """nan for sigma_d and b_d with fewer than min_pixels."""
    if len(delta_d) < min_pixels:
        return GroupError(len(delta_d), SubpixelError(np.nan, np.nan))
    return GroupError(len(delta_d), SubpixelError.from_delta_d(delta_d))


def car_split(err: StereoErrors, car_mask) -> CarSplit:
    return CarSplit(group_error(err.delta_d[car_mask]), group_error(err.delta_d[~car_mask]))


def car_bands(err: StereoErrors, car_mask, band_width=CAR_BAND_WIDTH, min_pixels=MIN_BAND_PIXELS) -> CarBands:
    band = (err.z_lidar // band_width).astype(int)
    ids = np.unique(band[car_mask])
    car, background = [], []
    for i in ids:
        in_band = band == i
        car.append(group_error(err.delta_d[in_band & car_mask], min_pixels))
        background.append(group_error(err.delta_d[in_band & ~car_mask], min_pixels))
    return CarBands(band_width, (ids + 0.5) * band_width, car, background)


def frame_errors_stats(err: StereoErrors) -> FrameErrors:
    frames, starts, counts = np.unique(err.frame, return_index=True, return_counts=True)
    subs = [SubpixelError.from_delta_d(err.delta_d[s:s + n]) for s, n in zip(starts, counts)]
    return FrameErrors(frames, counts,
                       np.array([s.sigma_d for s in subs]),
                       np.array([s.b_d for s in subs]))


def git_commit():
    """Short commit of this code, "+dirty" with uncommitted changes; "unknown" outside git."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+dirty" if dirty else "")


def run_params(band_width, min_band_pixels) -> RunParams:
    matcher = create_stereo_matcher()
    return RunParams(
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        commit=git_commit(),
        band_width=band_width,
        min_band_pixels=min_band_pixels,
        sgbm={name: getattr(matcher, f"get{name}")() for name in SGBM_PARAMS},
    )


def drive_stats(root_folder, err: StereoErrors, sub: SubpixelError, band_width=BAND_WIDTH,
                min_band_pixels=MIN_BAND_PIXELS) -> DriveStats:
    bands = band_stats(err, sub, band_width, min_band_pixels)
    car_mask = car_pixel_mask(root_folder, err)
    return DriveStats(
        name=os.path.basename(root_folder.rstrip("/")),
        run=run_params(band_width, min_band_pixels),
        errors=error_summary(err, sub),
        sub=sub,
        bands=bands,
        noise_exponent=noise_exponent(bands),
        usable_range=usable_range(bands, sub, err.fB),
        cars=car_split(err, car_mask),
        car_bands=car_bands(err, car_mask, min_pixels=min_band_pixels),
        frames=frame_errors_stats(err),
    )


def _table(header, rows, left=(0,)):
    """Markdown table, columns padded so the raw text lines up; columns in left left-aligned, the rest right."""
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]

    def line(cells):
        return "| " + " | ".join(c.ljust(w) if i in left else c.rjust(w)
                                 for i, (c, w) in enumerate(zip(cells, widths))) + " |"

    sep = "| " + " | ".join(("-" * w) if i in left else ("-" * (w - 1) + ":") for i, w in enumerate(widths)) + " |"
    return "\n".join([line(header), sep] + [line(r) for r in rows])


def _numbers(values, fmt):
    return " ".join(format(x, fmt) for x in values)


def _distance(z):
    return "-" if np.isnan(z) else f"{z:.1f}"


def _value(x, fmt):
    return "-" if np.isnan(x) else format(x, fmt)


def format_stats(s: DriveStats) -> str:
    """The report as Markdown."""
    e, sub, b, fB = s.errors, s.sub, s.bands, s.errors.fB
    pct = "/".join(map(str, PERCENTILES))
    at = " / ".join(f"{z} m" for z in HEADLINE_DISTANCES)
    out = [f"# {s.name}", ""]

    out += ["## Main values", "",
            _table(["value", "", "meaning"], [
                ["sigma_d", f"{sub.sigma_d:.3f} px", "sub-pixel noise: median(abs(delta_d - b_d)) / 0.6745"],
                ["b_d", f"{sub.b_d:+.3f} px", "disparity bias: median(delta_d); < 0: stereo too far"],
                ["fB", f"{fB:.1f} px*m", "focal length * baseline"],
                [f"expected noise at {at}",
                 " / ".join(f"{sub.expected_sigma_z(z, fB):.2f}" for z in HEADLINE_DISTANCES) + " m",
                 "sigma_z = z^2 / fB * sigma_d"],
                [f"expected bias at {at}",
                 " / ".join(f"{sub.expected_bias_z(z, fB):+.2f}" for z in HEADLINE_DISTANCES) + " m",
                 "b_z = -z^2 / fB * b_d"],
                ["noise exponent p", f"{s.noise_exponent:.2f}", "fit of noise ~ z^p over the bands; theory: 2"],
            ], left=(0, 2)), ""]

    out += ["## Stereo errors", "",
            f"At LiDAR pixels right of column {SKIP_COLS}. Percentiles {pct}.", "",
            _table(["stat", "value"], [
                ["frames", f"{e.frames}"],
                ["LiDAR pixels", f"{e.n_lidar}"],
                ["with stereo", f"{e.n} ({100 * e.n / e.n_lidar:.1f}%)"],
                ["delta_d (px)", _numbers(e.delta_d, "+.3f")],
                ["delta_d - b_d (px)", _numbers(e.corrected_delta_d, "+.3f")],
                ["e_z (m)", _numbers(e.e_z, "+.3f")],
                [f"abs(ratio) < 1 / 1-{OUTLIER_RATIO} / > {OUTLIER_RATIO}",
                 " / ".join(f"{100 * x:.1f}" for x in e.ratio_share) + " %"],
                ["AbsRel", f"{e.metrics.abs_rel:.3f}"],
                ["RMSE", f"{e.metrics.rmse:.2f} m"],
                [f"delta < {DELTA_1}", f"{100 * e.metrics.delta1:.1f}%"],
            ]), "",
            f"KITTI metrics: z_stereo capped at {MAX_DEPTH:g} m. AbsRel = mean(abs(e_z) / z_lidar), "
            f"RMSE = sqrt(mean(e_z^2)), delta: share with max(z_stereo / z_lidar, z_lidar / z_stereo) < {DELTA_1}.",
            ""]

    out += ["## Usable range", "",
            "Distance where noise / z reaches the limit. Measured: first band at or over it.", "",
            _table(["noise / z", "theory (m)", "measured (m)"],
                   [[f"{100 * r.limit:g}%", _distance(r.theory), _distance(r.measured)] for r in s.usable_range]),
            ""]

    band = [f"{c - b.band_width / 2:g}-{c + b.band_width / 2:g}" for c in b.center]
    out += ["## Bands: noise and bias", "",
            f"{b.band_width:g} m bands of LiDAR distance. noise, bias in m. measured / theory: 1 if the theory holds. "
            f"sigma_d = noise * fB / z^2, b_d = -bias * fB / z^2 in px: flat if the theory holds.", "",
            _table(["band (m)", "noise", "theory", "ratio", "bias", "theory", "ratio", "sigma_d", "b_d", "noise / z"],
                   [[name, f"{noise:.2f}", f"{sub.expected_sigma_z(c, fB):.2f}", f"{nr:.2f}",
                     f"{bias:+.2f}", f"{sub.expected_bias_z(c, fB):+.2f}", f"{br:.2f}",
                     f"{sd:.3f}", f"{bd:+.3f}", f"{100 * rel:.1f}%"]
                    for name, c, noise, nr, bias, br, sd, bd, rel in zip(
                        band, b.center, b.noise, b.noise_vs_theory(sub, fB), b.bias, b.bias_vs_theory(sub, fB),
                        b.sigma_d(fB), b.b_d(fB), b.relative_noise())]),
            ""]

    out += ["## Bands: pixels and KITTI metrics", "",
            f"coverage: share of LiDAR pixels with stereo. outliers: abs(ratio) > {OUTLIER_RATIO}.", "",
            _table(["band (m)", "LiDAR px", "with stereo", "coverage", "outliers", "AbsRel", "RMSE (m)",
                    f"delta < {DELTA_1}"],
                   [[name, f"{n_l}", f"{n}", f"{100 * cov:.1f}%", f"{100 * o:.1f}%",
                     f"{ar:.3f}", f"{rmse:.2f}", f"{100 * d1:.1f}%"]
                    for name, n_l, n, cov, o, ar, rmse, d1 in zip(
                        band, b.n_lidar, b.n, b.coverage(), b.outliers, b.abs_rel, b.rmse, b.delta1)]),
            ""]

    out += ["## Cars vs background", "",
            "Car: LiDAR pixels inside a Car or Van tracklet box.", "",
            _table(["pixels", "count", "sigma_d (px)", "b_d (px)"],
                   [[name, f"{g.n}", f"{g.sub.sigma_d:.3f}", f"{g.sub.b_d:+.3f}"]
                    for name, g in (("car", s.cars.car), ("background", s.cars.background))]),
            ""]

    cb = s.car_bands
    out += ["## Cars vs background by distance", "",
            f"{cb.band_width:g} m bands of LiDAR distance, bands with car pixels only. sigma_d, b_d in px; "
            f"the same in every band if the theory holds. -: fewer than {s.run.min_band_pixels} pixels.", "",
            _table(["band (m)", "car px", "car sigma_d", "car b_d", "background px", "background sigma_d",
                    "background b_d"],
                   [[f"{c - cb.band_width / 2:g}-{c + cb.band_width / 2:g}",
                     f"{car.n}", _value(car.sub.sigma_d, ".3f"), _value(car.sub.b_d, "+.3f"),
                     f"{bg.n}", _value(bg.sub.sigma_d, ".3f"), _value(bg.sub.b_d, "+.3f")]
                    for c, car, bg in zip(cb.center, cb.car, cb.background)]),
            ""]

    f = s.frames

    def spread(values, fmt):
        lo, hi = np.argmin(values), np.argmax(values)
        return [f"{values[lo]:{fmt}} (frame {f.frame[lo]})", f"{np.median(values):{fmt}}",
                f"{values[hi]:{fmt}} (frame {f.frame[hi]})"]

    out += ["## Per frame", "",
            _table(["stat", "min", "median", "max"], [
                ["sigma_d (px)"] + spread(f.sigma_d, ".3f"),
                ["b_d (px)"] + spread(f.b_d, "+.3f"),
                ["pixels with stereo"] + spread(f.n.astype(float), ".0f"),
            ]), ""]

    r = s.run
    out += ["## Run", "",
            _table(["param", "value"], [
                ["date", r.date],
                ["commit", r.commit],
                ["band width", f"{r.band_width:g} m"],
                ["min band pixels", f"{r.min_band_pixels}"],
                ["skipped left columns", f"{SKIP_COLS}"],
                ["outlier ratio", f"{OUTLIER_RATIO}"],
            ] + [[f"SGBM {k}", f"{v}"] for k, v in r.sgbm.items()]), ""]
    return "\n".join(out)
