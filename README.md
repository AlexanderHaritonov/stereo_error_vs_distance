# Stereo error vs distance

Measure how SGBM stereo depth error grows with distance, using LiDAR as ground truth, and compare it with the theoretical stereo error model.

Run on frame sequences from KITTI Raw datasets.

## Theory

Units: m (metres), px (pixels)

- f: focal length, px
- B: baseline, the distance between the two cameras, m
- d: disparity, the horizontal shift of a point between the left and right image, px
- σ_d: disparity error (standard deviation), also called sub-pixel noise, px
- σ_z: depth error (standard deviation), m
- z  : depth, m
- b_d: systematic disparity offset (bias), px
- b_z: depth bias, m

- z = fB / d
- σ_z = z² / (fB) · σ_d, grows with the square of the distance.
- b_z = −z² / (fB) · b_d

## Computation

Only pixels with a LiDAR return are used.

k = 0.6745 (`MAD_TO_SIGMA`): 75th percentile of the standard normal, so median(|x − median(x)|) = k·σ for Gaussian noise.

### Pass 1: disparity error, whole drive

- d_lidar = fB / z_lidar : the disparity that LiDAR says the pixel should have, px
- Δd = d_stereo − d_lidar: the disparity error of SGBM, px
- b̂_d = median(Δd)             : systematic disparity bias (disparity offset), px
- σ̂_d = median(|Δd − b̂_d|) / k : sub-pixel noise around b̂_d (robust standard deviation), px

Result: one b̂_d and one σ̂_d for the whole drive.

### Pass 2: depth error per 2 m band of LiDAR distance

Expected, from Pass 1, with z = LiDAR distance:

- σ_z = z² / (fB) · σ̂_d : depth noise, m
- b_z = −z² / (fB) · b̂_d : depth bias, m

Measured, with e_z = z_stereo − z_lidar:

- b̂_z = median(e_z)             : depth bias, m
- σ̂_z = median(|e_z − b̂_z|) / k : depth noise, m

## Video

For each frame, the video shows the dense heatmap of the error ratio over the left camera image, with car labels. Below it is the SGBM depth map. The video ends with a plot of σ̂_z and b̂_z per band against σ_z and b_z.

## Usage

```
python main.py ../kitty_data/drive1
```

Caches stereo and LiDAR depth per frame, prints sigma_d, b_d and the noise and bias per distance band, and writes `output/2011_09_26_drive_0001_sync_final.png` (bands plot) and `output/2011_09_26_drive_0001_sync.mp4`. Options: `--output-dir`, `--cache-dir`, `--fps`, `--vmax` (far end of the depth color scale, in metres), `--final-seconds`, `--band-width`, `--min-band-pixels`.

The drive folder must hold `calib/` (`calib_cam_to_cam.txt`, `calib_velo_to_cam.txt`), `tracklet_labels.xml` and exactly one KITTI Raw sync folder (`image_02/` left camera, `image_03/` right camera, `velodyne_points/` LiDAR). The sync folder is found automatically, e.g.:

```
kitty_data/drive1/
  calib/
  tracklet_labels.xml
  2011_09_26_drive_0001_sync/
```

## Setup

```
pip install -r requirements.txt
```

Get sync+rectified sequences, calibration files and tracklets from the [KITTI Raw Data](https://www.cvlibs.net/datasets/kitti/raw_data.php) page.

## Origin
The data loading, SGBM stereo and LiDAR projection code was copied from [mono_vs_stereo_vs_lidar](../mono_vs_stereo_vs_lidar), a mono vs stereo vs LiDAR depth comparison.

## Thanks
Built as Capstone of the [3D Ascension](https://www.thinkautonomous.ai) program by Think Autonomous.
