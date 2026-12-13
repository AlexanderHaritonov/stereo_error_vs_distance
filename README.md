# Stereo error vs distance

Measure how SGBM stereo depth error grows with distance, using LiDAR as ground truth, and compare it with the theoretical stereo error model.

## Description
Run on frame sequences from KITTI Raw datasets.

Theory: stereo depth is z = fB / d, so a disparity error σ_d becomes a depth error σ_z = z² / (fB) · σ_d, which grows with the square of the distance.
The video compares the measured error per pixel with that prediction.

## Usage

```
python main.py ../kitty_data/drive1/2011_09_26_drive_0001_sync
```

Caches stereo and LiDAR depth per frame, prints sigma_d, b_d and the noise and bias per distance band, and writes `output/2011_09_26_drive_0001_sync_final.png` (bands plot) and `output/2011_09_26_drive_0001_sync.mp4`. Options: `--output-dir`, `--cache-dir`, `--fps`, `--vmax` (far end of the depth color scale, in metres), `--final-seconds`, `--band-width`, `--min-band-pixels`.

`root_folder` must be a KITTI Raw sync folder (`image_02/` left camera, `image_03/` right camera, `velodyne_points/` LiDAR) with a sibling `calib/` folder (`calib_cam_to_cam.txt`, `calib_velo_to_cam.txt`) one directory up, e.g.:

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
