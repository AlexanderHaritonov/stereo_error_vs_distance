# Plan: stereo depth error vs distance

Follow-up to mono_vs_stereo_vs_lidar (data loading, SGBM stereo and LiDAR projection copied from there): characterize SGBM stereo depth error against LiDAR as a function of distance, compare it with the theoretical stereo error model, and explain where they differ.

Deliverables:
- a video like the one `video_shooting.py` renders, with new panels
    - drive folder passed as a parameter
    - last frame (shown for some seconds) contains the bands plot and aggregated metrics (step 6)

## Pass 1:
## 0. Compute stereo and LiDAR depth per frame; cache them (e.g. npz) so Pass 2 reuses them instead of recomputing stereo
## 1. Compute error for each pixel containing lidar distance (skip the left 208 cols)
## 2. Compute "subpixel error" sigma_d = MAD / 0.6745 and bias b_d = median(δd) for the whole drive

## Pass 2:
## 1. Compute theoretical expected error per pixel: sigma_z
## 2. Compute measured error per pixel: e = z_stereo - z_lidar, minus the expected bias z^2/(fB) * b_d
## 3. Dense heatmap panel showing ratio = (bias-corrected) e / sigma_z, i.e. measured error in units of expected error
    - equivalent, exact form in disparity: (δd - b_d) / sigma_d
    - colors by |ratio|: green < 1 (as theory predicts), yellow 1-3, red > 3 (stereo fails here)
    - Dimmed camera image as background
    - dense: fill pixels without LiDAR by 1/d^2-weighted average of the 3 nearest LiDAR returns (d = pixel distance);
      leave blank where the neighbours straddle an object edge (depths differ > 15%) and above the LiDAR's field of view (sky)
    - color legend; same color scale in every frame
    - car labels, e.g. "car 25 m: stereo +0.9 m" (stereo vs LiDAR median distance over the car's pixels);
      raw error z_stereo - z_lidar, not bias-corrected, so the bias stays visible in the video;
      cars from KITTI tracklet labels (tracklet_labels.xml, hand-labelled 3D boxes) or YOLO
## 4. depth sgbm depth panel
    - depth color legend (m); fixed range in every frame (vmax, as in video_shooting.py)
## 5. Bird's-eye view panel (top-down, live every frame)
    - LiDAR points (gray) and stereo points (colored, subsampled) projected onto the ground plane
    - far away, stereo points smear along the viewing rays: the z^2 law, visible
    - fixed axes (forward 0-80 m, fixed lateral range), so the view doesn't rescale between frames
## 6. Final frame: bands plot + aggregated metrics
    - bin all pixels of the drive by LiDAR distance (2 m bands); per band noise and bias, with the theory curves
      sigma_z = z^2/(fB) * sigma_d and bias z^2/(fB) * b_d
    - plus the headline numbers: sigma_d, b_d, expected error at 20 m and 40 m

---


