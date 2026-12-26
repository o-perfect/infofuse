# 4D Radar, Lidar and GNSS Fusion for Ego-Motion and Multi-Object Tracking

Course project. SJTU Minhang campus data (2024-12-05 sequence): a small sensor vehicle starting in a car park, with scooters and people moving around.

## Goal

1. Estimate the vehicle's motion by fusing 8× 4D radar, 3× lidar and GNSS in a Kalman filter. Each sensor can be turned on/off to compare results.
2. Track moving objects (scooters, people) using radar and lidar.
3. Show tracks as boxes on the camera video.

## Data

Not in git. See `data/README.md` for folder layout.

- Radar: 8 folders of `.pcd` files (`x y z rcs doppler`), filename = timestamp in ns, points in sensor frame
- Lidar: 3 folders (`lidar0/1/2`) of `.pcd` files, ~84k points/frame, per-point timestamps, Innovusion format
- GNSS: `20241205160828_GNSS.txt`
- Cameras: 8 zips (~11 GB each) of raw `.yuv`, using 1–2 front cameras only
- Calibration: `calibration.json` (all extrinsics are sensor → vehicle frame, origin at rear axle)

## Pipeline

Run from the repo root with `python -m scripts.<name>`, in this order; outputs go to `data/derived/` (see `data/README.md`):

1. `convert_lidar`: lidar `.pcd` -> `.npy`, once (~4 min)
2. `radar_ego`: radar ego-velocity
3. `lidar_odometry`: lidar ICP odometry
4. `fuse_ego`: ego-motion EKF (`--no-radar`, `--no-lidar`, `--no-gnss`, `--no-lag`)
5. `moving_objects`: radar and lidar detections (~3 min)
6. `track_objects`: multi-object tracking, sensor and settings comparisons
7. `track_video`: tracks as boxes on the camera video

## Part 1: Ego-motion (core)

- Load and time-sync radar, lidar, GNSS
- Transform all radar points to vehicle frame
- Identify lidar0/1/2 → Front/Left/Right mapping
- Convert lidar to `.npy`, drop second returns
- Merge the 3 lidars in vehicle frame
- Radar ego-velocity: RANSAC on Doppler, all radars together (radar8 left out, see known data issues)
- Lidar odometry: ICP between consecutive scans
- GNSS: convert lat/lon to local x/y, trim bad start
- Kalman filter fusing all three, each sensor switchable on/off (EKF, `scripts.fuse_ego`)
- Experiments: each sensor alone vs fused

## Part 2: Multi-object tracking

- Moving radar points = points that don't fit ego-velocity
- Moving lidar points: free-space check against the scans 1 s before and after (`infofuse.lidar`)
- Cluster moving points (DBSCAN), radar and lidar
- Track with GNN + Kalman filter, radar only
- Add lidar measurements: sequential radar/lidar update, confirmation on radar + lidar hits together (`scripts.track_objects`)

## Part 3: Camera video

- Convert the `.yuv` frames (UYVY 4:2:2, 3840×2160, name = Unix time in µs) to `.jpg` (script not in the repo)
- Draw tracks as projected 3D boxes with ID and speed (`infofuse/camera.py`, `scripts.track_video`)

The camera is used for visualisation and validation, not as a fusion input.

## Known data issues

**GNSS**
- No fix for the first ~11 s, and the position jumps by metres until ~19 s. `infofuse.gnss` drops these rows, and the ones that repeat the previous position.
- `ENU_X/Y/Z` are just lon/lat/alt, not real ENU. The altitude drifts by ~18 m and `Yaw` is ~18° off the driving direction, so the filter uses neither.

**Clocks**
- Compared with the radar, the lidar is ~0.14 s late and the GNSS ~0.36 s. The Kalman filter corrects both (`LAG` in `infofuse/kf.py`).
- The per-point timestamps of lidar2 are on a different clock. Use the file name plus `dt` instead.

**Calibration**
- radar8 is at x = 1.27 m in `calibration.json`, but the data suggest ~0.6 m. We leave it out of the ego-velocity and only use it to detect moving objects.
- The radar mounting angles are off by ~1.4°, so radar detections (and the boxes in the video) appear slightly too far left. We did not correct this.
- The three lidars do not overlap, so their alignment cannot be checked on a single scan.

**Scene and tracking**
- Someone walks ~1.5 m to the left of the vehicle for most of the drive. Lidar ICP ignores points closer than 3 m for this reason.
- Large metal objects close to the car leave a tail of ghost radar points behind them. Most are filtered out, but a few false tracks remain.
- About 13 % of the lidar detections are false, mostly edges of walls and parked cars.
- There is only one recording, so the thresholds were chosen on the same data we show the results on.
