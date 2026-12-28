# Data

Not in git. Download from the course SJTU netdisk link and unzip here, keeping the folder names.

```
data/
├── 20241205160828_GNSS.txt
├── calibration.json                  # sensor -> vehicle frame (origin at rear axle)
├── 20241205_radar_pcd/               # 157 MB
│   └── 20241205160828_radar{1..8}/   # ~1355 .pcd each (~20 Hz)
├── 20241205_lidar_pcd/               # 9.3 GB
│   └── 20241205/lidar{0,1,2}/        # 677 .pcd each (10 Hz)
├── cameras/60fr_jpg/                 # front camera frames as .jpg, only for scripts.track_video
└── derived/                          # written by our scripts, safe to delete
```

The sequence starts 2024-12-05 16:08:28 Beijing time and is ~68 s long.
Problems in the data are listed in the main README, "Known data issues".

## Sensors

| Folder | Name in `calibration.json` | Folder | Name in `calibration.json` |
|--------|----------------------------|--------|----------------------------|
| radar1 | RadarFrontLeft             | radar5 | RadarFrontRight            |
| radar2 | RadarLeftFront             | radar6 | RadarRightFront            |
| radar3 | RadarLeftRear              | radar7 | RadarRightRear             |
| radar4 | RadarRearLeft              | radar8 | RadarRearRight             |
| lidar0 | LidarInnoFront             | lidar1 | LidarInnoLeft              |
| lidar2 | LidarInnoRight             |        |                            |

## Raw formats

| Data   | Time                                | Content |
|--------|-------------------------------------|---------|
| Radar  | file name, Unix time in ns          | ASCII `.pcd`, `x y z rcs doppler`, sensor frame |
| Lidar  | file name, Unix time in s           | ASCII `.pcd`, sensor frame, two returns per pulse. The first lidar2 frame is partial and not used |
| GNSS   | `TimeStamp` column, Unix time in s  | 245 rows at ~3.6 Hz, irregular: lat/lon/alt, roll/pitch/yaw, speed. 137 rows are usable (`infofuse/gnss.py`) |
| Camera | file name, Unix time in µs          | `.jpg`, converted from the `.yuv` files |

## Generated files (`derived/`)

Units are m, s and rad. `t` = seconds since the first measurement. `std_*` = standard deviation.
The start frame is the vehicle frame at the start of the drive.

| File | Script | Content |
|------|--------|---------|
| `lidar_npy/lidar{0,1,2}/*.npy` | `convert_lidar` | first returns, sensor frame: `x y z dt intensity`, `dt` = time since the first point of the frame (3 GB) |
| `radar_ego.csv` | `radar_ego` | ego-velocity per radar scan group, radar1-7: `t vx vy w speed`, fit quality `sigma n_pts n_inl std_*` |
| `lidar_odom.csv` | `lidar_odometry` | ICP per scan: motion since the previous scan `dx dy dyaw`, velocity `vx vy w` at `t_mid`, pose `x y yaw`, fit quality |
| `kf_<sensors>.csv` | `fuse_ego` | ego-motion EKF, start frame: `x y yaw v w`, `std_*`, innovation `inn1 inn2`, `nis` |
| `radar_detections.csv` | `moving_objects` | moving objects, vehicle frame: `x y`, radial speed over ground `vr` (away +), direction `ux uy`, size, `frac_radar8` = share of points from radar8 |
| `lidar_detections.csv` | `moving_objects` | moving objects, vehicle frame: `x y`, size, `share` = share of moving points in the box. `lidar_steps.csv` has the times of all scans used |
| `tracks_<sensors>.csv` | `track_objects` | tracks, start frame: `id x y vx vy`, position std `sx sy`, `confirmed`, `hit` = detection assigned, `d2` = its squared Mahalanobis distance |

Comparison tables: `tracking_compare.csv`, `radar_tracking_compare.csv` and `radar_tracks.csv` (`track_objects`),
`radar_ablation.csv` and `radar_ego_all8.csv` (`radar_ablation`, with and without radar8),
`lidar_icp_sweep.csv` (`sweep_lidar_icp`), `lidar_icp_residuals.csv` (`lidar_odometry`).
Plots and the video are in `derived/figures/`.
