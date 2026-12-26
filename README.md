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

On the side: `check_data` (sanity figures of the raw data), `radar_ablation` (radar1-8 vs radar1-7), `sweep_lidar_icp` (ICP parameters, ~40 min).
Library code is in `infofuse/`: one module per sensor (`radar`, `lidar`, `gnss`, `camera`), plus `sync` (time index), `geometry` (frames and poses), `lidar_icp`, `kf` (ego-motion EKF), `tracking`, `paths` and `plotting`.

## Part 1: Ego-motion (core)

- [ ] Load and time-sync radar, lidar, GNSS (lidar, radar done; GNSS offset open)
- [x] Transform all radar points to vehicle frame
- [x] Identify lidar0/1/2 → Front/Left/Right mapping
- [x] Convert lidar to `.npy`, drop second returns
- [x] Merge the 3 lidars in vehicle frame
- [x] Radar ego-velocity: RANSAC on Doppler, all radars together (radar8 left out, see known data issues)
- [x] Lidar odometry: ICP between consecutive scans
- [x] GNSS: convert lat/lon to local x/y, trim bad start
- [x] Kalman filter fusing all three, each sensor switchable on/off (EKF, `scripts.fuse_ego`)
- [ ] Compare motion models (constant velocity vs coordinated turn, or IMM)
- [ ] Experiments: each sensor alone vs fused, GNSS outage
- [ ] Optional: lidar deskewing using per-point timestamps

## Part 2: Multi-object tracking

- [x] Moving radar points = points that don't fit ego-velocity
- [x] Moving lidar points: free-space check against the scans 1 s before and after (`infofuse.lidar`)
- [x] Cluster moving points (DBSCAN), radar and lidar
- [x] Track with GNN + Kalman filter, radar only
- [x] Add lidar measurements: sequential radar/lidar update, confirmation on radar + lidar hits together (`scripts.track_objects`)
- [ ] IMM (constant velocity + coordinated turn) for turning scooters
- [ ] Optional: JPDA, compare with GNN

## Part 3: Camera video

- [ ] Read `.yuv` frames: UYVY 4:2:2, 3840×2160, name = Unix time in µs (converted to .jpg, script not in the repo yet)
- [ ] Project radar/lidar points onto camera frames
- [x] Draw tracks as projected 3D boxes with ID and speed (`infofuse/camera.py`, `scripts.track_video`)

The camera is used for visualisation and validation, not as a fusion input.

## Deliverables

- [ ] Video: points and ego trajectory on camera
- [x] Video: tracked objects as boxes on camera (`scripts.track_video`)
- [ ] Slides (15 min talk)
- [ ] Short report (can refer to slide numbers)
- [ ] Code + slides zipped and uploaded to Canvas

## Timeline

| Days  | Work |
|-------|------|
| 1–3   | Data loading, sync, transforms, lidar mapping, read `.yuv`, first projection on camera |
| 4–8   | Radar ego-velocity, lidar ICP, GNSS, Kalman filter |
| 9–10  | Motion model comparison, sensor on/off experiments |
| 10    | **Checkpoint:** Part 1 works? If not, skip Part 2 and polish Part 1 |
| 11–15 | Part 2: tracking |
| 15–16 | Part 3: boxes on video |
| 17–20 | Videos, slides, report. No new features. |

## Known data issues

- GNSS has no fix for the first ~11 s; position jumps 1-4.5 m and heading is unreliable until ~19.3 s (`infofuse.gnss` drops these rows)
- About 1 in 6 GNSS rows repeats the previous lat/lon exactly (position not updated); `infofuse.gnss` drops them
- GNSS `Yaw` turns counter-clockwise positive like the radar yaw rate, but is ~18° off the driving direction on the straight part (30-62 s): don't use it as heading without an offset
- GNSS `ENU_X/Y/Z` columns are just lon/lat/alt, not real ENU
- GNSS altitude drifts ~18 m, don't use z
- Radar Doppler is not ego-motion compensated. Sign: approaching static points are negative
- The car starts moving at ~3.2 s (radar), but GNSS has no fix until ~11.4 s and reports speed 0 before that
- GNSS speed seems to lag radar ego-speed by ~0.36 s (speed cross-correlation, broad peak; clearest at the stop at ~62.5 s). Applied in the KF (`infofuse.kf.LAG`, `--no-lag` turns it off), assumed to hold for the position too
- Lidar folders are numbered 0–2 but the PDF names them 1–3 - lidar0 = Front, lidar1 = Left, lidar2 = Right
- lidar2 per-point timestamps are not Unix time: use filename + time since the first point (`dt` in the `.npy`)
- Ground is at z ≈ -0.33 m in the vehicle frame; building floors ~0.5 m higher are not removed as ground
- The 3 lidar sectors do not overlap (blind gaps at about ±55°), so lidar-to-lidar alignment can't be checked from one scan
- A large metal object close to the car (the teal cart, 7-16 s) gives a tail of ghost radar points behind it, up to 50 m long, same line of sight and Doppler: `infofuse.radar` drops most of them
- Radar detections are ~1.4 deg too far left of the lidar ones and of the camera image, because of the radar mounting yaw in `calibration.json` (0.25 m at 10 m, 0.7 m at 30 m). Not corrected, on purpose: boxes on the camera video fed by the radar are shifted by that much
- The video keeps a track between two detections far apart (Kalman prediction only): `scripts.track_video` prints these stretches. Track 143 (55-57.5 s, radar only) is almost certainly false, probably a radar reflection of the scooter
- Radar detections use all 8 radars with the `calibration.json` poses as they are: the radar8 x error (0.65 m) and the mounting yaw errors (~1.5°) go into the detection covariance for tracking (`infofuse.radar.position_cov`), they are not corrected
- The person walking next to the car is a weak radar target: radial speed 0.3-0.7 m/s, detected in ~40 % of the radar groups
- Someone seems to walk next to the vehicle (about 1.5 m to the left) for most of the drive: not static, mask it for ICP
- The lidars do not see the vehicle itself: the ego box (`infofuse.lidar.EGO_BOX`) removes 0 points over all 677 scans and is only a safeguard; the blob at x ~ 0, y ~ 1.5 m is that person
- Lidar moving points (free-space check) are ~13 % false: strips of walls and parked-car edges, and bushes seen through the gaps between parked cars (4-12 m away). The tracker (`infofuse.tracking`) confirms a track after 8 radar + lidar hits in 1 s and only once it has moved 1 m, and starts no track within 3 m of a confirmed one (the cart is 2.7 m long). With radar + lidar: 13 confirmed tracks, 3 short (< 2 s), the cart is one track (6.4-28 s), the person one track (11.1-63.4 s). Two spurious tracks of ~6 s each remain: a radar ghost at 11-21 m (9.4-15.7 s, 8 hits) and one at 7-9 m (13.7-19.2 s, almost all lidar). These thresholds were chosen on this same sequence, there is no separate test drive. Lidar NIS ~0.5 instead of 2: `SIGMA_LIDAR` (0.3 m) covers the offset of seeing only the visible side, the scan-to-scan noise is smaller. `T_DELETE` 2.5 s bridges the ~2 s gaps of a scooter crossing the line of sight (vr ~ 0); 1.5 s splits it
- Lidar free-space check (`infofuse.lidar`): the range image keeps the nearest return of each cell and its neighbours, so small pose or calibration errors at the edges of static objects do not look like motion. `REF_DT` 1 s lets a person at 0.7 m/s leave its place. Clusters larger than 4 m, flatter than 0.25 m or less than 70 % moving inside their box are dropped (an object moves as a whole, a wrong strip on a parked car does not)
- `calibration.json` puts RadarRearRight (radar8) at x = 1.27 m, but the data say ~0.6 m (RearLeft is at 0.63 m). With it the radar yaw rate is ~20 % too low (total -85° vs -107° lidar ICP), so radar8 is left out of the ego-velocity (`infofuse.radar.EGO_RADARS`): radar1-7 give -115° (`scripts.radar_ablation`). Re-calibrating the radars on the data (positions and mounting yaw) could do better, not done
- Radar ego-velocity also fits vy as a check of the extrinsics: |vy| ≤ 0.10 m/s (radar1-7). radar8 is kept for moving objects (the only radar that sees well behind the car): its wrong x shifts its points by ~0.65 m but changes the Doppler residual by ≤ 0.1 m/s, below `infofuse.radar.MIN_SPEED` (0.3 m/s)
- Lidar clock seems ~0.14 s behind the radar: lidar ICP velocities, stamped at `t_mid`, line up with the radar after subtracting 0.14 s (vx and w, constant over the drive). Not from the ICP or the scan time convention (+9 ms). Applied in the KF (`infofuse.kf.LAG`, `--no-lag` turns it off)
- Lidar ICP is noisier around 29-35, 42-45 and 53 s (less geometry, lower `min_eig`)
- Lidar ICP parameters (`scripts.sweep_lidar_icp`: standing start + turn 7-14 s, error against the radar): voxel 0.2 m (0.1 m: vy error 0.023 vs 0.033 m/s at 2.5x the time; 0.5 m: 3x faster but 0.049 m/s); max range 30 m beats 60 m and is faster; min range 3 m (the person stays within ~2.1 m); curvature filter 0.01 removes the standing vx bias (-0.011 -> 0.001 m/s) and is 2-4x faster. The other ICP parameters are typical values, not tuned. The points the ICP uses are ~65 ms after the file name on average (scan ~95 ms), so `t_mid` uses that mean time
- Lidar `.pcd` files are ASCII and slow to load; use the converted `.npy`
- Camera `.yuv` has no header: resolution, pixel format and frame timestamps must be found
- Calibration (2024-10-09) is older than the data (2024-12-05), check projections visually
- 60° cameras are pinhole, 120° cameras are fisheye; intrinsics are for 3840×2160
- `calibration.json` spells it `distortion_coeffcients` (typo in the file)
- KF case study: GNSS was ~0.55 m behind the fused track along the driving direction (GNSS NIS 5.3). It was a process-noise error, not a GNSS problem: position uncertainty only grew through v and yaw, both pinned by the 20 Hz radar, so the filter kept a 3-7 cm position std and GNSS could not correct the offset left by the alignment. Radar/lidar NIS could not show it (they only see v and w). A random walk on x, y (`SIGMA_POS` 0.015 m/√s) fixes it: GNSS NIS 1.9, gap 0.15 m (numbers with radar1-8; with radar1-7 GNSS NIS 1.6). Checked first: lag right at the stop, no lever arm, GNSS/radar/lidar distances agree within 0.6 % on the straight 45-61 s
- KF: the GNSS alignment is fixed once at ~25 s against the filter's own track, so GNSS cannot remove the heading drift from before. With radar1-7 the fused yaw ends at -113°, between radar (-115°) and lidar (-107°), closer to the radar (smaller R). GNSS cannot tell which is right before ~25 s
- KF noise (`scripts.fuse_ego`, all sensors, lags on): R radar/lidar = std of the filter innovations; the std_* in radar_ego.csv and lidar_odom.csv only reflect Doppler / residual noise and are 10-50x smaller. `SIGMA_A`, `SIGMA_ALPHA` from a 0.1-0.5 x 0.05-0.3 grid so radar and lidar mean NIS are near 2 (end yaw within 0.2° over the grid); R GNSS 0.3 m = innovation std. With radar1-7: mean NIS radar 1.92, lidar 2.09, GNSS 1.64
- KF: without GNSS the covariance is about right for the radar (radar only: 2σ ±1.1 m at the end, 0.9 m RMS from GNSS; it was ±1.2 m vs 4.7 m with radar8) but still too small for the lidar (±1.7 m vs 2.5 m). GNSS placed with the all-sensor alignment, so a rough check

## Working together

A few habits to keep the repo easy for both of us:

- **Branches:** work on a branch (e.g. `feat/radar-ego-velocity`) and open a pull request into `main`. The other person gives it a quick look before merging. No need for a deep review, just a second pair of eyes.
- **Small commits:** aim for roughly 100–300 changed lines per commit. Smaller commits are easier to review and easier to undo if something breaks.
- **Commit messages:** we use [Conventional Commits](https://www.conventionalcommits.org/):
  - `feat: add RANSAC ego-velocity from radar doppler`
  - `fix: correct radar timestamp conversion to seconds`
  - `refactor: move calibration loading to utils`
  - `docs: update known data issues`
  - `chore: add .npy files to .gitignore`
- **No data in git:** data stays in `data/` (ignored). Share large files another way.
- **Keep `main` working:** if something on `main` breaks, fixing it comes first.

## Team

- Person A: radar, GNSS, Kalman filter, tracking
- Person B: lidar, cameras, videos
