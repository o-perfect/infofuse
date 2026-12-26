"""Moving objects of the whole sequence: radar (Doppler residual + DBSCAN), then lidar (free-space check + DBSCAN).

Run: python -m scripts.moving_objects    (~3 min, almost all of it lidar)
Needs radar_ego.csv, lidar_npy, lidar_odom.csv. Saves radar_detections.csv, lidar_detections.csv,
lidar_steps.csv (every lidar scan used, times on the radar clock), figures/radar_moving.png, lidar_moving.png.
"""
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse import lidar, radar
from infofuse.geometry import sensor_to_vehicle, to_world
from infofuse.kf import LAG, lidar_time
from infofuse.paths import LIDAR_DET, LIDAR_ODOM, LIDAR_STEPS, RADAR_DET, RADAR_EGO
from infofuse.plotting import INK, PALETTE, save, style
from infofuse.sync import build_index, group_radar

VR_LIM = 4.0             # [m/s] color scale
HALF_SCAN = 0.05         # [s] file name = first point of a ~0.1 s scan
REF_TOLERANCE = 0.06     # [s] accept a reference scan this far from +-REF_DT
VOXEL = 0.1              # [m]
KEEP = 25                # lidar scans in memory


def radar_detections(idx):
    """Detections of every radar group with an ego-velocity, vehicle frame at time t."""
    ego = pd.read_csv(RADAR_EGO)
    groups = group_radar(idx)
    if len(ego) != len(groups):
        raise SystemExit("radar_ego.csv does not match the radar groups: run scripts.radar_ego --force")
    extr, tables = radar.radar_extrinsics(), []
    for group, motion in zip(groups, ego[["vx", "vy", "w"]].to_numpy()):
        if np.isnan(motion).any():
            continue
        table, _ = radar.detect(radar.load_radar_group(group, extr), motion)
        table.insert(0, "t", group["t"])
        tables.append(table)
    det = pd.concat(tables, ignore_index=True)
    print(f"{len(det)} detections in {det['t'].nunique()} of {len(groups)} radar groups, "
          f"max {det.groupby('t').size().max()} per group")
    return det


def lidar_detections(idx, odom):
    """Detections of every lidar scan with reference scans REF_DT before or after. Returns (table, step times)."""
    origins = [sensor_to_vehicle("lidar", name)[:3, 3] for name in lidar.LIDAR_NAMES]
    odom_t, poses = odom["t"].to_numpy(), odom[["x", "y", "yaw"]].to_numpy()
    groups = [g for g in lidar.group_lidar(idx) if np.abs(odom_t - g["t"]).min() < 0.02]
    t = np.array([g["t"] for g in groups])
    pose = np.array([poses[np.abs(odom_t - s).argmin()] for s in t])
    cache = OrderedDict()

    def load(k):
        """Merged cloud of scan k and its range images, one per lidar."""
        if k not in cache:
            cloud = lidar.merge_scan(groups[k])
            cache[k] = cloud, [lidar.range_image(cloud[cloud[:, lidar.LIDAR_ID] == i, :3], o)
                               for i, o in enumerate(origins)]
            if len(cache) > KEEP:
                cache.popitem(last=False)
        return cache[k]

    def clean(cloud):
        """Points an object can have: in range, above the ground, below MOVING_HEIGHT[1], one per voxel."""
        h = lidar.height(cloud, lidar.fit_ground(cloud))
        low, high = lidar.MOVING_HEIGHT
        ok = (h > low) & (h < high) & (np.hypot(cloud[:, 0], cloud[:, 1]) < lidar.MOVING_RANGE)
        return lidar.voxel_downsample(lidar.crop_ego(cloud[ok]), VOXEL)[:, :3]

    tables, steps = [], []
    for k in range(len(groups)):
        refs = [r for r in (np.abs(t - t[k] - dt).argmin() for dt in (-lidar.REF_DT, lidar.REF_DT))
                if abs(abs(t[r] - t[k]) - lidar.REF_DT) < REF_TOLERANCE]
        if not refs:
            continue
        xyz = clean(load(k)[0])
        moving = np.zeros(len(xyz), bool)
        for r in refs:
            moving |= lidar.seen_through(lidar.to_reference(xyz, pose[k], pose[r]), load(r)[1], origins)
        table, _ = lidar.detect(xyz, moving)
        steps.append(t[k] + HALF_SCAN - LAG["lidar"])
        table.insert(0, "t", steps[-1])
        tables.append(table)
        if k % 100 == 0:
            print(f"  scan {k} / {len(groups)}", flush=True)
    det = pd.concat(tables, ignore_index=True)
    print(f"{len(det)} detections in {det['t'].nunique()} of {len(steps)} scans")
    return det, steps


idx, odom = build_index(), pd.read_csv(LIDAR_ODOM)
radar_det = radar_detections(idx)
radar_det.to_csv(RADAR_DET, index=False, float_format="%.4f")
print(f"saved {RADAR_DET}")
lidar_det, steps = lidar_detections(idx, odom)
lidar_det.to_csv(LIDAR_DET, index=False, float_format="%.4f")
pd.DataFrame({"t": steps}).to_csv(LIDAR_STEPS, index=False, float_format="%.4f")
print(f"saved {LIDAR_DET}, {LIDAR_STEPS.name}")

# radar: distance over time, and the map in the start frame (lidar poses at the radar times)
fig, ax = plt.subplots(1, 2, figsize=(15, 7))
h = ax[0].scatter(radar_det["t"], np.hypot(radar_det["x"], radar_det["y"]), c=radar_det["vr"], s=8,
                  cmap="coolwarm", vmin=-VR_LIM, vmax=VR_LIM)
fig.colorbar(h, ax=ax[0], label="radial speed over ground (m/s, away +)")
ax[0].set_xlabel("time (s)")
ax[0].set_ylabel("distance from the car (m)")
ax[0].set_title("Moving objects seen by the radars", loc="left")
car = [np.interp(radar_det["t"], lidar_time(odom), odom[k]) for k in ("x", "y", "yaw")]
h = ax[1].scatter(*to_world(car, radar_det["x"], radar_det["y"]), c=radar_det["t"], s=8, cmap="viridis")
fig.colorbar(h, ax=ax[1], label="time (s)")
ax[1].plot(odom["x"], odom["y"], color=INK, lw=2, label="our car (lidar ICP)")
ax[1].set_aspect("equal")
ax[1].set_xlabel("x (m, start frame)")
ax[1].set_ylabel("y (m)")
ax[1].legend(frameon=False)
style(*ax)
fig.tight_layout()
save(fig, "radar_moving.png")

# lidar and radar: distance over time
fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(radar_det["t"], np.hypot(radar_det["x"], radar_det["y"]), s=10, color=PALETTE[3], label="radar")
ax.scatter(lidar_det["t"], np.hypot(lidar_det["x"], lidar_det["y"]), s=5, color=PALETTE[0], label="lidar")
ax.set_xlabel("time (s)")
ax.set_ylabel("distance from the car (m)")
ax.set_title("Moving objects seen by the lidars and by the radars", loc="left")
style(ax)
ax.legend(frameon=False)
fig.tight_layout()
save(fig, "lidar_moving.png")
