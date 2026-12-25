"""Moving objects from the 3 lidars, whole sequence: free-space check + DBSCAN.

Run: python -m scripts.lidar_moving
Needs derived/lidar_npy (scripts.convert_lidar) and derived/lidar_odom.csv (scripts.lidar_odometry).
Saves derived/lidar_detections.csv (one row per detection, vehicle frame),
derived/lidar_steps.csv (one row per scan used, also without detections: the tracker counts misses)
and derived/figures/lidar_moving.png, with the radar detections for comparison if available.
Times t are on the radar clock: middle of the scan - 0.14 s.
"""
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.calibration import sensor_to_vehicle
from infofuse.kf_inputs import LAG
from infofuse.lidar import LIDAR_NAMES, group_lidar
from infofuse.lidar_merge import LIDAR_ID, crop_ego, fit_ground, merge_scan, voxel_downsample
from infofuse.lidar_moving import HEIGHT, MAX_RANGE, REF_DT, detect, range_image, seen_through, to_reference
from infofuse.paths import DATA, FIGURES
from infofuse.sync import build_index

DERIVED = DATA / "derived"
HALF_SCAN = 0.05         # [s] file name = first point, a scan lasts ~0.1 s
REF_TOLERANCE = 0.06     # [s] accept a reference scan this far from +-REF_DT
VOXEL = 0.1              # [m]
KEEP = 25                # scans in memory: 2 REF_DT at 10 Hz, plus margin

origins = [sensor_to_vehicle("lidar", name)[:3, 3] for name in LIDAR_NAMES]
odom = pd.read_csv(DERIVED / "lidar_odom.csv")
odom_t, poses = odom["t"].to_numpy(), odom[["x", "y", "yaw"]].to_numpy()
groups = [g for g in group_lidar(build_index(DATA)) if np.abs(odom_t - g["t"]).min() < 0.02]
t = np.array([g["t"] for g in groups])
pose = np.array([poses[np.abs(odom_t - s).argmin()] for s in t])
cache = OrderedDict()


def load(k):
    """Merged cloud of scan k and its range images, one per lidar."""
    if k not in cache:
        cloud = merge_scan(groups[k])
        cache[k] = cloud, [range_image(cloud[cloud[:, LIDAR_ID] == i, :3], o) for i, o in enumerate(origins)]
        if len(cache) > KEEP:
            cache.popitem(last = False)
    return cache[k]


def clean(cloud):
    """Points an object can have: in range, above the ground, below HEIGHT[1], one per voxel."""
    a, b, c = fit_ground(cloud)
    height = cloud[:, 2] - cloud[:, :2] @ [a, b] - c
    ok = (height > HEIGHT[0]) & (height < HEIGHT[1]) & (np.hypot(cloud[:, 0], cloud[:, 1]) < MAX_RANGE)
    return voxel_downsample(crop_ego(cloud[ok]), VOXEL)[:, :3]


tables, steps = [], []
for k in range(len(groups)):
    refs = [r for r in (np.abs(t - t[k] - dt).argmin() for dt in (-REF_DT, REF_DT))
            if abs(abs(t[r] - t[k]) - REF_DT) < REF_TOLERANCE]
    if not refs:
        continue
    xyz = clean(load(k)[0])
    moving = np.zeros(len(xyz), bool)
    for r in refs:
        moving |= seen_through(to_reference(xyz, pose[k], pose[r]), load(r)[1], origins)
    table, _ = detect(xyz, moving)
    steps.append(t[k] + HALF_SCAN - LAG["lidar"])
    table.insert(0, "t", steps[-1])
    tables.append(table)
    if k % 100 == 0:
        print(f"  scan {k} / {len(groups)}", flush = True)
det = pd.concat(tables, ignore_index = True)
det.to_csv(DERIVED / "lidar_detections.csv", index = False, float_format = "%.4f")
pd.DataFrame({"t": steps}).to_csv(DERIVED / "lidar_steps.csv", index = False, float_format = "%.4f")
print(f"{len(det)} detections in {det['t'].nunique()} of {len(steps)} scans, saved {DERIVED / 'lidar_detections.csv'}")

# === figure ===
fig, ax = plt.subplots(figsize = (12, 6))
if (DERIVED / "radar_detections.csv").exists():
    radar = pd.read_csv(DERIVED / "radar_detections.csv")
    ax.scatter(radar["t"], np.hypot(radar["x"], radar["y"]), s = 10, color = "#f2a600", label = "radar")
ax.scatter(det["t"], np.hypot(det["x"], det["y"]), s = 5, color = "#257de0", label = "lidar")
ax.set_xlabel("time (s)")
ax.set_ylabel("distance from the car (m)")
ax.set_title("Moving objects seen by the lidars and by the radars", loc = "left")
ax.grid(color = "#e5e5e5", lw = 0.8)
ax.set_axisbelow(True)
ax.legend(frameon = False)
fig.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
fig.savefig(FIGURES / "lidar_moving.png", dpi = 120)
print(f"saved {FIGURES / 'lidar_moving.png'}")
