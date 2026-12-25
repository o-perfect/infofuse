"""Moving objects from the 8 radars, whole sequence: Doppler residual + DBSCAN.

Run: python -m scripts.radar_moving
Needs derived/radar_ego.csv (scripts.radar_ego). Saves derived/radar_detections.csv (one row
per detection, vehicle frame at time t) and derived/figures/radar_moving.png.
With derived/lidar_odom.csv (scripts.lidar_odometry) the figure also has the map in the start frame.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.moving import detect
from infofuse.paths import DATA, FIGURES
from infofuse.radar import load_radar_group, radar_extrinsics
from infofuse.sync import build_index, group_radar

DERIVED = DATA / "derived"
OUT = DERIVED / "radar_detections.csv"
LIDAR_TO_RADAR = -0.14      # [s] add to lidar times (README, known data issues)
VR_LIM = 4.0                # [m/s] color scale


def to_start_frame(det, odom):
    """Detections in the start frame, with the lidar poses at the radar times."""
    t = (odom["t_mid"].fillna(odom["t"]) if "t_mid" in odom else odom["t"]) + LIDAR_TO_RADAR
    x, y, yaw = (np.interp(det["t"], t, odom[k]) for k in ("x", "y", "yaw"))
    c, s = np.cos(yaw), np.sin(yaw)
    return x + c * det["x"] - s * det["y"], y + s * det["x"] + c * det["y"]


ego = pd.read_csv(DERIVED / "radar_ego.csv")
groups = group_radar(build_index(DATA))
if len(ego) != len(groups):
    raise SystemExit("radar_ego.csv does not match the radar groups: run scripts.radar_ego --force")
extr, tables = radar_extrinsics(), []
for group, motion in zip(groups, ego[["vx", "vy", "w"]].to_numpy()):
    if np.isnan(motion).any():
        continue
    table, _ = detect(load_radar_group(group, extr), motion)
    table.insert(0, "t", group["t"])
    tables.append(table)
det = pd.concat(tables, ignore_index = True)
det.to_csv(OUT, index = False, float_format = "%.4f")
print(f"{len(det)} detections in {det['t'].nunique()} of {len(groups)} radar groups, "
      f"max {det.groupby('t').size().max()} per group")
print(f"saved {OUT}")

# === figure ===
has_odom = (DERIVED / "lidar_odom.csv").exists()
fig, ax = plt.subplots(1, 1 + has_odom, figsize = (8 + 7 * has_odom, 7), squeeze = False)
ax = ax[0]
h = ax[0].scatter(det["t"], np.hypot(det["x"], det["y"]), c = det["vr"], s = 8,
                  cmap = "coolwarm", vmin = -VR_LIM, vmax = VR_LIM)
fig.colorbar(h, ax = ax[0], label = "radial speed over ground (m/s, away +)")
ax[0].set_xlabel("time (s)")
ax[0].set_ylabel("distance from the car (m)")
ax[0].set_title("Moving objects seen by the radars", loc = "left")
if has_odom:
    odom = pd.read_csv(DERIVED / "lidar_odom.csv")
    x, y = to_start_frame(det, odom)
    h = ax[1].scatter(x, y, c = det["t"], s = 8, cmap = "viridis")
    fig.colorbar(h, ax = ax[1], label = "time (s)")
    ax[1].plot(odom["x"], odom["y"], color = "#191919", lw = 2, label = "our car (lidar ICP)")
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("x (m, start frame)")
    ax[1].set_ylabel("y (m)")
    ax[1].legend(frameon = False)
for a in ax:
    a.grid(color = "#e5e5e5", lw = 0.8)
    a.set_axisbelow(True)
fig.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
fig.savefig(FIGURES / "radar_moving.png", dpi = 120)
print(f"saved {FIGURES / 'radar_moving.png'}")
