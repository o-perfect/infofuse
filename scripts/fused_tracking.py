"""Tracking with radar only, lidar only and radar + lidar (GNN + KF), same ego pose and settings.

Run: python -m scripts.fused_tracking [--radar-pose]
Ego pose: the fused ego-motion KF, derived/kf_radar+lidar+gnss.csv (scripts.fuse_ego), or with
--radar-pose the integrated radar velocity, derived/radar_ego.csv.
Needs derived/radar_ego.csv (step times), radar_detections.csv (scripts.radar_moving), lidar_detections.csv and
lidar_steps.csv (scripts.lidar_moving). Saves derived/tracks_<sensors>.csv,
derived/tracking_compare.csv and derived/figures/fused_tracking.png.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.paths import DATA, FIGURES
from infofuse.tracking import integrate_ego, pose_at, run

DERIVED = DATA / "derived"
LONG, SHORT = 5.0, 2.0      # [s] long tracks; confirmed tracks shorter than SHORT are probably ghosts
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

ego = pd.read_csv(DERIVED / "radar_ego.csv")
times = ego["t"].to_numpy()
if "--radar-pose" in sys.argv:
    pose = integrate_ego(ego)
else:
    # one row per measurement: keep the last one of each time
    pose = pd.read_csv(DERIVED / "kf_radar+lidar+gnss.csv")[["t", "x", "y", "yaw"]].drop_duplicates("t", keep = "last")
print("ego pose:", "radar" if "--radar-pose" in sys.argv else "KF radar + lidar + GNSS")
radar = pd.read_csv(DERIVED / "radar_detections.csv")
lidar = pd.read_csv(DERIVED / "lidar_detections.csv")
lidar_times = pd.read_csv(DERIVED / "lidar_steps.csv")["t"].to_numpy()
with_lidar = {"lidar_times": lidar_times, "lidar_det": lidar}
runs = {"radar": run(times, pose, radar),
        "lidar": run(times, pose, radar.iloc[:0], **with_lidar),
        "radar+lidar": run(times, pose, radar, **with_lidar)}

rows = []
fig, axes = plt.subplots(1, 3, figsize = (20, 7), sharex = True, sharey = True)
for ax, (name, tracks) in zip(axes, runs.items()):
    tracks.to_csv(DERIVED / f"tracks_{name}.csv", index = False, float_format = "%.4f")
    hits = tracks[tracks["confirmed"] & tracks["hit"]]
    span = hits.groupby("id")["t"].agg(["min", "max"])
    span["duration"] = span["max"] - span["min"]
    span = span.sort_values("duration", ascending = False)
    long_hits = hits[hits["id"].isin(span.index[span["duration"] >= LONG])]
    nis = {s: g["d2"].mean() for s, g in long_hits.groupby("sensor")}
    rows.append({"sensors": name, "confirmed": len(span), "long": int((span["duration"] >= LONG).sum()),
                 "short": int((span["duration"] < SHORT).sum()), "track_time_s": span["duration"].sum(),
                 "nis_radar_3dof": nis.get("radar"), "nis_lidar_2dof": nis.get("lidar")})
    print(f"{name}: longest confirmed tracks\n{span.head(10).round(1).to_string()}")
    cx, cy, _ = pose_at(pose, hits["t"])
    dist = np.hypot(hits["x"] - cx, hits["y"] - cy)
    for n, k in enumerate(span.index):
        m = hits["id"] == k
        top = n < len(COLORS)
        ax.plot(hits["t"][m], dist[m], lw = 2 if top else 1, color = COLORS[n] if top else "#999999",
                label = f"track {k} ({span.loc[k, 'duration']:.0f} s)" if top else None)
    ax.set_title(name, loc = "left")
    ax.set_xlabel("time (s)")
    ax.grid(color = "#e5e5e5", lw = 0.8)
    ax.legend(frameon = False, fontsize = 8)
axes[0].set_ylabel("distance from the car (m)")
fig.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
fig.savefig(FIGURES / "fused_tracking.png", dpi = 120)
table = pd.DataFrame(rows)
table.to_csv(DERIVED / "tracking_compare.csv", index = False, float_format = "%.3f")
print(table.round(2).to_string(index = False))
