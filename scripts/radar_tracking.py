"""Radar-only multi-object tracking (GNN + KF) on the whole sequence, ego pose from the radar.

Run: python -m scripts.radar_tracking
Needs derived/radar_ego.csv (scripts.radar_ego) and derived/radar_detections.csv
(scripts.radar_moving). Steps through all radar groups, also those without detections.
Compares track confirmation (hits in a time window) and deletion time, saves derived/radar_tracking_compare.csv,
the tracks of the default setting (infofuse.tracking constants) in derived/radar_tracks.csv
and derived/figures/radar_tracking.png.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.paths import DATA, FIGURES
from infofuse.tracking import M_HITS, T_CONFIRM, T_DELETE, integrate_ego, pose_at, run

DERIVED = DATA / "derived"
SETTINGS = [(6, 0.5, 1.5), (6, 0.5, 2.5), (8, 1.0, 1.5), (8, 1.0, 2.5)]   # (hits, in seconds, deletion time)
LONG = 5.0          # [s] confirmed for at least this long: "long" track, used for the NIS
SHORT = 2.0         # [s] confirmed tracks shorter than this are probably ghosts
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def summary(tracks):
    """Per confirmed track: confirmation time, last hit and duration in between (not the coasting
    before deletion, so the deletion time does not lengthen every track)."""
    conf = tracks[tracks["confirmed"] & tracks["hit"]]
    span = conf.groupby("id")["t"].agg(["min", "max"])
    span["duration"] = span["max"] - span["min"]
    return span


def det_start_frame(det, pose):
    """Detection positions in the start frame."""
    px, py, yaw = pose_at(pose, det["t"])
    c, s = np.cos(yaw), np.sin(yaw)
    return px + c * det["x"] - s * det["y"], py + s * det["x"] + c * det["y"]


def compare_row(tracks, setting):
    span = summary(tracks)
    long_ids = span.index[span["duration"] >= LONG]
    nis = tracks.loc[tracks["id"].isin(long_ids) & tracks["confirmed"] & tracks["hit"], "d2"].dropna()
    return {"M": setting[0], "t_confirm_s": setting[1], "t_delete_s": setting[2],
            "tracks_started": tracks["id"].nunique(), "confirmed": len(span),
            "confirmed_long": len(long_ids), "confirmed_short": int((span["duration"] < SHORT).sum()),
            "long_median_s": span.loc[long_ids, "duration"].median(),
            "nis_long_mean": nis.mean(), "nis_long_median": nis.median(), "nis_updates": len(nis)}


ego = pd.read_csv(DERIVED / "radar_ego.csv")
det = pd.read_csv(DERIVED / "radar_detections.csv")
times, pose = ego["t"].to_numpy(), integrate_ego(ego)
print(f"{len(times)} steps, {det['t'].nunique()} with detections, {len(det)} detections")

rows, runs = [], {}
for setting in SETTINGS:
    runs[setting] = run(times, pose, det, *setting)
    rows.append(compare_row(runs[setting], setting))
table = pd.DataFrame(rows)
table.to_csv(DERIVED / "radar_tracking_compare.csv", index = False, float_format = "%.3f")
print(table.round(2).to_string(index = False))

default = (M_HITS, T_CONFIRM, T_DELETE)
tracks = runs[default] if default in runs else run(times, pose, det)
tracks.to_csv(DERIVED / "radar_tracks.csv", index = False, float_format = "%.4f")
span = summary(tracks).sort_values("duration", ascending = False)
print(f"default {M_HITS} hits in {T_CONFIRM} s, delete {T_DELETE} s; longest confirmed tracks:")
print(span.head(10).round(1).to_string())

# === figure: default setting ===
last_hit = tracks[tracks["hit"]].groupby("id")["t"].max()
conf = tracks[tracks["confirmed"] & (tracks["t"] <= tracks["id"].map(last_hit))]   # no coasting tail
cx, cy, _ = pose_at(pose, conf["t"])
dist = np.hypot(conf["x"] - cx, conf["y"] - cy)
top = list(span.index[:len(COLORS)])
fig, ax = plt.subplots(1, 2, figsize = (15, 7))
ax[0].scatter(det["t"], np.hypot(det["x"], det["y"]), s = 4, color = "#c8c8c8", label = "detections")
ax[1].scatter(*det_start_frame(det, pose), s = 4, color = "#c8c8c8")
for k in span.index:
    m = (conf["id"] == k).to_numpy()
    color, lw, label = ("#666666", 1, None)
    if k in top:
        color, lw, label = COLORS[top.index(k)], 2, f"track {k} ({span.loc[k, 'duration']:.0f} s)"
    ax[0].plot(conf["t"][m], dist[m], color = color, lw = lw, label = label)
    ax[1].plot(conf["x"][m], conf["y"][m], color = color, lw = lw)
ax[1].plot(pose["x"], pose["y"], color = "#191919", lw = 2.5, label = "our car (radar pose)")
ax[0].set_xlabel("time (s)")
ax[0].set_ylabel("distance from the car (m)")
ax[0].set_title(f"Confirmed radar tracks, {M_HITS} hits in {T_CONFIRM} s, delete after {T_DELETE} s", loc = "left")
ax[0].legend(frameon = False, fontsize = 8, loc = "upper right")
ax[1].set_aspect("equal")
ax[1].set_xlabel("x (m, start frame)")
ax[1].set_ylabel("y (m)")
ax[1].legend(frameon = False, loc = "upper left")
for a in ax:
    a.grid(color = "#e5e5e5", lw = 0.8)
    a.set_axisbelow(True)
fig.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
fig.savefig(FIGURES / "radar_tracking.png", dpi = 120)
print(f"saved {FIGURES / 'radar_tracking.png'}")
