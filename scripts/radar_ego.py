"""Radar ego-velocity for the whole sequence, compared with GNSS.

Run: python -m scripts.radar_ego [--force]
Saves derived/radar_ego.csv (cached, --force recomputes, ~20 s) and
derived/figures/radar_ego.png. Prints the speed agreement, the clock offset
from the speed curves and the yaw-rate check.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.ego_velocity import estimate_all
from infofuse.paths import DATA, FIGURES
from infofuse.radar import radar_extrinsics
from infofuse.sync import build_index, estimate_offset, group_radar, load_gnss

OUT = DATA / "derived" / "radar_ego.csv"
YAW_OK = 20.0          # [s] GNSS heading jumps around before this (README)
SMOOTH = 0.5           # [s] window for the yaw-rate comparison
RADAR_C, GNSS_C = "#257de0", "#f47230"

idx = build_index(DATA)
if OUT.exists() and "--force" not in sys.argv:
    ego = pd.read_csv(OUT)
else:
    ego = estimate_all(group_radar(idx), radar_extrinsics())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ego.to_csv(OUT, index=False)
    print(f"saved {OUT}")

gnss = load_gnss(DATA)
gnss["t"] = (gnss["t_ns"] - idx["t_ns"].iloc[0]) / 1e9
fix = gnss[gnss["fix"]]

# === speed ===
r_at_g = np.interp(fix["t"], ego["t"], ego["speed"])
diff = fix["velocity"] - r_at_g
print(f"radar: {ego['n_inl'].sum() / ego['n_pts'].sum():.1%} inliers, |vy| max {ego['vy'].abs().max():.3f} m/s")
print(f"speed GNSS - radar (fix rows): mean {diff.mean():+.3f}, std {diff.std():.3f} m/s")

# === clock offset: adding it to radar times lines radar up with GNSS ===
offset, lags, scores = estimate_offset(fix["t"], fix["velocity"], ego["t"], ego["speed"])
print(f"offset {offset:+.2f} s (corr {scores.max():.3f}, at 0 s: {scores[np.argmin(np.abs(lags))]:.3f})")

# === yaw rate: GNSS heading derivative vs radar w, both smoothed ===
late = fix[fix["t"] > YAW_OK]
yaw = np.unwrap(np.deg2rad(late["yaw"].to_numpy()))
w_gnss = np.gradient(yaw, late["t"].to_numpy())
n = max(1, int(SMOOTH * 20))
w_radar = np.convolve(ego["w"], np.ones(n) / n, mode="same")
corr = np.corrcoef(w_gnss, np.interp(late["t"], ego["t"], w_radar))[0, 1]
m = ego["t"] > late["t"].iloc[0]
print(f"yaw rate corr (t > {YAW_OK:.0f} s) {corr:.2f}; heading change GNSS "
      f"{np.rad2deg(yaw[-1] - yaw[0]):+.1f} deg, radar {np.rad2deg(np.trapezoid(ego['w'][m], ego['t'][m])):+.1f} deg")

# === figure ===
fig, ax = plt.subplots(3, 1, figsize=(11, 9))
ax[0].plot(ego["t"], ego["speed"], color=RADAR_C, lw=1.5, label="radar Doppler (RANSAC)")
ax[0].plot(fix["t"], fix["velocity"], "o", color=GNSS_C, ms=3, label="GNSS (fix only)")
ax[0].set_ylabel("speed (m/s)")
ax[1].plot(ego["t"], np.rad2deg(w_radar), color=RADAR_C, lw=1.5, label=f"radar, {SMOOTH} s mean")
ax[1].plot(late["t"], np.rad2deg(w_gnss), "o", color=GNSS_C, ms=3, label=f"GNSS heading rate, t > {YAW_OK:.0f} s")
ax[1].set_ylabel("yaw rate (deg/s, left +)")
ax[2].plot(lags, scores, color=RADAR_C, lw=1.5)
ax[2].axvline(offset, color="#888888", lw=1, ls="--")
ax[2].set_xlabel("lag added to radar time (s)")
ax[2].set_ylabel("speed correlation")
for a in ax[:2]:
    a.set_xlabel("time (s)")
    a.legend(frameon=False, loc="lower right")
for a in ax:
    a.grid(color="#e5e5e5", lw=0.8)
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "radar_ego.png", dpi=120)
print(f"saved {FIGURES / 'radar_ego.png'}")
