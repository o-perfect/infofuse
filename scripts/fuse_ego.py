"""Ego-motion EKF (infofuse.kf) on the whole sequence, any subset of radar, lidar and GNSS.

Run: python -m scripts.fuse_ego [--no-radar] [--no-lidar] [--no-gnss] [--no-lag]
Needs derived/radar_ego.csv (scripts.radar_ego) and derived/lidar_odom.csv (scripts.lidar_odometry).
Saves derived/kf_<sensors>[_nolag].csv and derived/figures/kf_<sensors>[_nolag].png.

Runs without GNSS still get the GNSS points for comparison, and GNSS-only (which runs in the GNSS
frame) is moved into the start frame: both with the GNSS alignment of the all-sensor run.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.kf import ODOMETRY, SENSORS, fit_rigid_2d, rot, run
from infofuse.kf_inputs import load_measurements
from infofuse.lidar_icp import integrate
from infofuse.paths import DERIVED, FIGURES, LIDAR_ODOM, RADAR_EGO

ELLIPSE_EVERY = 5.0      # [s] between 2-sigma position ellipses
COLORS = {"kf": "k", "radar": "tab:blue", "lidar": "tab:orange", "gnss": "tab:green"}

use = [s for s in SENSORS if f"--no-{s}" not in sys.argv]
lags = "--no-lag" not in sys.argv
tag = "+".join(use) + ("" if lags else "_nolag")

meas = load_measurements(lags)
out = run(meas, use)
align = out.attrs if "gnss_theta" in out.attrs else run(meas, SENSORS).attrs   # GNSS -> start frame
if out.attrs["frame"] == "gnss":                       # GNSS frame -> start frame
    xy = out[["x", "y"]].to_numpy() @ rot(align["gnss_theta"]).T + align["gnss_t"]
    out["x"], out["y"], out["yaw"] = xy[:, 0], xy[:, 1], out["yaw"] + align["gnss_theta"]
    print("GNSS only: moved into the start frame with the all-sensor GNSS alignment")
out.to_csv(DERIVED / f"kf_{tag}.csv", index=False)

# === reference tracks in the start frame ===
gnss = meas[meas["sensor"] == "gnss"].copy()
gnss[["x", "y"]] = gnss[["z1", "z2"]].to_numpy() @ rot(align["gnss_theta"]).T + align["gnss_t"]
lidar = pd.read_csv(LIDAR_ODOM)
radar = pd.read_csv(RADAR_EGO).dropna(subset=["vx", "w"])
v = radar[["vx", "vy", "w"]].to_numpy()
radar_pose = integrate(0.5 * (v[1:] + v[:-1]) * np.diff(radar["t"])[:, None])

# === numbers ===
print(f"sensors: {', '.join(use)}, lags {'on' if lags else 'off'}, frame {out.attrs['frame']}")
for s, g in out.groupby("sensor"):
    nis = g["nis"].dropna()
    print(f"  {s:5s} {len(nis):5d} updates, mean NIS {nis.mean():.2f} (2 if R and Q fit), "
          f"95% {nis.quantile(0.95):.2f} (chi2: 5.99)")
if "gnss_theta" in out.attrs:
    print(f"GNSS alignment at {out.attrs['aligned_at']:.1f} s: rotation {np.rad2deg(out.attrs['gnss_theta']):+.1f} deg")
late = gnss[gnss["t"] > align["aligned_at"]]
kf_xy = np.column_stack([np.interp(late["t"], out["t"], out[c]) for c in ("x", "y")])
res = np.hypot(*(late[["x", "y"]].to_numpy() - kf_xy).T)
print(f"GNSS (after alignment) - KF position: RMSE {np.sqrt(np.mean(res**2)):.2f} m, max {res.max():.2f} m")
# shape only: GNSS rigidly fitted to this run's own track, fair also for runs without GNSS
theta, shift = fit_rigid_2d(late[["z1", "z2"]], kf_xy)
res = np.hypot(*(late[["z1", "z2"]].to_numpy() @ rot(theta).T + shift - kf_xy).T)
print(f"GNSS fitted to this track (own rigid fit, t > {late['t'].iloc[0]:.1f} s): RMSE {np.sqrt(np.mean(res**2)):.2f} m")
end = out.iloc[-1]
length = np.hypot(np.diff(out["x"]), np.diff(out["y"])).sum()
print(f"path {length:.1f} m from {out['t'].iloc[0]:.1f} s, end yaw {np.rad2deg(end['yaw']):+.1f} deg, "
      f"end ({end['x']:.2f}, {end['y']:.2f}) m +- ({2 * end['std_x']:.2f}, {2 * end['std_y']:.2f}) m (2 sigma)")

# === figure ===
fig = plt.figure(figsize=(17, 9))
ax = fig.add_subplot(1, 2, 1)
ax.plot(radar_pose[:, 0], radar_pose[:, 1], color=COLORS["radar"], lw=1, label="radar dead reckoning")
ax.plot(lidar["x"], lidar["y"], color=COLORS["lidar"], lw=1, label="lidar ICP")
ax.plot(gnss["x"], gnss["y"], ".", color=COLORS["gnss"], ms=4, label="GNSS (aligned)")
ax.plot(out["x"], out["y"], color=COLORS["kf"], lw=1.5, label=f"KF: {tag}")
angle = np.linspace(0, 2 * np.pi, 60)
for t in np.arange(out["t"].iloc[0], out["t"].iloc[-1], ELLIPSE_EVERY):
    r = out.iloc[np.searchsorted(out["t"], t)]
    vals, vecs = np.linalg.eigh([[r["std_x"]**2, r["cov_xy"]], [r["cov_xy"], r["std_y"]**2]])
    e = 2 * vecs @ (np.sqrt(np.maximum(vals, 0))[:, None] * [np.cos(angle), np.sin(angle)])
    ax.plot(r["x"] + e[0], r["y"] + e[1], color="0.5", lw=0.8)
ax.plot(0, 0, "ko", ms=5)
ax.set_aspect("equal")
ax.set_xlabel("x [m] (start frame)")
ax.set_ylabel("y [m]")
ax.set_title(f"trajectory, 2-sigma ellipses every {ELLIPSE_EVERY:.0f} s")
ax.legend(loc="best")

panels = (("v", "vx", 1, "v [m/s]"), ("w", "w", np.rad2deg(1), "w [deg/s]"), ("yaw", "yaw", np.rad2deg(1), "yaw [deg]"))
for i, (col, raw, scale, label) in enumerate(panels):
    a = fig.add_subplot(len(panels), 2, 2 * i + 2)
    for s in ODOMETRY:
        m = meas[meas["sensor"] == s]
        if col == "yaw":
            m = pd.DataFrame({"t": lidar["t_mid" if "t_mid" in lidar else "t"], raw: lidar["yaw"]}) if s == "lidar" \
                else pd.DataFrame({"t": radar["t"], raw: radar_pose[:, 2]})
        else:
            m = m.rename(columns={"z1": "vx", "z2": "w"})
        a.plot(m["t"], scale * m[raw], color=COLORS[s], lw=0.8, alpha=0.7, label=s if col != "yaw" else f"{s} dead reckoning")
    a.plot(out["t"], scale * out[col], color=COLORS["kf"], lw=1.2, label="KF")
    a.set_ylabel(label)
    a.grid(color="0.9")
    a.legend(loc="lower left", fontsize=8)
a.set_xlabel("time [s]")
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / f"kf_{tag}.png", dpi=120)
print(f"saved kf_{tag}.csv, figures/kf_{tag}.png")
