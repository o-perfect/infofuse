"""Lidar odometry (ICP) for the whole sequence, compared with the radar ego-velocity.

Run: python -m scripts.lidar_odometry [--force]    (needs derived/radar_ego.csv, see scripts.radar_ego)
Saves derived/lidar_odom.csv (cached, --force recomputes) and the figures
derived/figures/lidar_icp_traj.png and lidar_icp_vs_radar.png.
"""
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.lidar import group_lidar
from infofuse.lidar_icp import icp, integrate, load_scan, move, scan_time, velocities
from infofuse.paths import DATA, FIGURES
from sync import build_index, estimate_offset

OUT = DATA / "derived" / "lidar_odom.csv"
RESIDUALS = DATA / "derived" / "lidar_icp_residuals.csv"
RADAR = DATA / "derived" / "radar_ego.csv"
FIRST_SCAN = 1           # the first lidar2 frame is partial
MAP_STEP = 10            # one scan out of this many in the map
MAP_HEIGHT = (0.0, 2.0)  # [m] z slice shown in the map
TURN = (7, 20)           # [s] for the residuals per lidar
LOW_EIG, HIGH_RMSE = 0.5, 1.5    # flag scans: min_eig below / rmse above this many medians
OFFSET_WINDOW = 15.0     # [s] windows for the lidar - radar time offset
LIDAR_C, RADAR_C = "tab:orange", "tab:blue"


def run(groups):
    """ICP over all scans. Returns the odometry table and the mean residuals per lidar.

    t = scan time from build_index (file name of lidar0), t_mid = middle of the two scan times
    the motion is measured between (scan_time), i.e. the time the velocities refer to.
    """
    t = np.array([g["t"] for g in groups])
    fits, residuals = [], []
    previous, guess = load_scan(groups[0]), np.zeros(3)
    t_scan = [scan_time(previous, groups[0])]
    for k in range(1, len(groups)):
        scan = load_scan(groups[k])
        t_scan.append(scan_time(scan, groups[k]))
        fit = icp(scan, previous, guess)
        for i in range(3):
            r = fit["residual"][fit["lidar_id"] == i]
            residuals.append({"t": t[k], "lidar": i, "mean": r.mean(), "rms": np.sqrt(np.mean(r**2)), "n": len(r)})
        previous, guess = scan, fit["motion"]    # constant velocity guess
        fits.append(fit)
        if k % 100 == 0:
            print(f"  scan {k} / {len(groups) - 1}", flush = True)
    steps = np.array([f["motion"] for f in fits])
    t_scan = np.array(t_scan)
    std = np.array([np.sqrt(np.diag(f["cov"])) for f in fits]) / np.diff(t_scan)[:, None]
    # first row = start pose, no motion measured yet
    values = np.hstack([steps, velocities(steps, t_scan), [[f[c] for c in ("rmse", "n_corr", "inlier_ratio")] for f in fits],
                        std, [[f["min_eig"]] for f in fits]])
    values = np.vstack([np.full(values.shape[1], np.nan), values])
    names = "dx dy dyaw vx vy w rmse n_corr inlier_ratio std_vx std_vy std_w min_eig".split()
    odom = pd.DataFrame(values, columns = names)
    odom.insert(0, "t", t)
    odom.insert(1, "t_mid", np.append(np.nan, 0.5 * (t_scan[1:] + t_scan[:-1])))
    odom[["x", "y", "yaw"]] = integrate(steps)
    order = "t t_mid dx dy dyaw vx vy w x y yaw rmse n_corr inlier_ratio std_vx std_vy std_w min_eig".split()
    return odom[order], pd.DataFrame(residuals)


groups = group_lidar(build_index(DATA))[FIRST_SCAN:]
if OUT.exists() and "--force" not in sys.argv:
    print(f"using {OUT}, --force recomputes it")
else:
    start = time.perf_counter()
    odom, residuals = run(groups)
    print(f"time per scan: {(time.perf_counter() - start) / len(groups):.2f} s")
    odom.to_csv(OUT, index = False)
    residuals.to_csv(RESIDUALS, index = False)
odom, residuals, radar = pd.read_csv(OUT), pd.read_csv(RESIDUALS), pd.read_csv(RADAR)

# === radar dead reckoning over the same time span ===
radar = radar[(radar["t"] >= odom["t"].iloc[0]) & (radar["t"] <= odom["t"].iloc[-1])]
v = radar[["vx", "vy", "w"]].to_numpy()
radar_pose = integrate(0.5 * (v[1:] + v[:-1]) * np.diff(radar["t"])[:, None])

# === time offset to the radar, on t_mid ===
moving = odom.dropna(subset = ["vx"])
print(f"t_mid - t: median {1e3 * np.median(moving['t_mid'] - moving['t']):+.1f} ms")
for c in ("vx", "w"):
    found = []
    for start in np.arange(moving["t"].iloc[0], moving["t"].iloc[-1] - OFFSET_WINDOW / 2, OFFSET_WINDOW):
        part = moving[moving["t"].between(start, start + OFFSET_WINDOW)]
        offset, _, scores = estimate_offset(radar["t"], radar[c], part["t_mid"], part[c], max_lag = 0.5, step = 0.005)
        found.append(f"{start:.0f}s: {offset:+.3f} ({scores.max():.2f})")
    offset, _, scores = estimate_offset(radar["t"], radar[c], moving["t_mid"], moving[c], max_lag = 0.5, step = 0.005)
    print(f"time to add to lidar t_mid to match radar, {c}: {offset:+.3f} s (corr {scores.max():.3f}); "
          f"per {OFFSET_WINDOW:.0f} s window: " + ", ".join(found))

# === numbers ===
diff = {c: odom[c] - np.interp(odom["t_mid"], radar["t"], radar[c]) for c in ("vx", "vy", "w")}
for c, unit in (("vx", "m/s"), ("vy", "m/s"), ("w", "rad/s")):
    print(f"{c:2s} lidar - radar: RMSE {np.sqrt(np.mean(diff[c]**2)):.4f}, mean {diff[c].mean():+.4f} {unit}")
for name, pose in (("lidar", odom[["x", "y", "yaw"]].to_numpy()), ("radar", radar_pose)):
    length = np.hypot(*np.diff(pose[:, :2], axis = 0).T).sum()
    print(f"{name}: path {length:.2f} m, yaw {np.rad2deg(pose[-1, 2]):+.2f} deg, end ({pose[-1, 0]:.2f}, {pose[-1, 1]:.2f}) m")
flag = (odom["min_eig"] < LOW_EIG * odom["min_eig"].median()) | (odom["rmse"] > HIGH_RMSE * odom["rmse"].median())
print(f"rmse median {odom['rmse'].median():.3f} max {odom['rmse'].max():.3f} m, "
      f"min_eig median {odom['min_eig'].median():.0f} min {odom['min_eig'].min():.0f}, {flag.sum()} flagged scans")
print(odom.loc[flag, ["t", "vx", "vy", "w", "rmse", "min_eig"]].round(3).to_string(index = False) if flag.any() else "")
print(f"point-to-plane residuals per lidar, {TURN[0]}-{TURN[1]} s:")
for i, r in residuals[residuals["t"].between(*TURN)].groupby("lidar"):
    print(f"  lidar{i}: mean {1e3 * np.average(r['mean'], weights = r['n']):+.2f} mm, "
          f"rms {1e3 * np.sqrt(np.average(r['rms']**2, weights = r['n'])):.1f} mm, {r['n'].mean():.0f} points")

# === figure: trajectory and accumulated map ===
FIGURES.mkdir(parents = True, exist_ok = True)
cloud = []
for k in range(0, len(groups), MAP_STEP):
    xyz = move(load_scan(groups[k])["xyz"], odom.loc[k, ["x", "y", "yaw"]].to_numpy(float))
    cloud.append(xyz[(xyz[:, 2] > MAP_HEIGHT[0]) & (xyz[:, 2] < MAP_HEIGHT[1])])
cloud = np.vstack(cloud)
plt.figure(figsize = (17, 8.5))
for panel, margin in ((1, 25), (2, 2)):
    plt.subplot(1, 2, panel)
    plt.plot(cloud[:, 0], cloud[:, 1], ".", color = "0.55", markersize = 0.4 if panel == 1 else 1)
    plt.plot(radar_pose[:, 0], radar_pose[:, 1], color = RADAR_C, label = "radar dead reckoning")
    plt.plot(odom["x"], odom["y"], color = LIDAR_C, label = "lidar ICP")
    plt.plot(0, 0, "ko", markersize = 5, label = "start")
    plt.gca().set_aspect("equal")
    plt.xlim(odom["x"].min() - margin, odom["x"].max() + margin)
    plt.ylim(odom["y"].min() - margin, odom["y"].max() + margin)
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("map from 1 scan in 10, ICP poses" if panel == 1 else "zoom on the trajectory")
    plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "lidar_icp_traj.png", dpi = 130)

# === figure: velocities ===
plt.figure(figsize = (12, 9))
for panel, c, scale, unit in ((1, "vx", 1, "m/s"), (3, "w", np.rad2deg(1), "deg/s")):
    plt.subplot(4, 1, panel)
    plt.plot(radar["t"], scale * radar[c], color = RADAR_C, linewidth = 1, label = "radar")
    plt.plot(odom["t_mid"], scale * odom[c], color = LIDAR_C, linewidth = 1, label = "lidar ICP")
    plt.ylabel(f"{c} [{unit}]")
    plt.grid(color = "0.9")
    plt.legend(loc = "upper right")
    plt.subplot(4, 1, panel + 1)
    plt.plot(odom["t_mid"], scale * diff[c], color = "0.4", linewidth = 1)
    plt.axhline(0, color = "k", linewidth = 0.5)
    plt.ylabel(f"lidar - radar [{unit}]")
    plt.grid(color = "0.9")
plt.xlabel("time [s]")
plt.tight_layout()
plt.savefig(FIGURES / "lidar_icp_vs_radar.png", dpi = 130)
print(f"saved {OUT.name}, lidar_icp_traj.png, lidar_icp_vs_radar.png")
