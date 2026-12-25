"""Radar ego-velocity with and without radar8, calibration.json poses as they are.

Run: python -m scripts.radar_ablation [--force]
  A) radar1-8
  B) radar1-7 (radar8 left out, its x is wrong in calibration.json): the default, EGO_RADARS
For each: total yaw, yaw in the turn, w against the lidar ICP (lidar - radar, radar
interpolated at the lidar time shifted onto radar time), w noise while standing, inlier fraction.
Per-group results are cached in derived/radar_ego_all8.csv (A) and derived/radar_ego.csv (B,
same as scripts.radar_ego); --force recomputes them (~5 min). Saves derived/radar_ablation.csv
and derived/figures/radar_ablation.png. Needs derived/lidar_odom.csv (scripts.lidar_odometry).
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from infofuse.ego_velocity import EGO_RADARS, estimate_all
from infofuse.paths import DATA, FIGURES
from infofuse.radar import RADAR_NAMES, radar_extrinsics
from infofuse.sync import build_index, group_radar

TURN = (4.0, 20.0)          # [s]
STILL = (0.3, 3.0)          # [s] vehicle standing
LIDAR_TO_RADAR = -0.14      # [s] add to lidar times (README, known data issues)
DERIVED = DATA / "derived"
CONFIGS = {"A) radar1-8": (tuple(sorted(RADAR_NAMES)), DERIVED / "radar_ego_all8.csv"),
           "B) radar1-7": (EGO_RADARS, DERIVED / "radar_ego.csv")}
COLORS = {"A) radar1-8": "#257de0", "B) radar1-7": "#f47230", "lidar ICP": "#00b894"}
OUT = DERIVED / "radar_ablation.csv"


def window(t, lo, hi):
    return (t >= lo) & (t <= hi)


def metrics(ego, lidar):
    """One table row for a radar run; lidar has columns t (radar time), w, dyaw."""
    t, w = ego["t"].to_numpy(), ego["w"].fillna(0.0).to_numpy()
    turn = window(t, *TURN)
    diff = lidar["w"] - np.interp(lidar["t"], t, w)
    return {"yaw_total_deg": np.rad2deg(np.trapezoid(w, t)),
            "yaw_turn_deg": np.rad2deg(np.trapezoid(w[turn], t[turn])),
            "w_rmse_rad_s": np.sqrt(np.mean(diff**2)),
            "w_mean_lidar_minus_radar_rad_s": diff.mean(),
            "w_std_still_rad_s": w[window(t, *STILL)].std(),
            "inlier_fraction": ego["n_inl"].sum() / ego["n_pts"].sum(),
            "failed_groups": int(ego["w"].isna().sum())}


def radar_run(radars, path):
    """Per-group ego-velocity with these radars, cached in path."""
    if path.exists() and "--force" not in sys.argv:
        return pd.read_csv(path)
    ego = estimate_all(group_radar(build_index(DATA)), radar_extrinsics(), radars = radars)
    ego.to_csv(path, index = False)
    print(f"saved {path}")
    return ego


odom = pd.read_csv(DERIVED / "lidar_odom.csv").dropna(subset = ["w"])
t_lidar = odom["t_mid"] if "t_mid" in odom else odom["t"]
lidar = pd.DataFrame({"t": t_lidar + LIDAR_TO_RADAR, "w": odom["w"], "dyaw": odom["dyaw"]})

runs = {name: radar_run(radars, path) for name, (radars, path) in CONFIGS.items()}
rows = [{"config": name, **metrics(ego, lidar)} for name, ego in runs.items()]
turn = window(lidar["t"], *TURN)
rows.append({"config": "lidar ICP", "yaw_total_deg": np.rad2deg(lidar["dyaw"].sum()),
             "yaw_turn_deg": np.rad2deg(lidar["dyaw"][turn].sum()),
             "w_std_still_rad_s": lidar["w"][window(lidar["t"], *STILL)].std()})
table = pd.DataFrame(rows)
table.to_csv(OUT, index = False, float_format = "%.5f")
print(table.round(4).to_string(index = False))
print(f"saved {OUT}")

# === figure: integrated yaw over time ===
plt.figure(figsize = (10, 5.5))
ends = {}
for name, ego in runs.items():
    t = ego["t"].to_numpy()
    yaw = np.rad2deg(cumulative_trapezoid(ego["w"].fillna(0.0), t, initial = 0))
    plt.plot(t, yaw, color = COLORS[name], lw = 2, label = name)
    ends[name] = (t[-1], yaw[-1])
yaw_l = np.rad2deg(np.cumsum(lidar["dyaw"]))
plt.plot(lidar["t"], yaw_l, color = COLORS["lidar ICP"], lw = 2, label = "lidar ICP (time - 0.14 s)")
ends["lidar ICP"] = (lidar["t"].iloc[-1], yaw_l.iloc[-1])
for name, (x, y) in ends.items():
    plt.text(x + 0.6, y, f"{y:.1f}°", color = "#191919", va = "center", fontsize = 10)
plt.axvspan(*TURN, color = "#efefef", zorder = 0)
plt.text(np.mean(TURN), -8, "turn (4-20 s)", ha = "center", color = "#666666", fontsize = 9)
plt.xlim(0, max(x for x, _ in ends.values()) + 5)
plt.xlabel("time (s)")
plt.ylabel("integrated yaw (deg, left +)")
plt.title("Radar yaw with calibration.json as is: radar1-8 vs radar1-7", loc = "left")
plt.grid(color = "#e5e5e5", lw = 0.8)
plt.legend(frameon = False, loc = "upper right")
plt.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
plt.savefig(FIGURES / "radar_ablation.png", dpi = 120)
print(f"saved {FIGURES / 'radar_ablation.png'}")
