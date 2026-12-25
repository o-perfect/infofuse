"""Report lidar rates, gaps and offsets, and plot one synced top view. Run: python -m scripts.check_lidar_sync"""
import matplotlib.pyplot as plt
import numpy as np

from infofuse.lidar import LIDAR_NAMES, group_lidar, load_vehicle_frame
from infofuse.paths import DATA, FIGURES
from infofuse.sync import build_index

PLOT_TIME = 30.0    # [s] after the first measurement
PLOT_RANGE = 30    # [m]
GAP_FACTOR = 1.5    # a gap = period longer than this many median periods
COLORS = ("tab:blue", "tab:orange", "tab:green")

idx = build_index(DATA)
groups = group_lidar(idx)
complete = [g for g in groups if all(f"lidar{i}" in g for i in range(3))]
t_ref = np.array([g["t"] for g in complete])

# === rates, gaps, offsets to lidar0 ===
offsets = []    # [ms]
for i in range(3):
    period = np.diff(idx.loc[idx["sensor"] == f"lidar{i}", "t"])
    offsets.append(np.array([1e3 * (float(g[f"lidar{i}"].stem) - float(g["lidar0"].stem)) for g in complete]))
    print(f"lidar{i} {LIDAR_NAMES[i]}: {len(period) + 1} frames, {1 / np.median(period):.3f} Hz, "
          f"{np.sum(period > GAP_FACTOR * np.median(period))} gaps, offset median {np.median(offsets[i]):+.3f} ms, "
          f"range {offsets[i].min():+.3f}..{offsets[i].max():+.3f} ms")
print(f"complete groups: {len(complete)} / {len(groups)}")

# === figure: offsets over time + one triplet in the vehicle frame ===
k = np.argmin(np.abs(t_ref - PLOT_TIME))
plt.figure(figsize = (14, 6))
plt.subplot(1, 2, 1)
for i in (1, 2):
    plt.plot(t_ref, offsets[i], ".", color = COLORS[i], label = f"lidar{i} - lidar0")
plt.yscale("symlog", linthresh = 2)
plt.xlabel("time [s]")
plt.ylabel("start offset [ms]")
plt.grid(color = "0.9")
plt.legend()
plt.subplot(1, 2, 2)
for i in range(3):
    points = load_vehicle_frame(complete[k][f"lidar{i}"], i)
    plt.plot(points[:, 0], points[:, 1], ".", markersize = 0.5, color = COLORS[i])
    plt.plot([], [], "o", color = COLORS[i], label = f"lidar{i} {LIDAR_NAMES[i]}")
plt.plot(0, 0, "k^", label = "rear axle")
plt.gca().set_aspect("equal")
plt.xlim(-PLOT_RANGE, PLOT_RANGE)
plt.ylim(-PLOT_RANGE, PLOT_RANGE)
plt.xlabel("x forward [m]")
plt.ylabel("y left [m]")
plt.title(f"vehicle frame, t = {t_ref[k]:.1f} s")
plt.legend(loc = "upper right")
plt.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
plt.savefig(FIGURES / "lidar_sync.png", dpi = 130)
print(f"saved {FIGURES / 'lidar_sync.png'}")
