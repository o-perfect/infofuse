"""Report lidar rates, gaps and offsets, and plot one synced top view. Run: python -m scripts.check_lidar_sync"""
import matplotlib.pyplot as plt
import numpy as np

from infofuse.lidar import LIDAR_NAMES, frame_files, load_vehicle_frame
from infofuse.paths import FIGURES
from infofuse.sync import nearest_frames, rate_and_gaps

REF = 0    # reference lidar (Front)
MAX_OFFSET = 0.05    # [s], half a lidar period
PLOT_TIME = 30.0    # [s] after the first reference frame
PLOT_RANGE = 30    # [m]
COLORS = ("tab:blue", "tab:orange", "tab:green")

files, times = zip(*[frame_files(i) for i in range(3)])
t0 = times[REF][0]
t_ref = times[REF]

# === rates, gaps, offsets ===
synced = [nearest_frames(t_ref, t, MAX_OFFSET) for t in times]
for i, t in enumerate(times):
    rate, period, gaps = rate_and_gaps(t)
    idx, offset = synced[i]
    ms = 1e3 * offset[idx >= 0]
    print(f"lidar{i} {LIDAR_NAMES[i]}: {len(t)} frames, start {t[0] - t0:+.4f} s, {rate:.3f} Hz, "
          f"period {1e3 * period.min():.2f}..{1e3 * period.max():.2f} ms, {len(gaps)} gaps, "
          f"offset median {np.median(ms):+.3f} ms, range {ms.min():+.3f}..{ms.max():+.3f} ms, "
          f"{np.sum(idx < 0)} unmatched")
print(f"complete triplets: {np.sum(np.all([idx >= 0 for idx, _ in synced], axis = 0))} / {len(t_ref)}")

# === figure: offsets over time + one triplet in the vehicle frame ===
k = np.argmin(np.abs(t_ref - t0 - PLOT_TIME))
plt.figure(figsize = (14, 6))
plt.subplot(1, 2, 1)
for i in (1, 2):
    plt.plot(t_ref - t0, 1e3 * synced[i][1], ".", color = COLORS[i], label = f"lidar{i} - lidar{REF}")
plt.yscale("symlog", linthresh = 2)
plt.xlabel("time [s]")
plt.ylabel("start offset [ms]")
plt.grid(color = "0.9")
plt.legend()
plt.subplot(1, 2, 2)
for i in range(3):
    points = load_vehicle_frame(files[i][synced[i][0][k]], i)
    plt.plot(points[:, 0], points[:, 1], ".", markersize = 0.5, color = COLORS[i])
    plt.plot([], [], "o", color = COLORS[i], label = f"lidar{i} {LIDAR_NAMES[i]}")
plt.plot(0, 0, "k^", label = "rear axle")
plt.gca().set_aspect("equal")
plt.xlim(-PLOT_RANGE, PLOT_RANGE)
plt.ylim(-PLOT_RANGE, PLOT_RANGE)
plt.xlabel("x forward [m]")
plt.ylabel("y left [m]")
plt.title(f"vehicle frame, t = {t_ref[k] - t0:.1f} s")
plt.legend(loc = "upper right")
plt.tight_layout()
FIGURES.mkdir(parents = True, exist_ok = True)
plt.savefig(FIGURES / "lidar_sync.png", dpi = 130)
print(f"saved {FIGURES / 'lidar_sync.png'}")
