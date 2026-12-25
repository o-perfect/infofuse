"""Top view of all 8 radars in the vehicle frame, to check the extrinsics.

Run: python -m scripts.check_radar [group_no]   (default: middle of the sequence)
"""
import sys

import matplotlib.pyplot as plt

from infofuse.paths import DATA, FIGURES
from infofuse.radar import RADAR_NAMES, load_radar_group, radar_extrinsics
from infofuse.sync import build_index, group_radar

# Categorical palette slots 1-8, fixed order radar1..radar8.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

groups = group_radar(build_index(DATA))
k = int(sys.argv[1]) if len(sys.argv) > 1 else len(groups) // 2
extr = radar_extrinsics()
pts = load_radar_group(groups[k], extr)
t = groups[k]["t"]
print(f"group {k}, t = {t:.2f} s, {len(pts['doppler'])} points")

# Forward is up, left is left. Each radar its own colour, with its mounting
# position and pointing direction (sensor x-axis) drawn as a short line.
fig, ax = plt.subplots(figsize=(10, 8))
for i, folder in enumerate(sorted(RADAR_NAMES)):
    m = pts["sensor"] == int(folder[5:])
    ax.scatter(pts["xyz"][m, 1], pts["xyz"][m, 0], s=8, color=COLORS[i],
               label=f"{folder} {RADAR_NAMES[folder]}", linewidths=0)
    T = extr[folder]
    o, fwd = T[:3, 3], T[:3, 0] * 3.0
    ax.plot([o[1], o[1] + fwd[1]], [o[0], o[0] + fwd[0]], color=COLORS[i], lw=2)
    ax.plot(o[1], o[0], "o", color=COLORS[i], ms=8, mec="white", mew=2)
ax.plot(0, 0, "+", color="#333333", ms=12, mew=2)   # rear axle
ax.invert_xaxis()                                      # +y (left) on the left
ax.set_aspect("equal")
ax.set_xlabel("y, left (m)")
ax.set_ylabel("x, forward (m)")
ax.set_title(f"All radars, vehicle frame, t = {t:.2f} s")
ax.grid(color="#e5e5e5", lw=0.8)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "radar_check.png", dpi=120)
print(f"saved {FIGURES / 'radar_check.png'}")
