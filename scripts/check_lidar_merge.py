"""Check the merged lidar cloud: point counts, timing, ground, seams and top views.

Run: python -m scripts.check_lidar_merge [--all]    (--all: also statistics over every scan)
"""
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from infofuse.lidar import LIDAR_NAMES, group_lidar
from infofuse.lidar_merge import (EGO_BOX, LIDAR_ID, T, crop_ego, crop_range, fit_ground, merge_scan,
                                  remove_ground, voxel_downsample)
from infofuse.paths import DATA, FIGURES
from infofuse.sync import build_index

TIMES = {"standing": 2.0, "turning": 15.0, "straight": 40.0}    # [s] after the first measurement
SEAM_DIST = 0.5     # [m] points of two lidars closer than this count as overlap
PLOT_RANGE = 30     # [m]
COLORS = ("tab:blue", "tab:orange", "tab:green")
STEPS = ("merged", "range", "ego", "ground", "voxel")


def run_steps(group):
    """All processing steps. Returns clouds per step, seconds per step, ground plane."""
    clouds, seconds = [], []

    def timed(function, *args):
        start = time.perf_counter()
        out = function(*args)
        seconds.append(time.perf_counter() - start)
        return out

    clouds.append(timed(merge_scan, group))
    clouds.append(timed(crop_range, clouds[-1]))
    clouds.append(timed(crop_ego, clouds[-1]))
    cloud, plane = timed(remove_ground, clouds[-1])
    clouds.append(cloud)
    clouds.append(timed(voxel_downsample, clouds[-1]))
    return clouds, seconds, plane


def per_lidar(cloud):
    return np.bincount(cloud[:, LIDAR_ID].astype(int), minlength = 3)


def print_seams(cloud):
    """Overlap between lidar pairs (nearest neighbour) and ground height seen by each lidar."""
    parts = [cloud[cloud[:, LIDAR_ID] == i] for i in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        d, _ = cKDTree(parts[a][:, :3]).query(parts[b][:, :3], distance_upper_bound = SEAM_DIST)
        d = d[np.isfinite(d)]
        median = f", median NN {np.median(d):.2f} m" if len(d) else ""
        print(f"  seam lidar{a}-lidar{b}: {len(d)} points closer than {SEAM_DIST} m{median}")
    print("  ground height per lidar: " + " / ".join(f"{fit_ground(p)[2]:+.3f}" for p in parts) + " m")


def plot_top(cloud, title):
    for i in range(3):
        m = cloud[:, LIDAR_ID] == i
        plt.plot(cloud[m, 0], cloud[m, 1], ".", markersize = 0.6, color = COLORS[i])
        plt.plot([], [], "o", color = COLORS[i], label = f"lidar{i} {LIDAR_NAMES[i]}")
    (x0, x1), (y0, y1), _ = EGO_BOX
    plt.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", linewidth = 1, label = "ego box")
    plt.gca().set_aspect("equal")
    plt.xlim(-PLOT_RANGE, PLOT_RANGE)
    plt.ylim(-PLOT_RANGE, PLOT_RANGE)
    plt.xlabel("x forward [m]")
    plt.ylabel("y left [m]")
    plt.title(title)
    plt.legend(loc = "upper right", markerscale = 0.7, fontsize = 8)


def check_all(groups):
    """Statistics over the whole sequence."""
    counts, seconds, planes = [], [], []
    for group in groups:
        clouds, s, plane = run_steps(group)
        counts.append([len(c) for c in clouds])
        seconds.append(s)
        planes.append(plane)
    counts, planes = np.array(counts), np.array(planes)
    print(f"\nall {len(groups)} scans")
    for step, c in zip(STEPS, counts.T):
        print(f"  {step:7s} median {np.median(c):8.0f}, range {c.min()}..{c.max()}")
    print(f"  points removed by the ego box: {(counts[:, 1] - counts[:, 2]).sum()}")
    tilt = np.rad2deg(np.arctan(np.hypot(planes[:, 0], planes[:, 1])))
    print(f"  ground z at rear axle: median {np.median(planes[:, 2]):+.3f} m, range "
          f"{planes[:, 2].min():+.3f}..{planes[:, 2].max():+.3f}; tilt max {tilt.max():.2f} deg")
    total = 1e3 * np.sum(seconds, axis = 1)
    print(f"  time per scan: median {np.median(total):.0f} ms, max {total.max():.0f} ms")


groups = group_lidar(build_index(DATA))
t_groups = np.array([g["t"] for g in groups])
FIGURES.mkdir(parents = True, exist_ok = True)
for name, t in TIMES.items():
    group = groups[np.argmin(np.abs(t_groups - t))]
    clouds, seconds, plane = run_steps(group)
    print(f"\n{name}, t = {group['t']:.2f} s, scan duration {1e3 * np.ptp(clouds[0][:, T]):.0f} ms")
    for step, cloud, s in zip(STEPS, clouds, seconds):
        print(f"  {step:7s} {len(cloud):7d} points {str(per_lidar(cloud)):22s} {1e3 * s:6.1f} ms")
    print(f"  total {1e3 * sum(seconds):.0f} ms, ground z at rear axle {plane[2]:+.3f} m")
    print_seams(clouds[0])

    plt.figure(figsize = (15, 7.5))
    plt.subplot(1, 2, 1)
    plot_top(clouds[0], f"merged, {name}, t = {group['t']:.1f} s, {len(clouds[0])} points")
    plt.subplot(1, 2, 2)
    plot_top(clouds[-1], f"cleaned, {len(clouds[-1])} points")
    plt.tight_layout()
    plt.savefig(FIGURES / f"lidar_merge_{name}.png", dpi = 130)
    plt.close()
    print(f"  saved {FIGURES / f'lidar_merge_{name}.png'}")

if "--all" in sys.argv:
    check_all(groups)
