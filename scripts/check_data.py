"""Sanity checks of the raw data: radar extrinsics, lidar sync, lidar merge and cleaning.

Run: python -m scripts.check_data [--radar-group N] [--all]    (--all: merge statistics over every scan)
Saves figures/radar_check.png, lidar_sync.png, lidar_merge_<standing|turning|straight>.png.
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from infofuse.lidar import (EGO_BOX, LIDAR_ID, LIDAR_NAMES, T, crop_ego, crop_range, fit_ground, group_lidar,
                            load_vehicle_frame, merge_scan, remove_ground, voxel_downsample)
from infofuse.plotting import PALETTE, save, style
from infofuse.radar import RADAR_NAMES, load_radar_group, radar_extrinsics
from infofuse.sync import build_index, group_radar

PLOT_RANGE = 30     # [m]
COLORS = ("tab:blue", "tab:orange", "tab:green")    # lidar0, lidar1, lidar2
SYNC_TIME = 30.0    # [s] after the first measurement
GAP_FACTOR = 1.5    # a gap = period longer than this many median periods
MERGE_TIMES = {"standing": 2.0, "turning": 15.0, "straight": 40.0}    # [s] after the first measurement
SEAM_DIST = 0.5     # [m] points of two lidars closer than this count as overlap
STEPS = ("merged", "range", "ego", "ground", "voxel")


def check_radar(idx, k=None):
    """Top view of the 8 radars of group k (default: middle of the sequence) in the vehicle frame."""
    groups = group_radar(idx)
    k = len(groups) // 2 if k is None else k
    extr = radar_extrinsics()
    pts = load_radar_group(groups[k], extr)
    t = groups[k]["t"]
    print(f"radar group {k}, t = {t:.2f} s, {len(pts['doppler'])} points")

    # forward up, left on the left; each radar with its position and pointing direction
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, folder in enumerate(sorted(RADAR_NAMES)):
        m = pts["sensor"] == int(folder[5:])
        ax.scatter(pts["xyz"][m, 1], pts["xyz"][m, 0], s=8, color=PALETTE[i],
                   label=f"{folder} {RADAR_NAMES[folder]}", linewidths=0)
        T = extr[folder]
        o, fwd = T[:3, 3], T[:3, 0] * 3.0
        ax.plot([o[1], o[1] + fwd[1]], [o[0], o[0] + fwd[0]], color=PALETTE[i], lw=2)
        ax.plot(o[1], o[0], "o", color=PALETTE[i], ms=8, mec="white", mew=2)
    ax.plot(0, 0, "+", color="#333333", ms=12, mew=2)
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("y, left (m)")
    ax.set_ylabel("x, forward (m)")
    ax.set_title(f"All radars, vehicle frame, t = {t:.2f} s")
    style(ax)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    save(fig, "radar_check.png")
    plt.close(fig)


def check_lidar_sync(idx, groups):
    """Lidar rates, gaps and start offsets, and one synced top view."""
    complete = [g for g in groups if all(f"lidar{i}" in g for i in range(3))]
    t_ref = np.array([g["t"] for g in complete])
    offsets = []    # [ms]
    for i in range(3):
        period = np.diff(idx.loc[idx["sensor"] == f"lidar{i}", "t"])
        offsets.append(np.array([1e3 * (float(g[f"lidar{i}"].stem) - float(g["lidar0"].stem)) for g in complete]))
        print(f"lidar{i} {LIDAR_NAMES[i]}: {len(period) + 1} frames, {1 / np.median(period):.3f} Hz, "
              f"{np.sum(period > GAP_FACTOR * np.median(period))} gaps, offset median {np.median(offsets[i]):+.3f} ms, "
              f"range {offsets[i].min():+.3f}..{offsets[i].max():+.3f} ms")
    print(f"complete groups: {len(complete)} / {len(groups)}")

    k = np.argmin(np.abs(t_ref - SYNC_TIME))
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    for i in (1, 2):
        plt.plot(t_ref, offsets[i], ".", color=COLORS[i], label=f"lidar{i} - lidar0")
    plt.yscale("symlog", linthresh=2)
    plt.xlabel("time [s]")
    plt.ylabel("start offset [ms]")
    style(plt.gca())
    plt.legend()
    plt.subplot(1, 2, 2)
    for i in range(3):
        points = load_vehicle_frame(complete[k][f"lidar{i}"], i)
        plt.plot(points[:, 0], points[:, 1], ".", markersize=0.5, color=COLORS[i])
        plt.plot([], [], "o", color=COLORS[i], label=f"lidar{i} {LIDAR_NAMES[i]}")
    plt.plot(0, 0, "k^", label="rear axle")
    plt.gca().set_aspect("equal")
    plt.xlim(-PLOT_RANGE, PLOT_RANGE)
    plt.ylim(-PLOT_RANGE, PLOT_RANGE)
    plt.xlabel("x forward [m]")
    plt.ylabel("y left [m]")
    plt.title(f"vehicle frame, t = {t_ref[k]:.1f} s")
    plt.legend(loc="upper right")
    plt.tight_layout()
    save(plt.gcf(), "lidar_sync.png", dpi=130)
    plt.close()


def run_steps(group):
    """All merge and cleaning steps. Returns clouds per step, seconds per step, ground plane."""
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
    return np.bincount(cloud[:, LIDAR_ID].astype(int), minlength=3)


def print_seams(cloud):
    """Overlap between lidar pairs (nearest neighbour) and ground height seen by each lidar."""
    parts = [cloud[cloud[:, LIDAR_ID] == i] for i in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        d, _ = cKDTree(parts[a][:, :3]).query(parts[b][:, :3], distance_upper_bound=SEAM_DIST)
        d = d[np.isfinite(d)]
        median = f", median NN {np.median(d):.2f} m" if len(d) else ""
        print(f"  seam lidar{a}-lidar{b}: {len(d)} points closer than {SEAM_DIST} m{median}")
    print("  ground height per lidar: " + " / ".join(f"{fit_ground(p)[2]:+.3f}" for p in parts) + " m")


def plot_top(cloud, title):
    for i in range(3):
        m = cloud[:, LIDAR_ID] == i
        plt.plot(cloud[m, 0], cloud[m, 1], ".", markersize=0.6, color=COLORS[i])
        plt.plot([], [], "o", color=COLORS[i], label=f"lidar{i} {LIDAR_NAMES[i]}")
    (x0, x1), (y0, y1), _ = EGO_BOX
    plt.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", linewidth=1, label="ego box")
    plt.gca().set_aspect("equal")
    plt.xlim(-PLOT_RANGE, PLOT_RANGE)
    plt.ylim(-PLOT_RANGE, PLOT_RANGE)
    plt.xlabel("x forward [m]")
    plt.ylabel("y left [m]")
    plt.title(title)
    plt.legend(loc="upper right", markerscale=0.7, fontsize=8)


def check_lidar_merge(groups):
    """Point counts, timing, ground and seams of the merged cloud at MERGE_TIMES, with top views."""
    t_groups = np.array([g["t"] for g in groups])
    for name, t in MERGE_TIMES.items():
        group = groups[np.argmin(np.abs(t_groups - t))]
        clouds, seconds, plane = run_steps(group)
        print(f"\n{name}, t = {group['t']:.2f} s, scan duration {1e3 * np.ptp(clouds[0][:, T]):.0f} ms")
        for step, cloud, s in zip(STEPS, clouds, seconds):
            print(f"  {step:7s} {len(cloud):7d} points {str(per_lidar(cloud)):22s} {1e3 * s:6.1f} ms")
        print(f"  total {1e3 * sum(seconds):.0f} ms, ground z at rear axle {plane[2]:+.3f} m")
        print_seams(clouds[0])

        plt.figure(figsize=(15, 7.5))
        plt.subplot(1, 2, 1)
        plot_top(clouds[0], f"merged, {name}, t = {group['t']:.1f} s, {len(clouds[0])} points")
        plt.subplot(1, 2, 2)
        plot_top(clouds[-1], f"cleaned, {len(clouds[-1])} points")
        plt.tight_layout()
        save(plt.gcf(), f"lidar_merge_{name}.png", dpi=130)
        plt.close()


def merge_statistics(groups):
    """Merge and cleaning statistics over the whole sequence."""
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
    total = 1e3 * np.sum(seconds, axis=1)
    print(f"  time per scan: median {np.median(total):.0f} ms, max {total.max():.0f} ms")


parser = argparse.ArgumentParser()
parser.add_argument("--radar-group", type=int, help="radar group to plot (default: middle of the sequence)")
parser.add_argument("--all", action="store_true", help="also merge statistics over every lidar scan")
args = parser.parse_args()

idx = build_index()
groups = group_lidar(idx)
check_radar(idx, args.radar_group)
check_lidar_sync(idx, groups)
check_lidar_merge(groups)
if args.all:
    merge_statistics(groups)
