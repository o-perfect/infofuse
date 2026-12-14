"""Time synchronisation between sensors (all times in Unix seconds)"""
from pathlib import Path

import numpy as np

from infofuse.paths import LIDAR_NPY


def nearest_frames(t_ref, t_other, max_offset):
    """For each reference time: index of the closest other frame (-1 if too far) and offset [s]."""
    right = np.clip(np.searchsorted(t_other, t_ref), 1, len(t_other) - 1)
    idx = np.where(t_ref - t_other[right - 1] <= t_other[right] - t_ref, right - 1, right)
    offset = t_other[idx] - t_ref
    return np.where(np.abs(offset) <= max_offset, idx, -1), offset


def rate_and_gaps(t, gap_factor = 1.5):
    """Median rate [Hz], frame periods [s] and indices i with a gap between frames i and i+1."""
    period = np.diff(t)
    return 1 / np.median(period), period, np.flatnonzero(period > gap_factor * np.median(period))


def group_lidar(idx, ref = "lidar0", window = 0.05, root = LIDAR_NPY):
    """Group the 3 lidars into scans of the same moment, to merge them into one cloud.

    idx is the table of build_index() (columns sensor, t, path). Same output as group_radar():
    a list of {"t": ..., "lidar0": path, ...}, without the lidars further than window [s] from
    ref. The paths point to the converted .npy files instead of the raw .pcd.
    """
    scans = {s: g for s, g in idx.groupby("sensor") if s.startswith("lidar")}
    t_ref = scans[ref]["t"].to_numpy()
    groups = [{"t": float(t)} for t in t_ref]
    for sensor, g in scans.items():
        nearest, _ = nearest_frames(t_ref, g["t"].to_numpy(), window)
        paths = [root / sensor / f"{Path(p).stem}.npy" for p in g["path"]]
        for group, k in zip(groups, nearest):
            if k >= 0:
                group[sensor] = paths[k]
    return groups
