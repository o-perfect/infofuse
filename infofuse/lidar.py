"""Lidar loading: ASCII .pcd -> compact .npy -> points in the vehicle frame"""
from pathlib import Path

import numpy as np

from infofuse.calibration import sensor_to_vehicle, transform_points
from infofuse.paths import LIDAR_NPY

LIDAR_NAMES = ("LidarInnoFront", "LidarInnoLeft", "LidarInnoRight")    # lidar0, lidar1, lidar2
PCD_FIELDS = "x y z timestamp intensity flags elongation scan_id scan_idx is_2nd_return".split()
X, Y, Z, DT, INTENSITY = range(5)    # columns of the .npy files


def read_pcd(path):
    """Read one ASCII .pcd into an (N, 10) float64 array, columns = PCD_FIELDS."""
    with open(path) as f:
        n_points = None
        for line in f:
            key, *values = line.split()
            if key == "FIELDS" and values != PCD_FIELDS:
                raise ValueError(f"{path}: unexpected fields {values}")
            if key == "POINTS":
                n_points = int(values[0])
            if key == "DATA":
                if values != ["ascii"]:
                    raise ValueError(f"{path}: expected ASCII data, got {values}")
                break
        points = np.loadtxt(f, ndmin = 2)
    if points.shape != (n_points, len(PCD_FIELDS)):
        raise ValueError(f"{path}: expected {n_points} points, got shape {points.shape}")
    return points


def compact(points):
    """Drop second returns, keep x, y, z, dt, intensity as float32 (sensor frame).

    dt = seconds since the first point of the frame. The filename is the Unix time of that
    first point for all 3 lidars, but the per-point clock of lidar2 is not Unix time
    (constant offset), so only the relative time is safe to use.
    """
    t = points[:, PCD_FIELDS.index("timestamp")]
    out = np.column_stack([points[:, :3], t - t[0], points[:, PCD_FIELDS.index("intensity")]])
    return out[points[:, PCD_FIELDS.index("is_2nd_return")] == 0].astype(np.float32)


def frame_files(lidar, root = LIDAR_NPY, suffix = ".npy"):
    """Files and Unix start times [s] of one lidar, sorted by time."""
    files = sorted((root / f"lidar{lidar}").glob(f"*{suffix}"), key = lambda f: float(f.stem))
    if not files:
        raise FileNotFoundError(f"no {suffix} files for lidar{lidar} in {root}")
    return files, np.array([float(f.stem) for f in files])


def load_vehicle_frame(path, lidar):
    """Load one .npy frame with xyz moved to the vehicle frame (other columns unchanged)."""
    points = np.load(path)
    T = sensor_to_vehicle("lidar", LIDAR_NAMES[lidar])
    points[:, :3] = transform_points(T, points[:, :3])
    return points


def group_lidar(idx, ref = "lidar0", window = 0.05):
    """Like group_radar() in sync.py, for the 3 lidars: closest scan within +-window [s] of ref.

    idx comes from build_index(). The paths point to the converted .npy files, not the .pcd.
    """
    scans = {s: g for s, g in idx.groupby("sensor") if s.startswith("lidar")}
    groups = []
    for t_ref in scans[ref]["t"]:
        group = {"t": float(t_ref)}
        for sensor, g in scans.items():
            offset = np.abs(g["t"].to_numpy() - t_ref)
            k = offset.argmin()
            if offset[k] <= window:
                group[sensor] = LIDAR_NPY / sensor / f"{Path(g['path'].iloc[k]).stem}.npy"
        groups.append(group)
    return groups
