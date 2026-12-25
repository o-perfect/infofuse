"""Moving objects from the lidar: free-space check against other scans, then DBSCAN.

A point is moving if a reference scan about REF_DT s before or after (ego poses from the lidar
odometry) saw through its place: range in that direction > distance + MARGIN. The scan after is
needed for objects driving away, so this is offline. Unseen places are unknown, not moving.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from sklearn.cluster import DBSCAN

from infofuse.geometry import from_world, to_world

REF_DT = 1.0          # [s]
CELL = 0.5            # [deg] range image cell
MARGIN = 0.3          # [m]
MAX_RANGE = 40.0      # [m]
HEIGHT = (0.15, 2.2)  # [m] above ground
EPS = 0.6             # [m] DBSCAN radius
MIN_POINTS = 10       # DBSCAN min_samples
MAX_SIZE = 4.0        # [m]
MIN_TALL = 0.25       # [m]
MIN_SHARE = 0.7       # moving share of the points in the cluster's box

N_AZ, N_EL = int(360 / CELL), int(180 / CELL)


def direction_cells(xyz, origin):
    """Range image cell (row, column) and range of points seen from origin."""
    d = xyz - origin
    r = np.linalg.norm(d, axis = 1)
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    return (((el + 90) / CELL).astype(int).clip(0, N_EL - 1), ((az + 180) / CELL).astype(int) % N_AZ), r


def range_image(xyz, origin):
    """Nearest range over each cell and its 8 neighbours, NaN where empty. xyz: one lidar, ground included."""
    cells, r = direction_cells(xyz, origin)
    image = np.full((N_EL, N_AZ), np.inf)
    np.minimum.at(image, cells, r)
    nearest = minimum_filter(image, 3, mode = ("nearest", "wrap"))
    return np.where(np.isfinite(image), nearest, np.nan)


def to_reference(xyz, pose, ref_pose):
    """Points from the vehicle frame at pose to the vehicle frame at ref_pose; pose = (x, y, yaw)."""
    x, y = from_world(ref_pose, *to_world(pose, xyz[:, 0], xyz[:, 1]))
    return np.column_stack([x, y, xyz[:, 2]])


def seen_through(xyz, images, origins):
    """True where one of the lidars of a reference scan saw past the point (reference frame)."""
    free = np.zeros(len(xyz), bool)
    for image, origin in zip(images, origins):
        cells, r = direction_cells(xyz, origin)
        free |= image[cells] > r + MARGIN        # NaN (not seen) compares False
    return free


def detect(xyz, moving):
    """Cluster the moving points of one scan (vehicle frame). Returns (table, label per point: row or -1).

    Table: x y (middle of the box), n_pts, length, width, tall (box in vehicle axes), share.
    """
    labels, rows = np.full(len(xyz), -1), []
    idx = np.flatnonzero(moving)
    if len(idx) >= MIN_POINTS:
        found = DBSCAN(eps = EPS, min_samples = MIN_POINTS).fit_predict(xyz[idx, :2])
        for k in range(found.max() + 1):
            i = idx[found == k]
            low, high = xyz[i].min(axis = 0), xyz[i].max(axis = 0)
            size = high - low
            share = len(i) / np.all((xyz >= low) & (xyz <= high), axis = 1).sum()
            if max(size[:2]) > MAX_SIZE or size[2] < MIN_TALL or share < MIN_SHARE:
                continue
            labels[i] = len(rows)
            rows.append((*(low + high)[:2] / 2, len(i), *size, share))
    return pd.DataFrame(rows, columns = ["x", "y", "n_pts", "length", "width", "tall", "share"], dtype = float), labels
