"""Merge the 3 lidars of one scan in the vehicle frame and clean the cloud.

Columns of a merged cloud: x y z t intensity lidar_id (float64, t = Unix time [s]).
Order used by clean_scan(): range + ego crop -> ground removal -> voxel grid.
"""
from pathlib import Path
import warnings

import numpy as np

from infofuse.lidar import DT, INTENSITY, LIDAR_NAMES, load_vehicle_frame

# === parameters (vehicle frame: rear axle origin, x forward, y left, z up) ===
# The lidars do not see the vehicle itself: this box removes 0 points over all 677 scans. It is only
# a safeguard that encloses all sensor mounting positions. The blob often seen at x ~ 0, y ~ 1.5 m is
# a person walking next to the vehicle, not the vehicle, so it is kept.
EGO_BOX = ((-0.6, 2.0), (-0.6, 0.6), (-0.3, 1.3))    # (min, max) of x, y, z [m]
MAX_RANGE = 60.0            # [m] horizontal distance from the rear axle
GROUND_Z = -0.33            # [m] expected ground height, median over the sequence
GROUND_BAND = 0.25          # [m] plane candidates: GROUND_Z +- this
GROUND_FIT_RANGE = 20.0     # [m] plane is fitted on points closer than this
GROUND_FIT_POINTS = 5000    # random subset for the fit
GROUND_INLIER = 0.05        # [m] RANSAC inlier distance
GROUND_MAX_TILT = 3.0       # [deg] reject steeper planes
GROUND_MARGIN = 0.15        # [m] remove everything below plane + this
VOXEL = 0.2                 # [m]

X, Y, Z, T, INTENS, LIDAR_ID = range(6)    # columns of a merged cloud


def merge_scan(group):
    """One element of group_lidar() -> (N, 6) cloud of all available lidars."""
    clouds = []
    for i in range(len(LIDAR_NAMES)):
        path = group.get(f"lidar{i}")
        if path is None:
            warnings.warn(f"lidar{i} missing in group t = {group['t']:.3f} s, merging the others")
            continue
        points = load_vehicle_frame(path, i)
        # float64 first: float32 cannot hold Unix time
        t = float(Path(path).stem) + points[:, DT].astype(float)
        clouds.append(np.column_stack([points[:, :3], t, points[:, INTENSITY], np.full(len(points), i)]))
    return np.vstack(clouds) if clouds else np.empty((0, 6))


def crop_range(points, max_range = MAX_RANGE):
    """Keep points within a horizontal distance from the rear axle."""
    return points[np.hypot(points[:, X], points[:, Y]) < max_range]


def crop_ego(points, box = EGO_BOX):
    """Drop points inside the box occupied by the vehicle itself."""
    low, high = np.array(box).T
    inside = np.all((points[:, :3] >= low) & (points[:, :3] <= high), axis = 1)
    return points[~inside]


def fit_ground(points, n_iter = 100, seed = 0):
    """RANSAC plane z = a x + b y + c near the expected ground height. Returns (a, b, c).

    Candidates are limited in height: otherwise car roofs and bonnets can win in the car park.
    Falls back to the flat plane z = GROUND_Z if there is no valid plane.
    """
    near = np.hypot(points[:, X], points[:, Y]) < GROUND_FIT_RANGE
    xyz = points[near & (np.abs(points[:, Z] - GROUND_Z) < GROUND_BAND), :3]
    rng = np.random.default_rng(seed)
    if len(xyz) > GROUND_FIT_POINTS:
        xyz = xyz[rng.choice(len(xyz), GROUND_FIT_POINTS, replace = False)]
    A, z = np.column_stack([xyz[:, :2], np.ones(len(xyz))]), xyz[:, 2]
    best = np.zeros(len(xyz), bool)
    for _ in range(n_iter if len(xyz) >= 3 else 0):
        k = rng.choice(len(xyz), 3, replace = False)
        if abs(np.linalg.det(A[k])) < 1e-3:
            continue
        plane = np.linalg.solve(A[k], z[k])
        if np.hypot(*plane[:2]) > np.tan(np.deg2rad(GROUND_MAX_TILT)):
            continue
        inliers = np.abs(A @ plane - z) < GROUND_INLIER
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        warnings.warn(f"no ground plane found, using z = {GROUND_Z} m")
        return np.array([0.0, 0.0, GROUND_Z])
    return np.linalg.lstsq(A[best], z[best], rcond = None)[0]


def height(points, plane):
    """Height of each point above the plane z = a x + b y + c."""
    return points[:, Z] - points[:, :2] @ plane[:2] - plane[2]


def remove_ground(points, margin = GROUND_MARGIN, plane = None):
    """Drop points lower than margin above the ground plane. Returns (points, plane)."""
    plane = fit_ground(points) if plane is None else plane
    return points[height(points, plane) > margin], plane


def voxel_downsample(points, voxel = VOXEL):
    """Keep the first point of each voxel, so t, intensity and lidar_id stay those of a real point."""
    if len(points) == 0:
        return points
    cell = np.floor(points[:, :3] / voxel).astype(np.int64)
    cell -= cell.min(axis = 0)
    key = np.ravel_multi_index(cell.T, cell.max(axis = 0) + 1)
    return points[np.sort(np.unique(key, return_index = True)[1])]


def clean_scan(points, max_range = MAX_RANGE, voxel = VOXEL):
    """Range + ego crop, ground removal and voxel grid."""
    points, _ = remove_ground(crop_ego(crop_range(points, max_range)))
    return voxel_downsample(points, voxel)
