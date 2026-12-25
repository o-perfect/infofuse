"""Lidar: loading (ASCII .pcd -> compact .npy -> vehicle frame), merging and cleaning the 3 lidars, moving objects.

Merged cloud columns: x y z t intensity lidar_id (float64, t = Unix time [s]).
Moving objects: a point is moving if a reference scan about REF_DT s before or after (ego poses from the
lidar odometry) saw through its place: range in that direction > distance + MARGIN. The scan after is
needed for objects driving away, so this is offline. Unseen places are unknown, not moving.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from sklearn.cluster import DBSCAN

from infofuse.geometry import from_world, sensor_to_vehicle, to_world, transform_points
from infofuse.paths import LIDAR_NPY
from infofuse.sync import group_scans


# --- Loading ---
LIDAR_NAMES = ("LidarInnoFront", "LidarInnoLeft", "LidarInnoRight")    # lidar0, lidar1, lidar2
PCD_FIELDS = "x y z timestamp intensity flags elongation scan_id scan_idx is_2nd_return".split()
X, Y, Z, DT, INTENSITY = range(5)    # columns of the .npy files
FIRST_SCAN = 1                       # the first lidar2 frame is partial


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
        points = np.loadtxt(f, ndmin=2)
    if points.shape != (n_points, len(PCD_FIELDS)):
        raise ValueError(f"{path}: expected {n_points} points, got shape {points.shape}")
    return points


def compact(points):
    """Drop second returns, keep x, y, z, dt (s since the first point), intensity as float32."""
    t = points[:, PCD_FIELDS.index("timestamp")]
    out = np.column_stack([points[:, :3], t - t[0], points[:, PCD_FIELDS.index("intensity")]])
    return out[points[:, PCD_FIELDS.index("is_2nd_return")] == 0].astype(np.float32)


def frame_files(lidar, root=LIDAR_NPY, suffix=".npy"):
    """Files and Unix start times [s] of one lidar, sorted by time."""
    files = sorted((root / f"lidar{lidar}").glob(f"*{suffix}"), key=lambda f: float(f.stem))
    if not files:
        raise FileNotFoundError(f"no {suffix} files for lidar{lidar} in {root}")
    return files, np.array([float(f.stem) for f in files])


def load_vehicle_frame(path, lidar):
    """Load one .npy frame with xyz moved to the vehicle frame (other columns unchanged)."""
    points = np.load(path)
    T = sensor_to_vehicle("lidar", LIDAR_NAMES[lidar])
    points[:, :3] = transform_points(T, points[:, :3])
    return points


def group_lidar(idx, ref="lidar0", window=0.05):
    """group_scans() for the 3 lidars, with paths to the converted .npy files."""
    return [{k: v if k == "t" else LIDAR_NPY / k / f"{Path(v).stem}.npy" for k, v in g.items()}
            for g in group_scans(idx, "lidar", ref, window)]


# --- Merge and clean the 3 lidars ---
EGO_BOX = ((-0.6, 2.0), (-0.6, 0.6), (-0.3, 1.3))    # [m] (min, max) of x, y, z: safeguard only
MAX_RANGE = 60.0            # [m]
GROUND_Z = -0.33            # [m]
GROUND_BAND = 0.25          # [m] plane candidates: GROUND_Z +- this
GROUND_FIT_RANGE = 20.0     # [m]
GROUND_FIT_POINTS = 5000
GROUND_INLIER = 0.05        # [m]
GROUND_MAX_TILT = 3.0       # [deg]
GROUND_MARGIN = 0.15        # [m] above the plane
VOXEL = 0.2                 # [m]

T, LIDAR_ID = 3, 5    # merged cloud columns: x y z t intensity lidar_id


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


def crop_range(points, max_range=MAX_RANGE):
    """Keep points within a horizontal distance from the rear axle."""
    return points[np.hypot(points[:, X], points[:, Y]) < max_range]


def crop_ego(points, box=EGO_BOX):
    """Drop points inside the box occupied by the vehicle itself."""
    low, high = np.array(box).T
    inside = np.all((points[:, :3] >= low) & (points[:, :3] <= high), axis=1)
    return points[~inside]


def fit_ground(points, n_iter=100, seed=0):
    """RANSAC plane z = a x + b y + c from points near GROUND_Z (not car roofs). Returns (a, b, c), flat if none."""
    near = np.hypot(points[:, X], points[:, Y]) < GROUND_FIT_RANGE
    xyz = points[near & (np.abs(points[:, Z] - GROUND_Z) < GROUND_BAND), :3]
    rng = np.random.default_rng(seed)
    if len(xyz) > GROUND_FIT_POINTS:
        xyz = xyz[rng.choice(len(xyz), GROUND_FIT_POINTS, replace=False)]
    A, z = np.column_stack([xyz[:, :2], np.ones(len(xyz))]), xyz[:, 2]
    best = np.zeros(len(xyz), bool)
    for _ in range(n_iter if len(xyz) >= 3 else 0):
        k = rng.choice(len(xyz), 3, replace=False)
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
    return np.linalg.lstsq(A[best], z[best], rcond=None)[0]


def height(points, plane):
    """Height of each point above the plane z = a x + b y + c."""
    return points[:, Z] - points[:, :2] @ plane[:2] - plane[2]


def remove_ground(points, margin=GROUND_MARGIN, plane=None):
    """Drop points lower than margin above the ground plane. Returns (points, plane)."""
    plane = fit_ground(points) if plane is None else plane
    return points[height(points, plane) > margin], plane


def voxel_downsample(points, voxel=VOXEL):
    """Keep the first point of each voxel, so t, intensity and lidar_id stay those of a real point."""
    if len(points) == 0:
        return points
    cell = np.floor(points[:, :3] / voxel).astype(np.int64)
    cell -= cell.min(axis=0)
    key = np.ravel_multi_index(cell.T, cell.max(axis=0) + 1)
    return points[np.sort(np.unique(key, return_index=True)[1])]


def clean_scan(points, max_range=MAX_RANGE, voxel=VOXEL):
    """Range + ego crop, ground removal and voxel grid."""
    points, _ = remove_ground(crop_ego(crop_range(points, max_range)))
    return voxel_downsample(points, voxel)


# --- Moving objects: free-space check, then DBSCAN ---
REF_DT = 1.0          # [s]
CELL = 0.5            # [deg] range image cell
MARGIN = 0.3          # [m]
MOVING_RANGE = 40.0   # [m]
MOVING_HEIGHT = (0.15, 2.2)  # [m] above ground
EPS = 0.6             # [m] DBSCAN radius
MIN_POINTS = 10       # DBSCAN min_samples
MAX_SIZE = 4.0        # [m]
MIN_TALL = 0.25       # [m]
MIN_SHARE = 0.7       # moving share of the points in the cluster's box

N_AZ, N_EL = int(360 / CELL), int(180 / CELL)


def direction_cells(xyz, origin):
    """Range image cell (row, column) and range of points seen from origin."""
    d = xyz - origin
    r = np.linalg.norm(d, axis=1)
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    return (((el + 90) / CELL).astype(int).clip(0, N_EL - 1), ((az + 180) / CELL).astype(int) % N_AZ), r


def range_image(xyz, origin):
    """Nearest range over each cell and its 8 neighbours, NaN where empty. xyz: one lidar, ground included."""
    cells, r = direction_cells(xyz, origin)
    image = np.full((N_EL, N_AZ), np.inf)
    np.minimum.at(image, cells, r)
    nearest = minimum_filter(image, 3, mode=("nearest", "wrap"))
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
        found = DBSCAN(eps=EPS, min_samples=MIN_POINTS).fit_predict(xyz[idx, :2])
        for k in range(found.max() + 1):
            i = idx[found == k]
            low, high = xyz[i].min(axis=0), xyz[i].max(axis=0)
            size = high - low
            share = len(i) / np.all((xyz >= low) & (xyz <= high), axis=1).sum()
            if max(size[:2]) > MAX_SIZE or size[2] < MIN_TALL or share < MIN_SHARE:
                continue
            labels[i] = len(rows)
            rows.append((*(low + high)[:2] / 2, len(i), *size, share))
    return pd.DataFrame(rows, columns=["x", "y", "n_pts", "length", "width", "tall", "share"], dtype=float), labels
