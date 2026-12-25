"""Lidar odometry: planar point-to-plane ICP between consecutive scans, independent of the radar."""
import numpy as np
from scipy.spatial import cKDTree

from infofuse.geometry import compose, move
from infofuse.lidar_merge import LIDAR_ID, T, VOXEL, clean_scan, merge_scan

MAX_RANGE = 30.0              # [m]
MIN_RANGE = 3.0               # [m]
K_NORMAL = 10                 # neighbours for the PCA normals
MAX_CURVATURE = 0.01          # smallest / sum of PCA eigenvalues
MAX_NORMAL_Z = 0.9            # drop nearly horizontal surfaces
MAX_DIST = (1.0, 0.5, 0.3)    # [m] correspondence distance per stage
STAGE_ITER = 3                # iterations per stage but the last
MAX_ITER = 30
MIN_STEP = 1e-4               # [m, rad]
HUBER = 0.05                  # [m]
INLIER = 0.1                  # [m] for the reported inlier ratio
MIN_CORR = 100                # fewer = failed match


def normals(xyz, k = K_NORMAL):
    """Unit normals and curvature (0 flat, 1/3 scattered) from PCA on the k nearest neighbours."""
    _, idx = cKDTree(xyz).query(xyz, k = k, workers = -1)
    near = xyz[idx] - xyz[idx].mean(axis = 1, keepdims = True)
    values, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near))
    return axes[:, :, 0], values[:, 0] / np.maximum(values.sum(axis = 1), 1e-12)


def prepare(cloud, min_range = MIN_RANGE, max_curvature = MAX_CURVATURE):
    """Clean merged cloud -> dict with xyz, normal, lidar_id, t (Unix s) and KD-tree, ready for icp()."""
    cloud = cloud[np.hypot(cloud[:, 0], cloud[:, 1]) > min_range]
    n, curvature = normals(cloud[:, :3])
    keep = (np.abs(n[:, 2]) < MAX_NORMAL_Z) & (curvature < max_curvature)
    xyz = cloud[keep, :3]
    return {"xyz": xyz, "normal": n[keep], "lidar_id": cloud[keep, LIDAR_ID].astype(int), "t": cloud[keep, T],
            "tree": cKDTree(xyz)}


def load_scan(group, max_range = MAX_RANGE, voxel = VOXEL, min_range = MIN_RANGE):
    """One element of group_lidar() -> prepared scan."""
    return prepare(clean_scan(merge_scan(group), max_range, voxel), min_range)


def match(source, target, motion, max_dist):
    """Nearest neighbours. Returns source indices, moved points, normals and residuals."""
    p = move(source["xyz"], motion)
    d, j = target["tree"].query(p, distance_upper_bound = max_dist, workers = -1)
    i = np.flatnonzero(np.isfinite(d))
    p, n = p[i], target["normal"][j[i]]
    return i, p, n, np.sum(n * (p - target["xyz"][j[i]]), axis = 1)


def normal_equations(p, n, r):
    """Huber weighted J^T J and J^T r. J = d r / d (tx, ty, yaw). Also returns the weights."""
    J = np.column_stack([n[:, 0], n[:, 1], n[:, 1] * p[:, 0] - n[:, 0] * p[:, 1]])
    w = np.minimum(1, HUBER / np.maximum(np.abs(r), 1e-12))
    return J.T @ (w[:, None] * J), J.T @ (w * r), w


def icp(source, target, guess = (0, 0, 0)):
    """Motion (tx, ty, yaw) that moves source onto target, both from prepare()."""
    motion = np.array(guess, float)
    last = len(MAX_DIST) - 1
    for it in range(MAX_ITER):
        stage = min(it // STAGE_ITER, last)
        _, p, n, r = match(source, target, motion, MAX_DIST[stage])
        if len(r) < MIN_CORR:
            break
        H, g, _ = normal_equations(p, n, r)
        delta = -np.linalg.solve(H, g)
        motion = compose(delta, motion)    # delta acts on the already moved points
        if stage == last and np.linalg.norm(delta) < MIN_STEP:
            break
    i, p, n, r = match(source, target, motion, MAX_DIST[last])
    if len(r) < MIN_CORR:
        nan = np.full(3, np.nan)
        return {"motion": nan, "cov": np.full((3, 3), np.nan), "rmse": np.nan, "n_corr": len(r), "inlier_ratio": 0.0,
                "min_eig": 0.0, "n_iter": it + 1, "residual": r, "lidar_id": source["lidar_id"][i]}
    H, _, w = normal_equations(p, n, r)
    sigma2 = np.sum(w * r**2) / (len(r) - 3)
    return {"motion": motion, "cov": sigma2 * np.linalg.inv(H), "rmse": np.sqrt(np.mean(r**2)), "n_corr": len(r),
            "inlier_ratio": np.sum(np.abs(r) < INLIER) / len(source["xyz"]), "min_eig": np.linalg.eigvalsh(H)[0],
            "n_iter": it + 1, "residual": r, "lidar_id": source["lidar_id"][i]}


def scan_time(scan, group):
    """Mean time of the points the ICP uses, in s since the start like group['t']."""
    return group["t"] + scan["t"].mean() - float(group["lidar0"].stem)


def velocities(increments, t):
    """Increments / time step -> (N, 3) vx, vy, w. t has the N + 1 scan times."""
    return np.asarray(increments) / np.diff(t)[:, None]
