"""Moving objects from one radar group: Doppler residual, DBSCAN, then ghost removal.

residual = doppler - A @ [vx, vy, w] is the radial speed over ground (> 0 away from the radar);
|residual| > MIN_SPEED = moving. DBSCAN on (x, y, VR_WEIGHT * residual). Ghost tails behind a close
metal object (same line of sight and Doppler) are cut (cut_tail) or dropped (drop_ghosts).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from infofuse.ego_velocity import design_matrix

MIN_SPEED = 0.3       # [m/s]
MAX_SPEED = 15.0      # [m/s] larger = wrong Doppler
MAX_RANGE = 50.0      # [m]
EPS = 1.2             # [m] DBSCAN radius
VR_WEIGHT = 1.0       # [m per m/s]
MIN_POINTS = 4        # DBSCAN min_samples
MAX_LENGTH = 4.0      # [m] along the line of sight
GHOST_RANGE = 8.0     # [m]
GHOST_ANGLE = 12.0    # [deg]
GHOST_SPEED = 0.6     # [m/s]
SIGMA_XY = 0.3        # [m]
RADAR8_X_ERROR = 0.65 # [m] 0 once calibrated
BEARING_ERROR = 1.5   # [deg] 0 once calibrated


def doppler_residual(pts, ego):
    """Radial speed over ground of each point; ego = (vx, vy, w)."""
    return pts["doppler"] - design_matrix(pts) @ np.asarray(ego, float)


def moving_mask(pts, residual):
    speed = np.abs(residual)
    return (speed > MIN_SPEED) & (speed < MAX_SPEED) & (pts["range"] < MAX_RANGE)


def cluster(xy, residual):
    """DBSCAN label of each moving point, -1 = noise."""
    if len(xy) < MIN_POINTS:
        return np.full(len(xy), -1)
    features = np.c_[xy, VR_WEIGHT * residual]
    return DBSCAN(eps = EPS, min_samples = MIN_POINTS).fit_predict(features)


def cut_tail(distance):
    """Mask of the points within MAX_LENGTH of the near end (10th percentile)."""
    return distance < np.percentile(distance, 10) + MAX_LENGTH


def drop_ghosts(table):
    """Mask of the detections not behind a close one with the same direction and vr."""
    distance = np.hypot(table["x"], table["y"]).to_numpy()
    angle = np.arctan2(table["uy"], table["ux"]).to_numpy()
    vr = table["vr"].to_numpy()
    keep = np.ones(len(table), bool)
    for k in np.flatnonzero(distance < GHOST_RANGE):
        turn = np.abs(np.angle(np.exp(1j * (angle - angle[k]))))
        keep &= ~((distance > distance[k]) & (turn < np.deg2rad(GHOST_ANGLE))
                  & (np.abs(vr - vr[k]) < GHOST_SPEED))
    return keep


def position_cov(x, y, frac_radar8):
    """2x2 covariance of a detection at (x, y), vehicle frame: cluster noise, radar8 x error, bearing error.

    R = SIGMA_XY^2 I + (RADAR8_X_ERROR frac_radar8)^2 ex ex^T + (d BEARING_ERROR)^2 n n^T,
    d = hypot(x, y), ex = [1, 0], n = [-y, x] / d.
    """
    d = max(np.hypot(x, y), 1e-9)
    n = np.array([-y, x]) / d
    ex = np.array([1.0, 0.0])
    return (SIGMA_XY**2 * np.eye(2) + (RADAR8_X_ERROR * frac_radar8)**2 * np.outer(ex, ex)
            + (d * np.deg2rad(BEARING_ERROR))**2 * np.outer(n, n))


def detect(pts, ego):
    """Detections of one radar group, vehicle frame. Returns (table, label per point: row or -1).

    Table: x y (mean), vr (median residual), ux uy (mean direction radar -> object), n_pts, length,
    width (along / across the line of sight), rcs (max), frac_radar8 (share of points from radar8).
    """
    residual = doppler_residual(pts, ego)
    moving = np.flatnonzero(moving_mask(pts, residual))
    xy, labels = pts["xyz"][:, :2], np.full(len(residual), -1)
    found = cluster(xy[moving], residual[moving])
    rows = []
    for k in range(found.max(initial = -1) + 1):
        i = moving[found == k]
        i = i[cut_tail(np.linalg.norm(xy[i], axis = 1))]
        if len(i) < MIN_POINTS:
            continue
        x, y = xy[i].mean(axis = 0)
        ux, uy = pts["dir"][i, :2].mean(axis = 0)
        sight = np.array([x, y]) / np.hypot(x, y)
        across = np.array([-sight[1], sight[0]])
        labels[i] = len(rows)
        rows.append({"x": x, "y": y, "vr": np.median(residual[i]), "ux": ux, "uy": uy,
                     "n_pts": len(i), "length": np.ptp(xy[i] @ sight),
                     "width": np.ptp(xy[i] @ across), "rcs": pts["rcs"][i].max(),
                     "frac_radar8": np.mean(pts["sensor"][i] == 8)})
    columns = ["x", "y", "vr", "ux", "uy", "n_pts", "length", "width", "rcs", "frac_radar8"]
    table = pd.DataFrame(rows, columns = columns, dtype = float)
    keep = drop_ghosts(table)
    new = np.append(np.where(keep, np.cumsum(keep) - 1, -1), -1)    # last entry: label -1 stays -1
    return table[keep].reset_index(drop = True), new[labels]
