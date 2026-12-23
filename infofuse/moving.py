"""Moving objects from one radar group: Doppler residual, then DBSCAN.

1. A static point must show the Doppler predicted by the ego-motion (ego_velocity.py).
   residual = doppler - A @ [vx, vy, w]  is what the ego-motion does not explain. It is the
   radial speed of the point over ground: > 0 moving away from that radar, < 0 approaching.
   |residual| > MIN_SPEED = moving. An object moving across the line of sight has
   residual ~0 and is missed for a few scans: the tracker has to bridge that.
2. DBSCAN on (x, y, VR_WEIGHT * residual): points of one object are close and share the
   radial speed. Single wrong points (most of the clutter) become noise.
3. A large metal object close to the car (the cart at 7-19 s) also gives a tail of ghost
   points behind it on the same line of sight, up to 50 m long, same Doppler. Two steps:
   keep only the nearest MAX_LENGTH metres of a cluster (cut_tail), then drop the clusters
   behind a close one on the same line and with the same radial speed (drop_ghosts).

Radars: all 8, while the ego-velocity uses radar1-7. radar8 is the only one that sees well
behind the car. Its wrong x in calibration.json (~0.65 m) shifts its points by that much
in x, but changes the residual by at most ~0.1 m/s (in the turn), below MIN_SPEED.

Radar pose errors in the measurement covariance (position_cov). The radar poses in
calibration.json are used as they are, with two known errors: radar8's x (RADAR8_X_ERROR) and the
mounting yaw of the radars (BEARING_ERROR). Both are CONSTANT errors, treated here as noise: the
larger covariance keeps the tracker from trusting a detection too much, but it does not remove
the shift. With calibrated radar poses both error constants go to 0.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from infofuse.ego_velocity import design_matrix

MIN_SPEED = 0.3       # [m/s] static residual: std ~0.03, RANSAC threshold 0.1
MAX_SPEED = 15.0      # [m/s] larger residuals are wrong Doppler values (up to 100 m/s)
MAX_RANGE = 50.0      # [m] from the radar
EPS = 1.2             # [m] DBSCAN radius
VR_WEIGHT = 1.0       # [m per m/s] 1 m/s of radial speed difference counts as 1 m
MIN_POINTS = 4        # DBSCAN min_samples, the point itself included
MAX_LENGTH = 4.0      # [m] kept cluster depth along the line of sight
GHOST_RANGE = 8.0   # [m] only an object closer than this makes ghosts
GHOST_ANGLE = 12.0    # [deg] same line of sight
GHOST_SPEED = 0.6     # [m/s] same radial speed

# Measurement covariance of a detection position (position_cov)
SIGMA_XY = 0.3        # [m] position noise of a cluster: starting value, tune with the NIS in the tracker
RADAR8_X_ERROR = 0.65 # [m] radar8 x in calibration.json: 1.27 m instead of ~0.62 m (0 once calibrated)
BEARING_ERROR = 1.5   # [deg] radar mounting yaw errors, estimated up to ~2.2 deg (0 once calibrated)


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
    """Mask of the points within MAX_LENGTH of the near end (10th percentile: robust to one stray point)."""
    return distance < np.percentile(distance, 10) + MAX_LENGTH


def drop_ghosts(table):
    """Mask of the detections to keep: not behind a close one with the same direction and vr."""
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
    """2x2 covariance of a detection at (x, y), vehicle frame at the detection time.

    R = SIGMA_XY^2 I                                  cluster noise
      + (RADAR8_X_ERROR * frac_radar8)^2 ex ex^T      radar8 points shifted along x
      + (d * BEARING_ERROR)^2 n n^T                    mounting yaw: shift across the line of sight
    with d = hypot(x, y), ex = [1, 0], n = [-y, x] / d. frac_radar8 = share of the cluster's points
    from radar8 (detect table). The tracker rotates it into the start frame:
    Rot(yaw) @ R @ Rot(yaw).T.
    """
    d = max(np.hypot(x, y), 1e-9)
    n = np.array([-y, x]) / d
    ex = np.array([1.0, 0.0])
    return (SIGMA_XY**2 * np.eye(2) + (RADAR8_X_ERROR * frac_radar8)**2 * np.outer(ex, ex)
            + (d * np.deg2rad(BEARING_ERROR))**2 * np.outer(n, n))


def detect(pts, ego):
    """Detections of one radar group, vehicle frame. Returns (table, point labels).

    Table: x y (mean), vr (median residual), ux uy (mean direction radar -> object, so that
    vr ~= ux * v_x + uy * v_y for the object velocity over ground, vehicle axes), n_pts,
    length, width (extent along / across the line of sight from the car), rcs (max),
    frac_radar8 (share of the points from radar8, for position_cov).
    Labels: one per input point, row of the table or -1.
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
