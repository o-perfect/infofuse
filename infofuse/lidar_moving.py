"""Moving objects from the lidar: free-space check against other scans, then DBSCAN.

The lidar has no Doppler, so motion has to be seen by comparing scans. A laser ray that hits
a wall at 20 m proves that everything before the wall is empty. So:
1. Take a point of the current scan and move it to the time of a reference scan (ego poses).
   If the reference scan saw THROUGH that place (its range in that direction is larger than
   the distance of the point + MARGIN), the place was empty then and is occupied now: moving.
2. References: about REF_DT s before and after. The one before is enough for an object that
   approaches or crosses. One that drives away hid its present place behind itself, and only the
   scan after shows that place empty. Using the later scan makes this an offline method
   (REF_DT s of delay).
3. DBSCAN on the moving points: one cluster = one object, position only (no velocity).

A place that the reference scan did not see (hidden, blind sector) is unknown, not moving.
The range image keeps the NEAREST return of each direction, neighbours included: small pose or
calibration errors at the edges of static objects then do not look like motion.

Poses: lidar odometry (lidar_odom.csv), so the lidar clock lag does not enter here.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from sklearn.cluster import DBSCAN

REF_DT = 1.0          # [s] time to the reference scans: a person at 0.7 m/s leaves its place
CELL = 0.5            # [deg] range image cell, azimuth and elevation (point spacing ~0.2 deg)
MARGIN = 0.3          # [m] the reference must see at least this much farther than the point
MAX_RANGE = 40.0      # [m] from the rear axle
HEIGHT = (0.15, 2.2)  # [m] above ground: no ground, no tree crowns
EPS = 0.6             # [m] DBSCAN radius
MIN_POINTS = 10       # DBSCAN min_samples, on the 0.1 m voxel grid
MAX_SIZE = 4.0        # [m] larger clusters are not scooters, people or carts
MIN_TALL = 0.25       # [m] flatter clusters are ground remains
MIN_SHARE = 0.7       # moving share of the points in the cluster's box: an object moves as a whole,
                      # a wrong strip on the edge of a parked car does not

N_AZ, N_EL = int(360 / CELL), int(180 / CELL)


def direction_cells(xyz, origin):
    """Range image cell (row, column) and range of points seen from origin."""
    d = xyz - origin
    r = np.linalg.norm(d, axis = 1)
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    return (((el + 90) / CELL).astype(int).clip(0, N_EL - 1), ((az + 180) / CELL).astype(int) % N_AZ), r


def range_image(xyz, origin):
    """Nearest range per direction over a cell and its 8 neighbours; NaN where the cell is empty.
    xyz: the whole scan of one lidar, ground included (the ground also proves free space)."""
    cells, r = direction_cells(xyz, origin)
    image = np.full((N_EL, N_AZ), np.inf)
    np.minimum.at(image, cells, r)
    nearest = minimum_filter(image, 3, mode = ("nearest", "wrap"))
    return np.where(np.isfinite(image), nearest, np.nan)


def to_reference(xyz, pose, ref_pose):
    """Points from the vehicle frame at pose to the vehicle frame at ref_pose; pose = (x, y, yaw)."""
    a = pose[2] - ref_pose[2]
    c, s = np.cos(a), np.sin(a)
    cr, sr = np.cos(ref_pose[2]), np.sin(ref_pose[2])
    dx, dy = pose[0] - ref_pose[0], pose[1] - ref_pose[1]
    return np.column_stack([c * xyz[:, 0] - s * xyz[:, 1] + cr * dx + sr * dy,
                            s * xyz[:, 0] + c * xyz[:, 1] - sr * dx + cr * dy, xyz[:, 2]])


def seen_through(xyz, images, origins):
    """True where one of the lidars of a reference scan saw past the point (reference frame)."""
    free = np.zeros(len(xyz), bool)
    for image, origin in zip(images, origins):
        cells, r = direction_cells(xyz, origin)
        free |= image[cells] > r + MARGIN        # NaN (not seen) compares False
    return free


def detect(xyz, moving):
    """Cluster the moving points of one scan (vehicle frame).

    Returns (table, labels): x y = middle of the cluster's box, n_pts, length, width (box in vehicle
    axes), tall, share (moving share of the points in the box); labels = row of the table or -1 for each input point.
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
