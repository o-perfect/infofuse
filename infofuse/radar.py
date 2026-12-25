"""Radar: loading in the vehicle frame, ego-velocity from Doppler, moving objects.

Ego-velocity: a static point seen from a radar at o (vehicle frame) has
doppler = -(dx vx + dy vy + w (dy ox - dx oy)), linear in (vx, vy, w); RANSAC over all radars together,
inliers = static world. Moving objects: residual = doppler - A @ [vx, vy, w] is the radial speed over
ground (> 0 away from the radar); |residual| > MIN_SPEED = moving, DBSCAN on (x, y, VR_WEIGHT * residual).
Ghost tails behind a close metal object (same line of sight and Doppler) are cut (cut_tail) or dropped
(drop_ghosts).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from infofuse.geometry import sensor_to_vehicle, transform_points
from infofuse.paths import CALIBRATION


# --- Loading ---
# folder name -> calibration name (calibration PDF)
RADAR_NAMES = {
    "radar1": "RadarFrontLeft",
    "radar2": "RadarLeftFront",
    "radar3": "RadarLeftRear",
    "radar4": "RadarRearLeft",
    "radar5": "RadarFrontRight",
    "radar6": "RadarRightFront",
    "radar7": "RadarRightRear",
    "radar8": "RadarRearRight",
}


def radar_extrinsics(path=CALIBRATION) -> dict:
    """{'radar1': 4x4 sensor -> vehicle, ...} using the folder names."""
    return {folder: sensor_to_vehicle("radar", name, path) for folder, name in RADAR_NAMES.items()}


def read_pcd_ascii(path) -> np.ndarray:
    """(N, n_fields) float array from an ASCII .pcd. Empty files give (0, n_fields)."""
    with open(path) as f:
        n_fields = 0
        for line in f:
            if line.startswith("FIELDS"):
                n_fields = len(line.split()) - 1
            if line.startswith("DATA"):
                if line.split()[1] != "ascii":
                    raise ValueError(f"{path}: not ASCII")
                break
        body = f.read()
    if not body.strip():
        return np.empty((0, n_fields))
    return np.loadtxt(body.splitlines(), ndmin=2)


def to_vehicle(points: np.ndarray, T: np.ndarray) -> dict:
    """One radar scan (x y z rcs doppler) -> xyz, dir (unit radar -> point), doppler, rcs, range; vehicle frame."""
    p = points[:, :3]
    rng = np.linalg.norm(p, axis=1)
    unit = p / np.maximum(rng, 1e-9)[:, None]
    return {
        "xyz": transform_points(T, p),
        "dir": unit @ T[:3, :3].T,
        "doppler": points[:, 4],
        "rcs": points[:, 3],
        "range": rng,
    }


def load_radar_group(group: dict, extr: dict, radars=None) -> dict:
    """The radars of one group_radar() group in one point set (default all 8, missing ones skipped).

    Same arrays as to_vehicle(), plus sensor (radar number) and origin (radar position) per point.
    """
    parts = []
    for folder in sorted(RADAR_NAMES if radars is None else radars):
        if folder not in group:
            continue
        T = extr[folder]
        scan = to_vehicle(read_pcd_ascii(group[folder]), T)
        n = len(scan["doppler"])
        scan["sensor"] = np.full(n, int(folder[5:]))
        scan["origin"] = np.tile(T[:3, 3], (n, 1))
        parts.append(scan)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# --- Ego-velocity (RANSAC on Doppler) ---
EGO_RADARS = tuple(f"radar{n}" for n in range(1, 8))    # radar8 left out: wrong x in calibration.json


def design_matrix(pts: dict) -> np.ndarray:
    """(N, 3) rows so that doppler ~= A @ [vx, vy, w]."""
    d, o = pts["dir"], pts["origin"]
    return -np.c_[d[:, 0], d[:, 1], d[:, 1] * o[:, 0] - d[:, 0] * o[:, 1]]


def ransac_ego(pts: dict, thresh=0.1, n_iter=200, min_inliers=10, rng=None) -> dict:
    """Fit (vx, vy, w) to one radar group, thresh = inlier Doppler residual [m/s].

    Returns vx, vy, w, cov (from the inlier residuals), sigma, inliers (mask). NaN if too few inliers.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    A, y = design_matrix(pts), pts["doppler"]
    n = len(y)
    fail = {"vx": np.nan, "vy": np.nan, "w": np.nan, "cov": np.full((3, 3), np.nan),
            "sigma": np.nan, "inliers": np.zeros(n, bool)}
    if n < min_inliers:
        return fail

    # all hypotheses at once: n_iter random triples -> n_iter 3x3 solves
    idx = np.array([rng.choice(n, 3, replace=False) for _ in range(n_iter)])
    As, ys = A[idx], y[idx]
    ok = np.abs(np.linalg.det(As)) > 1e-6          # skip near-degenerate triples
    if not ok.any():
        return fail
    X = np.linalg.solve(As[ok], ys[ok][..., None])[..., 0]       # (k, 3)
    counts = (np.abs(A @ X.T - y[:, None]) < thresh).sum(axis=0)
    inl = np.abs(A @ X[np.argmax(counts)] - y) < thresh

    # refit on the inliers, twice
    for _ in range(2):
        if inl.sum() < min_inliers:
            return fail
        x = np.linalg.lstsq(A[inl], y[inl], rcond=None)[0]
        inl = np.abs(A @ x - y) < thresh

    if inl.sum() < min_inliers:
        return fail
    r = y[inl] - A[inl] @ x
    sigma = np.sqrt(r @ r / max(inl.sum() - 3, 1))
    cov = sigma**2 * np.linalg.inv(A[inl].T @ A[inl])
    return {"vx": x[0], "vy": x[1], "w": x[2], "cov": cov, "sigma": sigma, "inliers": inl}


def estimate_all(groups: list, extr: dict, radars=EGO_RADARS, **kw) -> pd.DataFrame:
    """ransac_ego on every radar group. One row per group: t vx vy w speed sigma n_pts n_inl std_*."""
    rows = []
    for g in groups:
        pts = load_radar_group(g, extr, radars)
        f = ransac_ego(pts, **kw)
        sd = np.sqrt(np.diag(f["cov"]))
        rows.append({"t": g["t"], "vx": f["vx"], "vy": f["vy"], "w": f["w"],
                     "sigma": f["sigma"], "n_pts": len(pts["doppler"]),
                     "n_inl": int(f["inliers"].sum()),
                     "std_vx": sd[0], "std_vy": sd[1], "std_w": sd[2]})
    df = pd.DataFrame(rows)
    df["speed"] = np.hypot(df["vx"], df["vy"])
    return df


# --- Moving objects ---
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
    return DBSCAN(eps=EPS, min_samples=MIN_POINTS).fit_predict(features)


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
    for k in range(found.max(initial=-1) + 1):
        i = moving[found == k]
        i = i[cut_tail(np.linalg.norm(xy[i], axis=1))]
        if len(i) < MIN_POINTS:
            continue
        x, y = xy[i].mean(axis=0)
        ux, uy = pts["dir"][i, :2].mean(axis=0)
        sight = np.array([x, y]) / np.hypot(x, y)
        across = np.array([-sight[1], sight[0]])
        labels[i] = len(rows)
        rows.append({"x": x, "y": y, "vr": np.median(residual[i]), "ux": ux, "uy": uy,
                     "n_pts": len(i), "length": np.ptp(xy[i] @ sight),
                     "width": np.ptp(xy[i] @ across), "rcs": pts["rcs"][i].max(),
                     "frac_radar8": np.mean(pts["sensor"][i] == 8)})
    columns = ["x", "y", "vr", "ux", "uy", "n_pts", "length", "width", "rcs", "frac_radar8"]
    table = pd.DataFrame(rows, columns=columns, dtype=float)
    keep = drop_ghosts(table)
    new = np.append(np.where(keep, np.cumsum(keep) - 1, -1), -1)    # last entry: label -1 stays -1
    return table[keep].reset_index(drop=True), new[labels]
