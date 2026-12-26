"""EKF for the planar ego-motion: radar and lidar measure (v, w), GNSS measures (x, y).

State [x, y, yaw, v, w] in the start frame (vehicle frame at the first measurement), yaw not wrapped.
Motion model CTRV, noise = white acceleration on v and w plus a random walk on x, y; any Model can be
passed to run(). The first GNSS fixes (ALIGN_TIME, ALIGN_DIST) only fit one rigid GNSS -> start frame
transform, later fixes are updates. GNSS alone runs in the GNSS frame.

The measurement table for run() comes from load_measurements(): radar, lidar and GNSS in one time-sorted
table, times in s since the first build_index() measurement, LAG puts lidar and GNSS on the radar clock.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd

from infofuse.geometry import rot2d
from infofuse.gnss import load_gnss_local
from infofuse.paths import DATA, KF_FUSED, LIDAR_ODOM, RADAR_EGO
from infofuse.sync import build_index


X, Y, YAW, V, W = range(5)
SENSORS = ("radar", "lidar", "gnss")
ODOMETRY = ("radar", "lidar")       # sensors measuring (v, w)

SIGMA_A = 0.2                 # [m/s^2]
SIGMA_ALPHA = 0.1             # [rad/s^2]
SIGMA_POS = 0.015             # [m/sqrt(s)]
R_STD = {                     # (v [m/s], w [rad/s]) or (x, y [m])
    "radar": (0.025, 0.012),
    "lidar": (0.055, 0.012),
    "gnss": (0.3, 0.3),
}
P0_STD = (1e-3, 1e-3, 1e-3, 0.1, 0.05)
ALIGN_TIME = 3.0              # [s]
ALIGN_DIST = 2.0              # [m]
STRAIGHT = 1e-4               # [rad/s] straight-line formulas below this |w|

H_VEL = np.eye(5)[[V, W]]
H_POS = np.eye(5)[[X, Y]]


class Model(NamedTuple):
    f: callable           # (x, dt) -> predicted x
    jacobian: callable    # (x, dt) -> df/dx
    noise: callable       # (x, dt) -> Q


def ctrv_f(x, dt):
    px, py, yaw, v, w = x
    if abs(w) < STRAIGHT:
        px, py = px + v * np.cos(yaw) * dt, py + v * np.sin(yaw) * dt
    else:
        px = px + v / w * (np.sin(yaw + w * dt) - np.sin(yaw))
        py = py + v / w * (np.cos(yaw) - np.cos(yaw + w * dt))
    return np.array([px, py, yaw + w * dt, v, w])


def ctrv_jacobian(x, dt):
    _, _, yaw, v, w = x
    s0, c0 = np.sin(yaw), np.cos(yaw)
    F = np.eye(5)
    F[YAW, W] = dt
    if abs(w) < STRAIGHT:
        F[X, YAW:] = -v * s0 * dt, c0 * dt, -v * s0 * dt**2 / 2
        F[Y, YAW:] = v * c0 * dt, s0 * dt, v * c0 * dt**2 / 2
    else:
        s1, c1 = np.sin(yaw + w * dt), np.cos(yaw + w * dt)
        F[X, YAW:] = v / w * (c1 - c0), (s1 - s0) / w, v * c1 * dt / w - v * (s1 - s0) / w**2
        F[Y, YAW:] = v / w * (s1 - s0), (c0 - c1) / w, v * s1 * dt / w - v * (c0 - c1) / w**2
    return F


def ctrv_noise(x, dt, sigma_a=SIGMA_A, sigma_alpha=SIGMA_ALPHA, sigma_pos=SIGMA_POS):
    """Q = G diag(sigma_a^2, sigma_alpha^2) G^T + sigma_pos^2 dt on x and y."""
    c, s = np.cos(x[YAW]), np.sin(x[YAW])
    G = np.array([[dt**2 / 2 * c, 0], [dt**2 / 2 * s, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
    Q = G @ np.diag([sigma_a**2, sigma_alpha**2]) @ G.T
    Q[X, X] += sigma_pos**2 * dt
    Q[Y, Y] += sigma_pos**2 * dt
    return Q


CTRV = Model(ctrv_f, ctrv_jacobian, ctrv_noise)


def predict(x, P, dt, model=CTRV):
    F = model.jacobian(x, dt)
    return model.f(x, dt), F @ P @ F.T + model.noise(x, dt)


def update(x, P, z, H, R):
    """Linear update, Joseph form. Returns x, P, innovation, NIS."""
    y = z - H @ x
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    I_KH = np.eye(len(x)) - K @ H
    return x + K @ y, I_KH @ P @ I_KH.T + K @ R @ K.T, y, float(y @ np.linalg.solve(S, y))


def fit_rigid_2d(src, dst):
    """Rotation angle and translation so that dst ~= R(theta) @ src + t (least squares, Kabsch)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    a, b = src - src.mean(axis=0), dst - dst.mean(axis=0)
    H = a.T @ b
    theta = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    return theta, dst.mean(axis=0) - rot2d(theta) @ src.mean(axis=0)


def _gnss_start(gnss, r_std):
    """GNSS-only start: first fix ALIGN_DIST away from the first one. Returns (index, x, P)."""
    xy, t = gnss[["z1", "z2"]].to_numpy(), gnss["t"].to_numpy()
    far = np.flatnonzero(np.hypot(*(xy - xy[0]).T) >= ALIGN_DIST)
    if not len(far):
        raise ValueError("GNSS never moves ALIGN_DIST, cannot start a GNSS-only filter")
    j = far[0]
    d = xy[j] - xy[0]
    x = np.array([xy[j, 0], xy[j, 1], np.arctan2(d[1], d[0]), np.hypot(*d) / (t[j] - t[0]), 0.0])
    return j, x, np.diag(np.square([r_std["gnss"][0], r_std["gnss"][1], 0.3, 0.5, 0.1]))


def run(meas, use=SENSORS, model=CTRV, r_std=R_STD):
    """Filter a measurement table (t, sensor, z1, z2) with the sensors in use.

    z1, z2 = (vx, w) for radar/lidar, local (x, y) for GNSS. Returns one row per measurement: t, sensor,
    state, std_*, cov_xy, inn1, inn2 and nis (NaN if the row was no update). attrs: frame ('start' or
    'gnss') and, once aligned, gnss_theta, gnss_t (GNSS -> start frame), aligned_at.
    """
    use = set(use)
    if not use or not use <= set(SENSORS):
        raise ValueError(f"use must be a non-empty subset of {SENSORS}, got {use}")
    meas = meas[meas["sensor"].isin(use)].sort_values("t", kind="stable").reset_index(drop=True)
    R = {s: np.diag(np.square(r_std[s])) for s in use}
    attrs = {"frame": "start" if use & set(ODOMETRY) else "gnss"}

    if attrs["frame"] == "start":
        start, x, P = 0, np.zeros(5), np.diag(np.square(P0_STD))
    else:
        start, x, P = _gnss_start(meas, r_std)
    t_prev = meas["t"].iloc[start]
    to_align, aligned = [], attrs["frame"] == "gnss"

    rows = []
    for t, sensor, z1, z2 in meas[["t", "sensor", "z1", "z2"]].iloc[start + 1:].itertuples(index=False):
        x, P = predict(x, P, t - t_prev, model)
        t_prev, z, inn, nis = t, np.array([z1, z2]), np.full(2, np.nan), np.nan
        if sensor == "gnss" and not aligned:
            to_align.append((t, z1, z2, x[X], x[Y]))
            a = np.array(to_align)
            if a[-1, 0] - a[0, 0] >= ALIGN_TIME and np.hypot(*(a[-1, 1:3] - a[0, 1:3])) >= ALIGN_DIST:
                theta, shift = fit_rigid_2d(a[:, 1:3], a[:, 3:5])
                attrs.update(gnss_theta=theta, gnss_t=shift, aligned_at=t)
                aligned = True
        else:
            if sensor == "gnss" and attrs["frame"] == "start":
                z = rot2d(attrs["gnss_theta"]) @ z + attrs["gnss_t"]
            x, P, inn, nis = update(x, P, z, H_POS if sensor == "gnss" else H_VEL, R[sensor])
        rows.append((t, sensor, *x, *np.sqrt(np.diag(P)), P[X, Y], *inn, nis))

    out = pd.DataFrame(rows, columns=["t", "sensor", "x", "y", "yaw", "v", "w",
                                      "std_x", "std_y", "std_yaw", "std_v", "std_w", "cov_xy", "inn1", "inn2", "nis"])
    out.attrs.update(attrs)
    return out


# --- Measurements ---
LAG = {"radar": 0.0, "lidar": 0.14, "gnss": 0.36}    # [s] subtracted from the sensor's t
COLUMNS = ["t", "sensor", "z1", "z2"]


def lidar_time(odom, lags=True):
    """Time the lidar ICP velocities refer to (t_mid, else t), on the radar clock if lags."""
    t = odom["t_mid"].fillna(odom["t"]) if "t_mid" in odom else odom["t"]
    return t - LAG["lidar"] if lags else t


def velocity_rows(df, sensor, t_col="t"):
    """Rows (t, sensor, vx, w) from an ego-velocity table, failed fits dropped."""
    df = df.dropna(subset=[t_col, "vx", "w"])
    return pd.DataFrame({"t": df[t_col].to_numpy(), "sensor": sensor,
                         "z1": df["vx"].to_numpy(), "z2": df["w"].to_numpy()})


def gnss_rows(gnss, t0_ns):
    """Rows (t, 'gnss', x, y) from load_gnss_local(), t in s since t0_ns."""
    return pd.DataFrame({"t": (gnss["t_ns"].to_numpy() - t0_ns) / 1e9, "sensor": "gnss",
                         "z1": gnss["x"].to_numpy(), "z2": gnss["y"].to_numpy()})


def merge(parts, lags=True):
    """Concatenate sensor tables, subtract LAG if lags, sort by time (stable)."""
    meas = pd.concat(parts, ignore_index=True)[COLUMNS]
    if lags:
        meas["t"] = meas["t"] - meas["sensor"].map(LAG).fillna(0.0)
    return meas.sort_values("t", kind="stable").reset_index(drop=True)


def load_measurements(lags=True, data_dir=DATA, radar=RADAR_EGO, lidar=LIDAR_ODOM):
    """All three sensors, from radar_ego.csv and lidar_odom.csv."""
    lidar_df = pd.read_csv(lidar)
    t0_ns = int(build_index(data_dir)["t_ns"].iloc[0])
    parts = [velocity_rows(pd.read_csv(radar), "radar"),
             velocity_rows(lidar_df, "lidar", "t_mid" if "t_mid" in lidar_df else "t"),
             gnss_rows(load_gnss_local(data_dir), t0_ns)]
    return merge(parts, lags)


def load_pose(path=KF_FUSED):
    """Ego pose (t, x, y, yaw) from a saved run() table (scripts.fuse_ego), the last row of each time."""
    return pd.read_csv(path)[["t", "x", "y", "yaw"]].drop_duplicates("t", keep="last")
