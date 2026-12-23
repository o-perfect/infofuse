"""Extended Kalman filter for the planar ego-motion, fusing radar, lidar and GNSS.

State [x, y, yaw, v, w] in the start frame (vehicle frame at the first measurement: origin at the
rear axle, x forward, y left, yaw counter-clockwise), v = forward speed, w = yaw rate. vy is left
out: at the rear axle the car does not slide sideways (radar |vy| < 0.09 m/s).

Why an EKF: radar and lidar measure (v, w) in the car frame, GNSS measures (x, y) in the world,
and x, y move with v cos(yaw), v sin(yaw). Only the prediction is nonlinear; every update is
linear (H picks two state entries).

Motion model CTRV (constant turn rate and velocity = coordinated turn), noise = white
acceleration on v, white angular acceleration on w, and a small random walk on x, y for the
odometry errors the model does not have (speed scale, slip, timing). The model is a Model(f, jacobian, noise)
so another one (e.g. constant velocity) can be passed to run() without changing the loop.

GNSS: positions are east/north, not the start frame. The first GNSS fixes (ALIGN_TIME, ALIGN_DIST)
are only paired with the filter's predicted positions; one rigid transform (fit_rigid_2d) is then
fitted and kept fixed, and every later fix is moved into the start frame and used as an update.
Without radar and lidar there is no start frame: the filter runs in the GNSS frame instead,
starting at the first fix ALIGN_DIST away from the first one.

Yaw is not wrapped (no yaw measurement), so the total turn can be read directly.

Noise values (tuned with radar1-8, all sensors on, lags applied, scripts.fuse_ego; checked again
with radar1-7: mean NIS radar 1.92, lidar 2.09, GNSS 1.64, so kept):
- R radar/lidar: std of the filter innovations (radar v 0.024 m/s, w 0.013 rad/s; lidar v 0.057 m/s,
  w 0.013 rad/s). The reported std_* of radar_ego.csv and lidar_odom.csv are 10-50x smaller.
- SIGMA_A, SIGMA_ALPHA: grid 0.1-0.5 x 0.05-0.3, chosen so radar and lidar mean NIS are near 2
  (1.8, 2.3). The trajectory barely depends on them (end yaw within 0.2 deg over the grid).
- R GNSS 0.3 m: innovation std 0.2-0.3 m.
- SIGMA_POS 0.015 m/sqrt(s): chosen so the GNSS mean NIS is near 2 (all sensors 1.9). Without it
  the filter was overconfident: position std 3-7 cm, because position uncertainty only grew
  through v and yaw, both pinned by the 20 Hz radar. GNSS then corrected ~1 % per fix, so the
  offset left by the alignment (~0.5 m along the track at 25 s) never decayed: GNSS NIS 5.3,
  GNSS ~0.55 m behind the track (now 0.15 m). Tuning SIGMA_A / SIGMA_ALPHA could not show this:
  radar and lidar NIS only see v and w. Not a GNSS problem: time lag checked at the stop, no
  lever arm, and on the straight 45-61 s GNSS, radar and lidar distances agree within 0.6 %.
- The fixed alignment takes the filter's heading at ~25 s as correct, so GNSS cannot remove the
  heading drift built up before it. With radar1-7 the radar turns -115 deg and the lidar -107 deg;
  the fused yaw ends at -113 deg, closer to the radar (smaller R). Which is right cannot be told
  from GNSS here.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd

X, Y, YAW, V, W = range(5)
SENSORS = ("radar", "lidar", "gnss")
ODOMETRY = ("radar", "lidar")       # sensors measuring (v, w)

# === noise ===
SIGMA_A = 0.2                 # [m/s^2] white acceleration on v
SIGMA_ALPHA = 0.1             # [rad/s^2] white angular acceleration on w
SIGMA_POS = 0.015             # [m/sqrt(s)] random walk on x, y: unmodelled odometry error
R_STD = {                     # measurement std per sensor: (v [m/s], w [rad/s]) or (x, y [m])
    "radar": (0.025, 0.012),
    "lidar": (0.055, 0.012),
    "gnss": (0.3, 0.3),
}
P0_STD = (1e-3, 1e-3, 1e-3, 0.1, 0.05)    # start pose defines the frame, car standing
ALIGN_TIME = 3.0              # [s] GNSS fixes used for the alignment only
ALIGN_DIST = 2.0              # [m] and at least this far apart (first to last)
STRAIGHT = 1e-4               # [rad/s] below this |w| the straight-line formulas are used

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
    """Q = G diag(sigma_a^2, sigma_alpha^2) G^T (accelerations constant over dt)
    + sigma_pos^2 dt on x and y."""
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
    return theta, dst.mean(axis=0) - rot(theta) @ src.mean(axis=0)


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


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
    """Filter a time-sorted measurement table (t, sensor, z1, z2), using only the sensors in use.

    Radar/lidar rows: z1 = vx, z2 = w. GNSS rows: z1, z2 = local x, y (east, north).
    Returns one row per measurement: t, sensor, x, y, yaw, v, w, std_*, cov_xy, the innovation
    (inn1, inn2) and nis (NaN when the row was not used as an update, e.g. GNSS fixes during the
    alignment). attrs: frame ('start' or 'gnss') and, once aligned, gnss_theta, gnss_t (GNSS ->
    start frame) and aligned_at.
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
    to_align, aligned = [], attrs["frame"] == "gnss"      # GNSS-only: GNSS frame = filter frame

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
                z = rot(attrs["gnss_theta"]) @ z + attrs["gnss_t"]
            x, P, inn, nis = update(x, P, z, H_POS if sensor == "gnss" else H_VEL, R[sensor])
        rows.append((t, sensor, *x, *np.sqrt(np.diag(P)), P[X, Y], *inn, nis))

    out = pd.DataFrame(rows, columns=["t", "sensor", "x", "y", "yaw", "v", "w",
                                      "std_x", "std_y", "std_yaw", "std_v", "std_w", "cov_xy", "inn1", "inn2", "nis"])
    out.attrs.update(attrs)
    return out
