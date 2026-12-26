"""Multi-object tracking of radar and lidar detections: GNN + linear KF (CV model), ego start frame.

Track state (x, y, vx, vy) over ground. Radar z = (x, y, vr) with vr = ux vx + uy vy, linear once u is
rotated into the start frame; lidar z = (x, y). Radar and lidar are updated one after the other.
Each step: predict; gate on d2 < chi2(GATE_PROB); GNN on cost d2 + log det S; update; a leftover
detection starts a track unless within BIRTH_GAP of a confirmed one. A track is confirmed after M_HITS
hits in T_CONFIRM s once it has moved MIN_MOVE, and deleted after T_DELETE s without a hit.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from infofuse.geometry import pose_at, rot2d, to_world
from infofuse.kf import update
from infofuse.radar import position_cov

Q_ACC = 1.0              # [m^2/s^3] white acceleration density
SIGMA_VR = 0.15          # [m/s]
SIGMA_LIDAR = 0.3        # [m]
GATE_PROB = 0.99
INIT_SIGMA_VR = 0.3      # [m/s] new track, along the line of sight
INIT_SIGMA_ACROSS = 3.0  # [m/s] new track, across it (lidar: both axes)
M_HITS, T_CONFIRM = 8, 1.0    # hits, [s]
MIN_MOVE = 1.0           # [m]
BIRTH_GAP = 3.0          # [m]
T_DELETE = 2.5           # [s]
NO_GATE = 1e6            # cost of a pair outside the gate


def cv_model(dt):
    """Transition F and process noise Q of the CV model, state (x, y, vx, vy)."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = Q_ACC * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q
    Q[np.ix_([1, 3], [1, 3])] = q
    return F, Q


def to_start_frame(det, ego_pose):
    """Measurements of one group's detections in the start frame: list of (z, H, R)."""
    Rz = rot2d(ego_pose[2])
    out = []
    for d in det.itertuples():
        xy = to_world(ego_pose, d.x, d.y)
        u = Rz @ [d.ux, d.uy]
        H = np.zeros((3, 4))
        H[0, 0] = H[1, 1] = 1.0
        H[2, 2:] = u
        R = np.zeros((3, 3))
        R[:2, :2] = Rz @ position_cov(d.x, d.y, d.frac_radar8) @ Rz.T
        # cluster mean anywhere along the object: uniform, L^2 / 12
        sight = u / np.linalg.norm(u)
        R[:2, :2] += d.length**2 / 12 * np.outer(sight, sight)
        R[2, 2] = SIGMA_VR**2
        out.append((np.array([*xy, d.vr]), H, R))
    return out


def lidar_to_start_frame(det, ego_pose):
    """Measurements of one lidar scan's detections in the start frame: list of (z, H, R)."""
    H, R = np.eye(2, 4), SIGMA_LIDAR**2 * np.eye(2)
    return [(np.array(to_world(ego_pose, d.x, d.y)), H, R) for d in det.itertuples()]


def new_track(z, H, R):
    """State and covariance of a track started from one measurement."""
    if len(z) == 2:      # lidar
        P = np.diag([0.0, 0.0, INIT_SIGMA_ACROSS**2, INIT_SIGMA_ACROSS**2])
        P[:2, :2] = R
        return np.r_[z, 0.0, 0.0], P
    u = H[2, 2:] / np.linalg.norm(H[2, 2:])
    n = np.array([-u[1], u[0]])
    x = np.r_[z[:2], z[2] * u]
    P = np.zeros((4, 4))
    P[:2, :2] = R[:2, :2]
    P[2:, 2:] = INIT_SIGMA_VR**2 * np.outer(u, u) + INIT_SIGMA_ACROSS**2 * np.outer(n, n)
    return x, P


def cost_matrix(tracks, meas):
    """Cost d2 + log det S of every track-measurement pair (NO_GATE outside the gate), and d2."""
    gate = chi2.ppf(GATE_PROB, len(meas[0][0]))
    cost = np.full((len(tracks), len(meas)), NO_GATE)
    d2 = np.full_like(cost, np.inf)
    for i, tr in enumerate(tracks):
        for j, (z, H, R) in enumerate(meas):
            S = H @ tr["P"] @ H.T + R
            nu = z - H @ tr["x"]
            d2[i, j] = nu @ np.linalg.solve(S, nu)
            if d2[i, j] < gate:
                cost[i, j] = d2[i, j] + np.log(np.linalg.det(S))
    return cost, d2


def by_step(times, det):
    """{step number: detections of that step}."""
    return dict(iter(det.groupby(np.searchsorted(times, det["t"] - 1e-3))))


def confirmed_part(tracks):
    """Rows of the confirmed tracks up to their last hit (no coasting tail)."""
    last_hit = tracks[tracks["hit"]].groupby("id")["t"].max()
    return tracks[tracks["confirmed"] & (tracks["t"] <= tracks["id"].map(last_hit))]


def track_spans(tracks):
    """Per confirmed track id: first and last confirmed hit (min, max) and duration, longest first."""
    span = tracks[tracks["confirmed"] & tracks["hit"]].groupby("id")["t"].agg(["min", "max"])
    span["duration"] = span["max"] - span["min"]
    return span.sort_values("duration", ascending=False)


def run(times, pose, det, m_hits=M_HITS, t_confirm=T_CONFIRM, t_delete=T_DELETE,
        lidar_times=(), lidar_det=None):
    """Track over the radar step times, plus the lidar ones if lidar_det is given (all on the radar clock).

    Returns one row per track and step: t id x y vx vy sx sy confirmed hit d2 sensor
    (d2 of the assigned detection, NaN without a hit).
    """
    steps = [(t, "radar", k) for k, t in enumerate(times)]
    tables, convert = {"radar": by_step(times, det)}, {"radar": to_start_frame, "lidar": lidar_to_start_frame}
    if lidar_det is not None:
        steps = sorted(steps + [(t, "lidar", k) for k, t in enumerate(lidar_times)])
        tables["lidar"] = by_step(lidar_times, lidar_det)
    tracks, rows, next_id, t_prev = [], [], 0, steps[0][0]
    for t, sensor, k in steps:
        F, Q = cv_model(t - t_prev)
        for tr in tracks:
            tr["x"], tr["P"] = F @ tr["x"], F @ tr["P"] @ F.T + Q
        found = tables[sensor].get(k)
        meas = [] if found is None else convert[sensor](found, pose_at(pose, t))
        assigned = {}
        if tracks and meas:
            cost, d2 = cost_matrix(tracks, meas)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < NO_GATE:
                    assigned[i] = (j, d2[i, j])
        for i, tr in enumerate(tracks):
            hit = i in assigned
            if hit:
                tr["x"], tr["P"], _, _ = update(tr["x"], tr["P"], *meas[assigned[i][0]])
                tr["t_hit"] = t
            tr["hits"] = [h for h in tr["hits"] + [t] * hit if h > t - t_confirm]
            moved = np.hypot(*(tr["x"][:2] - tr["start"])) >= MIN_MOVE
            tr["confirmed"] |= bool(len(tr["hits"]) >= m_hits and moved)
            tr["d2"] = assigned[i][1] if hit else np.nan
        used = {j for j, _ in assigned.values()}
        for j in set(range(len(meas))) - used:
            x, P = new_track(*meas[j])
            if any(tr["confirmed"] and np.hypot(*(tr["x"][:2] - x[:2])) < BIRTH_GAP for tr in tracks):
                continue
            tracks.append({"id": next_id, "x": x, "P": P, "start": x[:2], "t_start": t, "hits": [t],
                           "t_hit": t, "confirmed": False, "d2": np.nan})
            next_id += 1
        tracks = [tr for tr in tracks if t - tr["t_hit"] <= t_delete and (
            tr["confirmed"] or t - tr["t_start"] < t_confirm or len(tr["hits"]) >= m_hits)]
        for tr in tracks:
            rows.append((t, tr["id"], *tr["x"], *np.sqrt(np.diag(tr["P"])[:2]),
                         tr["confirmed"], tr["t_hit"] == t, tr["d2"], sensor))
        t_prev = t
    return pd.DataFrame(rows, columns=["t", "id", "x", "y", "vx", "vy", "sx", "sy",
                                         "confirmed", "hit", "d2", "sensor"])
