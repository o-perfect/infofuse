"""Multi-object tracking of the radar detections: GNN + linear Kalman filter (CV model).

Frame: the start frame of the ego pose (t, x, y, yaw), an input. Here it comes from the radar
ego-velocity (integrate_ego); the fused ego-motion KF can replace it with no other change.
Tracking only needs the pose relative over a few seconds, so a slow drift of the pose does not hurt.

State of a track: (x, y, vx, vy) over ground, start frame. CV model with white acceleration noise.
Measurement of a detection (infofuse.moving.detect): z = (x, y, vr), with
    vr = ux * vx + uy * vy            (radial speed over ground, u = direction radar -> object)
which is linear in the state once u is rotated into the start frame: a plain KF, no EKF.
Position covariance = Rot(yaw) @ position_cov @ Rot(yaw).T (radar pose errors included).

Every step (one per radar group, also the groups without detections):
1. predict all tracks;
2. gate: squared Mahalanobis distance d2 = nu' S^-1 nu < chi2(3 dof, GATE_PROB);
3. GNN: one detection per track at most, minimum total cost d2 + log det S
   (scipy linear_sum_assignment); a pair outside the gate cannot be chosen;
4. update the assigned tracks; a detection left over starts a tentative track;
5. management: a tentative track is confirmed after M_HITS hits in the last N_SCANS steps and
   dropped if it cannot get there; any track is deleted after T_DELETE s without a hit.
"""
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from infofuse.moving import position_cov

Q_ACC = 1.0            # [m^2/s^3] white acceleration noise density (scooters speed up and turn)
SIGMA_VR = 0.15        # [m/s] radial speed noise of a detection (median over the cluster)
GATE_PROB = 0.99       # gate: chi2 quantile, 3 dof
INIT_SIGMA_VR = 0.3    # [m/s] new track: speed along the line of sight = vr, this uncertain
INIT_SIGMA_ACROSS = 3.0  # [m/s] new track: speed across the line of sight = 0, this uncertain
# Track management, from scripts.radar_tracking (3/5 vs 6/10, 1.5 vs 2.5 s): 6/10 confirms about a
# third of the short ghost tracks of 3/5 and keeps every scooter whole, but confirms the weak person
# (seen in ~40 % of the groups) later. 2.5 s bridges the 2 s gaps of a scooter crossing the line of
# sight (vr ~ 0) and of the cart, 1.5 s splits them.
M_HITS, N_SCANS = 6, 10  # confirm after M_HITS hits in the last N_SCANS steps (20 Hz: 0.5 s)
T_DELETE = 2.5         # [s] delete a track after this long without a hit
NO_GATE = 1e6          # cost of a pair outside the gate


def integrate_ego(ego):
    """Pose (t, x, y, yaw) in the start frame from ego velocities (t, vx, vy, w), vehicle frame."""
    t = ego["t"].to_numpy()
    vx, vy, w = (ego[k].fillna(0.0).to_numpy() for k in ("vx", "vy", "w"))
    yaw = cumulative_trapezoid(w, t, initial = 0)
    c, s = np.cos(yaw), np.sin(yaw)
    x = cumulative_trapezoid(c * vx - s * vy, t, initial = 0)
    y = cumulative_trapezoid(s * vx + c * vy, t, initial = 0)
    return pd.DataFrame({"t": t, "x": x, "y": y, "yaw": yaw})


def pose_at(pose, t):
    """(x, y, yaw) of the ego pose interpolated at time t."""
    yaw = np.unwrap(pose["yaw"].to_numpy())
    return (np.interp(t, pose["t"], pose["x"]), np.interp(t, pose["t"], pose["y"]),
            np.interp(t, pose["t"], yaw))


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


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
    px, py, yaw = ego_pose
    Rz = rot(yaw)
    out = []
    for d in det.itertuples():
        xy = np.array([px, py]) + Rz @ [d.x, d.y]
        u = Rz @ [d.ux, d.uy]
        H = np.zeros((3, 4))
        H[0, 0] = H[1, 1] = 1.0
        H[2, 2:] = u
        R = np.zeros((3, 3))
        R[:2, :2] = Rz @ position_cov(d.x, d.y, d.frac_radar8) @ Rz.T
        R[2, 2] = SIGMA_VR**2
        out.append((np.array([*xy, d.vr]), H, R))
    return out


def new_track(z, H, R):
    """State and covariance of a track started from one measurement."""
    u = H[2, 2:] / np.linalg.norm(H[2, 2:])
    n = np.array([-u[1], u[0]])
    x = np.r_[z[:2], z[2] * u]
    P = np.zeros((4, 4))
    P[:2, :2] = R[:2, :2]
    P[2:, 2:] = INIT_SIGMA_VR**2 * np.outer(u, u) + INIT_SIGMA_ACROSS**2 * np.outer(n, n)
    return x, P


def cost_matrix(tracks, meas):
    """Cost d2 + log det S of every track-measurement pair (NO_GATE outside the gate), and d2."""
    gate = chi2.ppf(GATE_PROB, 3)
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


def update(tr, z, H, R):
    S = H @ tr["P"] @ H.T + R
    K = tr["P"] @ H.T @ np.linalg.inv(S)
    tr["x"] = tr["x"] + K @ (z - H @ tr["x"])
    tr["P"] = (np.eye(4) - K @ H) @ tr["P"]


def run(times, pose, det, m_hits = M_HITS, n_scans = N_SCANS, t_delete = T_DELETE):
    """Track over all step times (one per radar group). det: radar_detections table, its t on
    the same clock as times. Returns one row per track and step: t id x y vx vy sx sy confirmed
    hit d2 (d2 = squared Mahalanobis distance of the assigned detection, NaN without a hit)."""
    det_by_step = dict(iter(det.groupby(np.searchsorted(times, det["t"] - 1e-3))))
    tracks, rows, next_id, t_prev = [], [], 0, times[0]
    for k, t in enumerate(times):
        F, Q = cv_model(t - t_prev)
        for tr in tracks:
            tr["x"], tr["P"] = F @ tr["x"], F @ tr["P"] @ F.T + Q
        meas = to_start_frame(det_by_step.get(k, det.iloc[:0]), pose_at(pose, t))
        assigned = {}
        if tracks and meas:
            cost, d2 = cost_matrix(tracks, meas)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < NO_GATE:
                    assigned[i] = (j, d2[i, j])
        for i, tr in enumerate(tracks):
            hit = i in assigned
            if hit:
                update(tr, *meas[assigned[i][0]])
                tr["t_hit"] = t
            tr["hits"] = (tr["hits"] + [hit])[-n_scans:]
            tr["confirmed"] |= sum(tr["hits"]) >= m_hits
            tr["d2"] = assigned[i][1] if hit else np.nan
        used = {j for j, _ in assigned.values()}
        for j in set(range(len(meas))) - used:
            x, P = new_track(*meas[j])
            tracks.append({"id": next_id, "x": x, "P": P, "hits": [True], "t_hit": t,
                           "confirmed": m_hits <= 1, "d2": np.nan})
            next_id += 1
        tracks = [tr for tr in tracks if t - tr["t_hit"] <= t_delete
                  and (tr["confirmed"] or len(tr["hits"]) < n_scans or sum(tr["hits"]) >= m_hits)]
        for tr in tracks:
            rows.append((t, tr["id"], *tr["x"], *np.sqrt(np.diag(tr["P"])[:2]),
                         tr["confirmed"], tr["t_hit"] == t, tr["d2"]))
        t_prev = t
    return pd.DataFrame(rows, columns = ["t", "id", "x", "y", "vx", "vy", "sx", "sy",
                                         "confirmed", "hit", "d2"])
