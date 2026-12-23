"""Radar ego-velocity from Doppler, all radars together (RANSAC).

Model (planar, vehicle frame at rear axle, x fwd, y left, z up):
for a static point seen by a radar at position o, the radar moves with
    v_s = v + w x o = (vx - w*oy, vy + w*ox, 0)
and the measured Doppler is
    doppler = -dir . v_s
            = -(dx*vx + dy*vy + w*(dy*ox - dx*oy))
which is linear in (vx, vy, w). Sign checked on the data: driving forward
gives vx > 0, i.e. approaching static points have negative Doppler.

Inliers = static world. Outliers = moving objects (input for tracking).
At the rear axle a car does not slide sideways, so vy should be ~0; it is fitted
anyway and serves as a check of the extrinsics (on this sequence |vy| < 0.09 m/s).

The returned cov only reflects Doppler noise (inlier residual std ~0.03 m/s), so
it is far too small for a Kalman filter on its own: it ignores timing between the
radars, the planar model and calibration errors. Inflate it there.

radar8 (RearRight) is left out by default (EGO_RADARS): calibration.json puts it at
x = 1.27 m, but the data say ~0.6 m (RearLeft is at 0.63 m). With so short lever arms
between the radars, w comes from their position differences, so that one wrong x makes
the yaw rate ~20 % too low (total yaw -85 deg with radar8, -115 deg without, lidar ICP
-107 deg; scripts.radar_ablation).
"""
import numpy as np
import pandas as pd

from infofuse.radar import load_radar_group

EGO_RADARS = tuple(f"radar{n}" for n in range(1, 8))    # radar8 left out, see above


def design_matrix(pts: dict) -> np.ndarray:
    """(N, 3) rows so that doppler ~= A @ [vx, vy, w]."""
    d, o = pts["dir"], pts["origin"]
    return -np.c_[d[:, 0], d[:, 1], d[:, 1] * o[:, 0] - d[:, 0] * o[:, 1]]


def ransac_ego(pts: dict, thresh=0.1, n_iter=200, min_inliers=10, rng=None) -> dict:
    """Fit (vx, vy, w) to one radar group.

    thresh: inlier threshold on the Doppler residual (m/s).
    Returns vx, vy, w, cov (3x3, from the inlier residuals, for the Kalman
    filter), sigma (inlier residual std), inliers (bool mask over the points).
    All NaN if there are too few points or inliers.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    A, y = design_matrix(pts), pts["doppler"]
    n = len(y)
    fail = {"vx": np.nan, "vy": np.nan, "w": np.nan, "cov": np.full((3, 3), np.nan),
            "sigma": np.nan, "inliers": np.zeros(n, bool)}
    if n < min_inliers:
        return fail

    # All hypotheses at once: n_iter random triples -> n_iter 3x3 solves.
    idx = np.array([rng.choice(n, 3, replace=False) for _ in range(n_iter)])
    As, ys = A[idx], y[idx]
    ok = np.abs(np.linalg.det(As)) > 1e-6          # skip near-degenerate triples
    if not ok.any():
        return fail
    X = np.linalg.solve(As[ok], ys[ok][..., None])[..., 0]       # (k, 3)
    counts = (np.abs(A @ X.T - y[:, None]) < thresh).sum(axis=0)
    inl = np.abs(A @ X[np.argmax(counts)] - y) < thresh

    # Refit on inliers, then recompute inliers once with the better model.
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
    """Run ransac_ego on every radar group, with the radars in radars. One row per group:
    t, vx, vy, w, speed, sigma, n_pts, n_inl, and std_vx, std_vy, std_w."""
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
