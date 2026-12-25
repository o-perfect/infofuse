"""Radar ego-velocity (vx, vy, w) from Doppler, all radars together (RANSAC).

A static point seen from a radar at o (vehicle frame) has doppler = -(dx vx + dy vy + w (dy ox - dx oy)),
linear in (vx, vy, w). Inliers = static world, outliers = moving objects.
"""
import numpy as np
import pandas as pd

from infofuse.radar import load_radar_group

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
