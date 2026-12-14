"""Radar ego-velocity (RANSAC) on a synthetic scene. Run: python -m pytest"""
import numpy as np

from infofuse.ego_velocity import ransac_ego


def synthetic_scene(v, w, n_static=300, n_moving=60, seed=1):
    """Static points seen by 4 radars at the car corners, plus a few moving ones."""
    rng = np.random.default_rng(seed)
    corners = np.array([[3.5, 0.8, 0.5], [3.5, -0.8, 0.5], [-0.8, 0.8, 0.5], [-0.8, -0.8, 0.5]])
    origin = corners[rng.integers(0, 4, n_static + n_moving)]
    az = rng.uniform(-np.pi, np.pi, len(origin))
    d = np.c_[np.cos(az), np.sin(az), rng.uniform(-0.1, 0.1, len(az))]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    v_s = np.c_[v[0] - w * origin[:, 1], v[1] + w * origin[:, 0], np.zeros(len(az))]
    doppler = -(d * v_s).sum(axis=1) + rng.normal(0, 0.02, len(az))
    doppler[n_static:] += rng.uniform(1, 4, n_moving) * rng.choice([-1, 1], n_moving)
    return {"dir": d, "origin": origin, "doppler": doppler}


def test_ransac_recovers_motion_and_rejects_moving_points():
    pts = synthetic_scene(v=(1.2, 0.0), w=-0.15)
    f = ransac_ego(pts)
    np.testing.assert_allclose([f["vx"], f["vy"], f["w"]], [1.2, 0.0, -0.15], atol=0.02)
    assert f["inliers"][:300].mean() > 0.95
    assert not f["inliers"][300:].any()


def test_ransac_too_few_points_gives_nan():
    pts = synthetic_scene(v=(1, 0), w=0, n_static=5, n_moving=0)
    assert np.isnan(ransac_ego(pts)["vx"])
