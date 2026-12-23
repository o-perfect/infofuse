import numpy as np

from infofuse.ego_velocity import design_matrix
from infofuse.moving import detect

EGO = np.array([0.8, 0.0, -0.1])
ORIGIN = np.array([1.4, 0.2, 0.8])


def scene(objects, n_static = 200, seed = 0):
    """Static points plus objects = [(xy, velocity, n_points, spread)], one radar at ORIGIN."""
    rng = np.random.default_rng(seed)
    xyz = [np.c_[rng.uniform(5, 40, n_static), rng.uniform(-20, 20, n_static), rng.uniform(0, 2, n_static)]]
    vel = [np.zeros((n_static, 3))]
    for xy, v, n, spread in objects:
        xyz.append(np.c_[np.add(xy, rng.uniform(-spread, spread, (n, 2))), np.full(n, 0.8)])
        vel.append(np.tile([*v, 0.0], (n, 1)))
    xyz, vel = np.vstack(xyz), np.vstack(vel)
    ray = xyz - ORIGIN
    rng_m = np.linalg.norm(ray, axis = 1)
    pts = {"xyz": xyz, "dir": ray / rng_m[:, None], "range": rng_m, "rcs": np.zeros(len(xyz)),
           "origin": np.tile(ORIGIN, (len(xyz), 1))}
    pts["doppler"] = design_matrix(pts) @ EGO + (pts["dir"] * vel).sum(axis = 1) + rng.normal(0, 0.03, len(xyz))
    return pts


def test_static_scene_has_no_detections():
    table, labels = detect(scene([]), EGO)
    assert len(table) == 0 and (labels == -1).all()


def test_two_objects_position_and_radial_speed():
    pts = scene([((10, 3), (3.0, 0.0), 10, 0.4), ((20, -8), (-4.0, 0.0), 8, 0.4)])
    table, labels = detect(pts, EGO)
    assert len(table) == 2
    table = table.sort_values("x")
    np.testing.assert_allclose(table[["x", "y"]], [[10, 3], [20, -8]], atol = 0.4)
    np.testing.assert_allclose(table["vr"], table["ux"] * [3.0, -4.0], atol = 0.1)
    assert (labels[:200] == -1).all() and (labels[200:] >= 0).all()


def test_ghost_tail_behind_close_object_is_dropped():
    near = np.array([5.0, 0.2])
    tail = [(near + [d, 0], (2.0, 0.0), 6, 0.3) for d in (10, 20, 30)]
    table, labels = detect(scene([(near, (2.0, 0.0), 12, 0.4)] + tail), EGO)
    assert len(table) == 1
    np.testing.assert_allclose(table[["x", "y"]].iloc[0], near, atol = 0.4)
    assert set(labels[200:212]) == {0} and (labels[212:] == -1).all()


def test_object_behind_with_other_speed_is_kept():
    pts = scene([((5, 0.2), (2.0, 0.0), 12, 0.4), ((20, 0.2), (4.0, 0.0), 8, 0.4)])
    assert len(detect(pts, EGO)[0]) == 2
