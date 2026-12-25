"""Radar loading, ego-velocity (RANSAC) and moving objects on synthetic data. Run: python -m pytest"""
import numpy as np

from infofuse.radar import (design_matrix, detect, load_radar_group, position_cov, ransac_ego, read_pcd_ascii,
                            to_vehicle)


# --- Loading ---
HEADER = ("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rcs doppler\nSIZE 4 4 4 4 4\n"
          "TYPE F F F F F\nCOUNT 1 1 1 1 1\nWIDTH {n}\nHEIGHT 1\n"
          "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA ascii\n")


def test_read_pcd_ascii_and_empty(tmp_path):
    path = tmp_path / "1.pcd"
    path.write_text(HEADER.format(n=2) + "1 2 3 4 5\n6 7 8 9 10\n")
    np.testing.assert_allclose(read_pcd_ascii(path), [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    path.write_text(HEADER.format(n=0))
    assert read_pcd_ascii(path).shape == (0, 5)


def test_to_vehicle_direction_is_rotated_not_shifted():
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]     # sensor x points left (+y)
    T[:3, 3] = [3, 1, 0.5]
    out = to_vehicle(np.array([[2.0, 0, 0, 7, -1.5]]), T)
    np.testing.assert_allclose(out["xyz"], [[3, 3, 0.5]])
    np.testing.assert_allclose(out["dir"], [[0, 1, 0]], atol=1e-12)
    assert out["range"][0] == 2 and out["doppler"][0] == -1.5 and out["rcs"][0] == 7


def test_load_radar_group_only_the_chosen_radars(tmp_path):
    group, extr = {"t": 0.0}, {}
    for n in (1, 8):
        path = tmp_path / f"radar{n}.pcd"
        path.write_text(HEADER.format(n=1) + "2 0 0 7 -1\n")
        group[f"radar{n}"], extr[f"radar{n}"] = path, np.eye(4)
    assert list(load_radar_group(group, extr)["sensor"]) == [1, 8]
    assert list(load_radar_group(group, extr, radars=("radar1", "radar7"))["sensor"]) == [1]


# --- Ego-velocity ---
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


# --- Moving objects ---
EGO = np.array([0.8, 0.0, -0.1])
ORIGIN = np.array([1.4, 0.2, 0.8])


def scene(objects, n_static=200, seed=0):
    """Static points plus objects = [(xy, velocity, n_points, spread)], one radar at ORIGIN."""
    rng = np.random.default_rng(seed)
    xyz = [np.c_[rng.uniform(5, 40, n_static), rng.uniform(-20, 20, n_static), rng.uniform(0, 2, n_static)]]
    vel = [np.zeros((n_static, 3))]
    for xy, v, n, spread in objects:
        xyz.append(np.c_[np.add(xy, rng.uniform(-spread, spread, (n, 2))), np.full(n, 0.8)])
        vel.append(np.tile([*v, 0.0], (n, 1)))
    xyz, vel = np.vstack(xyz), np.vstack(vel)
    ray = xyz - ORIGIN
    rng_m = np.linalg.norm(ray, axis=1)
    pts = {"xyz": xyz, "dir": ray / rng_m[:, None], "range": rng_m, "rcs": np.zeros(len(xyz)),
           "origin": np.tile(ORIGIN, (len(xyz), 1)), "sensor": np.ones(len(xyz), int)}
    pts["doppler"] = design_matrix(pts) @ EGO + (pts["dir"] * vel).sum(axis=1) + rng.normal(0, 0.03, len(xyz))
    return pts


def test_static_scene_has_no_detections():
    table, labels = detect(scene([]), EGO)
    assert len(table) == 0 and (labels == -1).all()


def test_two_objects_position_and_radial_speed():
    pts = scene([((10, 3), (3.0, 0.0), 10, 0.4), ((20, -8), (-4.0, 0.0), 8, 0.4)])
    table, labels = detect(pts, EGO)
    assert len(table) == 2
    table = table.sort_values("x")
    np.testing.assert_allclose(table[["x", "y"]], [[10, 3], [20, -8]], atol=0.4)
    np.testing.assert_allclose(table["vr"], table["ux"] * [3.0, -4.0], atol=0.1)
    assert (labels[:200] == -1).all() and (labels[200:] >= 0).all()


def test_ghost_tail_behind_close_object_is_dropped():
    near = np.array([5.0, 0.2])
    tail = [(near + [d, 0], (2.0, 0.0), 6, 0.3) for d in (10, 20, 30)]
    table, labels = detect(scene([(near, (2.0, 0.0), 12, 0.4)] + tail), EGO)
    assert len(table) == 1
    np.testing.assert_allclose(table[["x", "y"]].iloc[0], near, atol=0.4)
    assert set(labels[200:212]) == {0} and (labels[212:] == -1).all()


def test_object_behind_with_other_speed_is_kept():
    pts = scene([((5, 0.2), (2.0, 0.0), 12, 0.4), ((20, 0.2), (4.0, 0.0), 8, 0.4)])
    assert len(detect(pts, EGO)[0]) == 2


def test_frac_radar8_on_a_mixed_cluster():
    pts = scene([((10, 3), (3.0, 0.0), 12, 0.4)])
    pts["sensor"][200:203] = 8                         # 3 of the 12 object points from radar8
    table, _ = detect(pts, EGO)
    assert len(table) == 1 and table["frac_radar8"].iloc[0] == 0.25


def test_position_cov_symmetric_positive_definite():
    for x, y, f in [(10, 0, 0), (-5, 3, 1), (2, -20, 0.4)]:
        R = position_cov(x, y, f)
        np.testing.assert_allclose(R, R.T)
        assert (np.linalg.eigvalsh(R) > 0).all()


def test_position_cov_object_ahead_at_10_m():
    for f, sigma_x in [(0, 0.30), (1, 0.72)]:
        sx, sy = np.sqrt(np.diag(position_cov(10.0, 0.0, f)))
        np.testing.assert_allclose([sx, sy], [sigma_x, 0.40], atol=0.01)
