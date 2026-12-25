"""Lidar moving-object checks on a synthetic scene. Run: python -m pytest"""
import numpy as np

from infofuse.lidar_moving import detect, range_image, seen_through, to_reference

ORIGIN = np.array([1.0, 0.0, 0.8])
GROUND = -0.33


def scan(box_xy, pose = (0.0, 0.0, 0.0)):
    """Points (vehicle frame) of a wall at x = 20 m, the ground and a 0.6 x 0.6 x 1.7 m box."""
    az, el = np.meshgrid(np.radians(np.arange(-50, 50, 0.2)), np.radians(np.arange(-15, 10, 0.2)))
    d = np.column_stack([(np.cos(el) * np.cos(az)).ravel(), (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    o, w = R @ ORIGIN + [pose[0], pose[1], 0], d @ R.T
    with np.errstate(divide = "ignore", invalid = "ignore"):
        wall = np.where(w[:, 0] > 0, (20 - o[0]) / w[:, 0], np.inf)
        ground = np.where(w[:, 2] < 0, (GROUND - o[2]) / w[:, 2], np.inf)
        low = (np.array([*np.subtract(box_xy, 0.3), GROUND]) - o) / w
        high = (np.array([*np.add(box_xy, 0.3), GROUND + 1.7]) - o) / w
    near, far = np.minimum(low, high).max(axis = 1), np.maximum(low, high).min(axis = 1)
    box = np.where((near < far) & (near > 0), near, np.inf)
    return ORIGIN + d * np.minimum(np.minimum(wall, ground), box)[:, None]


def moving_points(now, pose, refs):
    free = np.zeros(len(now), bool)
    for ref, ref_pose in refs:
        free |= seen_through(to_reference(now, pose, ref_pose), [range_image(ref, ORIGIN)], [ORIGIN])
    return free & (now[:, 2] > GROUND + 0.15)


def test_static_scene_from_a_moving_car_has_no_moving_points():
    p0, p1 = (0.0, 0.0, 0.0), (1.0, 0.1, 0.1)
    assert moving_points(scan((9, 2), p1), p1, [(scan((9, 2), p0), p0)]).mean() < 0.002


def test_crossing_object_is_found_at_its_position():
    p0, p1 = (0.0, 0.0, 0.0), (1.0, 0.0, 0.05)
    now = scan((9, 2), p1)
    table, labels = detect(now, moving_points(now, p1, [(scan((9, 0), p0), p0)]))
    assert len(table) == 1 and (labels >= 0).sum() == table["n_pts"][0]
    c, s = np.cos(p1[2]), np.sin(p1[2])
    true = np.array([c * 8 + s * 2, -s * 8 + c * 2])
    np.testing.assert_allclose(table[["x", "y"]].to_numpy()[0], true, atol = 0.35)


def test_object_driving_away_needs_the_later_scan():
    p = (0.0, 0.0, 0.0)
    now, before, after = scan((10, 0)), scan((7, 0)), scan((13, 0))
    assert len(detect(now, moving_points(now, p, [(before, p)]))[0]) == 0
    assert len(detect(now, moving_points(now, p, [(before, p), (after, p)]))[0]) == 1
