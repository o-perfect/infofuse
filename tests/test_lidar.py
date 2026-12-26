"""Lidar loading, merging, cleaning and moving objects on synthetic data. Run: python -m pytest"""
import json

import numpy as np
import pandas as pd
import pytest

from infofuse import lidar
from infofuse.geometry import sensor_to_vehicle, transform_points
from infofuse.lidar import (DT, GROUND_Z, LIDAR_ID, PCD_FIELDS, T, compact, crop_ego, detect, fit_ground,
                            group_lidar, merge_scan, range_image, read_pcd, remove_ground, seen_through,
                            to_reference, voxel_downsample)
from infofuse.paths import LIDAR_NPY


# --- Loading ---
HEADER = f"VERSION 0.7\nFIELDS {' '.join(PCD_FIELDS)}\nPOINTS 3\nDATA ascii\n"
ROWS = "1 2 3 587.5 7 0 0 0 0 0\n1 2 4 587.5 9 0 0 0 0 1\n4 5 6 587.59 8 0 0 0 1 0\n"


def test_pcd_second_returns_and_relative_time(tmp_path):
    path = tmp_path / "1733386108.534412.pcd"
    path.write_text(HEADER + ROWS)
    out = compact(read_pcd(path))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[:, :3], [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(out[:, DT], [0, 0.09], atol=1e-6)


def test_extrinsic_is_sensor_to_vehicle(tmp_path):
    path = tmp_path / "calibration.json"
    extrinsic = {"rotation": [0, 0, np.pi / 2], "translation": [1, 0, 0.5]}
    path.write_text(json.dumps({"lidar": [{"name": "L", "extrinsic_param": extrinsic}]}))
    T = sensor_to_vehicle("lidar", "L", path)
    np.testing.assert_allclose(transform_points(T, np.array([[2.0, 0, 0]])), [[1, 2, 0.5]], atol=1e-12)


def test_group_lidar_uses_npy_and_skips_far_scans():
    rows = [("lidar0", 0.0, "a/10.0.pcd"), ("radar1", 0.0, "r.pcd"), ("lidar1", 0.001, "b/10.001.pcd"),
            ("lidar0", 0.1, "a/10.1.pcd"), ("lidar1", 0.2, "b/10.2.pcd")]
    groups = group_lidar(pd.DataFrame(rows, columns=["sensor", "t", "path"]))
    assert groups == [
        {"t": 0.0, "lidar0": LIDAR_NPY / "lidar0" / "10.0.npy", "lidar1": LIDAR_NPY / "lidar1" / "10.001.npy"},
        {"t": 0.1, "lidar0": LIDAR_NPY / "lidar0" / "10.1.npy"},
    ]


# --- Merge and clean ---
@pytest.fixture
def group(tmp_path, monkeypatch):
    """3 lidars with 2, 3, 4 points and a fake extrinsic: 90 deg yaw, then shift by (1, 0, lidar)."""
    def fake_extrinsic(kind, name):
        M = np.eye(4)
        M[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        M[:3, 3] = [1, 0, lidar.LIDAR_NAMES.index(name)]
        return M

    monkeypatch.setattr(lidar, "sensor_to_vehicle", fake_extrinsic)
    out = {"t": 0.5}
    for i in range(3):
        points = np.zeros((2 + i, 5), np.float32)
        points[0] = [2, 0, 0, 0.0625, 7]    # x y z dt intensity
        path = tmp_path / f"lidar{i}" / f"173338610{i}.25.npy"
        path.parent.mkdir()
        np.save(path, points)
        out[f"lidar{i}"] = path
    return out


def test_merge_scan_counts_transform_and_time(group):
    cloud = merge_scan(group)
    assert cloud.shape == (2 + 3 + 4, 6)
    np.testing.assert_array_equal(np.bincount(cloud[:, LIDAR_ID].astype(int)), [2, 3, 4])
    first = cloud[cloud[:, LIDAR_ID] == 2][0]
    np.testing.assert_allclose(first, [1, 2, 2, 1733386102.3125, 7, 2], rtol=0, atol=1e-6)
    assert cloud[:, T].dtype == np.float64


def test_merge_scan_warns_if_a_lidar_is_missing(group):
    del group["lidar1"]
    with pytest.warns(UserWarning, match="lidar1 missing"):
        cloud = merge_scan(group)
    assert set(cloud[:, LIDAR_ID]) == {0, 2}


def test_crop_ego_drops_only_points_in_the_box():
    points = np.zeros((3, 6))
    points[:, 0] = [0, 0.9, 1.1]
    np.testing.assert_array_equal(crop_ego(points, ((-1, 1), (-1, 1), (-1, 1)))[:, 0], [1.1])


def test_voxel_downsample_keeps_one_real_point_per_voxel():
    points = np.random.default_rng(0).uniform(-2, 2, (5000, 6))
    out = voxel_downsample(points, 0.5)
    cells = np.floor(out[:, :3] / 0.5)
    assert len(np.unique(cells, axis=0)) == len(out)
    assert len(out) == len(np.unique(np.floor(points[:, :3] / 0.5), axis=0))
    assert {tuple(p) for p in out} <= {tuple(p) for p in points}
    assert len(voxel_downsample(points[:0])) == 0


def test_remove_ground_keeps_obstacles():
    rng = np.random.default_rng(0)
    ground, box = np.zeros((4000, 6)), np.zeros((6000, 6))
    ground[:, :2] = rng.uniform(-15, 15, (4000, 2))
    ground[:, 2] = GROUND_Z + 0.01 * ground[:, 0] + rng.normal(0, 0.01, 4000)
    box[:, :3] = rng.uniform([4, 2, 0.3], [8, 4, 1.2], (6000, 3))    # more points than the ground
    out, plane = remove_ground(np.vstack([ground, box]))
    np.testing.assert_allclose(plane, [0.01, 0, GROUND_Z], atol=2e-3)
    np.testing.assert_array_equal(out, box)


def test_fit_ground_falls_back_without_points():
    with pytest.warns(UserWarning, match="no ground plane"):
        np.testing.assert_allclose(fit_ground(np.empty((0, 6))), [0, 0, GROUND_Z])


# --- Moving objects ---
ORIGIN = np.array([1.0, 0.0, 0.8])
GROUND = -0.33


def scan(box_xy, pose=(0.0, 0.0, 0.0)):
    """Points (vehicle frame) of a wall at x = 20 m, the ground and a 0.6 x 0.6 x 1.7 m box."""
    az, el = np.meshgrid(np.radians(np.arange(-50, 50, 0.2)), np.radians(np.arange(-15, 10, 0.2)))
    d = np.column_stack([(np.cos(el) * np.cos(az)).ravel(), (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    o, w = R @ ORIGIN + [pose[0], pose[1], 0], d @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        wall = np.where(w[:, 0] > 0, (20 - o[0]) / w[:, 0], np.inf)
        ground = np.where(w[:, 2] < 0, (GROUND - o[2]) / w[:, 2], np.inf)
        low = (np.array([*np.subtract(box_xy, 0.3), GROUND]) - o) / w
        high = (np.array([*np.add(box_xy, 0.3), GROUND + 1.7]) - o) / w
    near, far = np.minimum(low, high).max(axis=1), np.maximum(low, high).min(axis=1)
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
    np.testing.assert_allclose(table[["x", "y"]].to_numpy()[0], true, atol=0.35)


def test_object_driving_away_needs_the_later_scan():
    p = (0.0, 0.0, 0.0)
    now, before, after = scan((10, 0)), scan((7, 0)), scan((13, 0))
    assert len(detect(now, moving_points(now, p, [(before, p)]))[0]) == 0
    assert len(detect(now, moving_points(now, p, [(before, p), (after, p)]))[0]) == 1
