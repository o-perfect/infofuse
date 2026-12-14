"""Lidar merge and cleaning on synthetic data. Run: python -m pytest"""
import numpy as np
import pytest

from infofuse import lidar
from infofuse.lidar_merge import (GROUND_Z, LIDAR_ID, T, crop_ego, fit_ground, merge_scan,
                                  remove_ground, voxel_downsample)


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
    np.testing.assert_allclose(first, [1, 2, 2, 1733386102.3125, 7, 2], rtol = 0, atol = 1e-6)
    assert cloud[:, T].dtype == np.float64


def test_merge_scan_warns_if_a_lidar_is_missing(group):
    del group["lidar1"]
    with pytest.warns(UserWarning, match = "lidar1 missing"):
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
    assert len(np.unique(cells, axis = 0)) == len(out)
    assert len(out) == len(np.unique(np.floor(points[:, :3] / 0.5), axis = 0))
    assert {tuple(p) for p in out} <= {tuple(p) for p in points}
    assert len(voxel_downsample(points[:0])) == 0


def test_remove_ground_keeps_obstacles():
    rng = np.random.default_rng(0)
    ground, box = np.zeros((4000, 6)), np.zeros((6000, 6))
    ground[:, :2] = rng.uniform(-15, 15, (4000, 2))
    ground[:, 2] = GROUND_Z + 0.01 * ground[:, 0] + rng.normal(0, 0.01, 4000)
    box[:, :3] = rng.uniform([4, 2, 0.3], [8, 4, 1.2], (6000, 3))    # more points than the ground
    out, plane = remove_ground(np.vstack([ground, box]))
    np.testing.assert_allclose(plane, [0.01, 0, GROUND_Z], atol = 2e-3)
    np.testing.assert_array_equal(out, box)


def test_fit_ground_falls_back_without_points():
    with pytest.warns(UserWarning, match = "no ground plane"):
        np.testing.assert_allclose(fit_ground(np.empty((0, 6))), [0, 0, GROUND_Z])
