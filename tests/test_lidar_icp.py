"""Lidar ICP: known motion on a synthetic room and on a real scan, pose integration. Run: python -m pytest"""
import numpy as np
import pytest

from infofuse.lidar import group_lidar
from infofuse.geometry import integrate, move
from infofuse.lidar_icp import icp, load_scan, prepare, velocities
from infofuse.paths import LIDAR_NPY
from infofuse.sync import build_index

MOTION = np.array([0.10, -0.02, np.deg2rad(2)])


def inverse(motion):
    c, s = np.cos(motion[2]), np.sin(motion[2])
    return np.array([-c * motion[0] - s * motion[1], s * motion[0] - c * motion[1], -motion[2]])


def check_motion(fit):
    np.testing.assert_allclose(fit["motion"][:2], MOTION[:2], rtol = 0, atol = 0.01)
    assert abs(fit["motion"][2] - MOTION[2]) < np.deg2rad(0.05)


def room(rng, n = 6000):
    """Random points on the 4 walls of a 20 x 12 m room, so two calls share no point."""
    wall, u = rng.integers(0, 4, n), rng.uniform(-1, 1, n)
    cloud = np.zeros((n, 6))
    cloud[:, 0] = np.choose(wall, [10 * u, 10 * u, np.full(n, 10.0), np.full(n, -10.0)])
    cloud[:, 1] = np.choose(wall, [np.full(n, 6.0), np.full(n, -6.0), 6 * u, 6 * u])
    cloud[:, 2] = rng.uniform(0, 2, n)
    cloud[:, :3] += rng.normal(0, 0.005, (n, 3))
    return cloud


def test_icp_recovers_known_motion_in_a_room():
    rng = np.random.default_rng(0)
    source = room(rng)
    source[:, :3] = move(source[:, :3], inverse(MOTION))
    fit = icp(prepare(source), prepare(room(rng)))
    check_motion(fit)
    assert fit["inlier_ratio"] > 0.9 and fit["min_eig"] > 0


@pytest.mark.skipif(not (LIDAR_NPY / "lidar0").exists(), reason = "needs the real data")
def test_icp_recovers_known_motion_on_a_real_scan():
    scan = load_scan(group_lidar(build_index())[400])
    moved = {**scan, "xyz": move(scan["xyz"], inverse(MOTION))}
    check_motion(icp(moved, scan))


def test_icp_without_overlap_gives_nan():
    cloud = room(np.random.default_rng(0))
    far = cloud.copy()
    far[:, 0] += 500
    assert np.isnan(icp(prepare(far), prepare(cloud))["motion"]).all()


def test_integrate_square_and_velocities():
    step = [1.0, 0.0, np.pi / 2]    # 1 m forward, then 90 deg left
    poses = integrate([step] * 4)
    np.testing.assert_allclose(poses[:, :2], [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], atol = 1e-12)
    np.testing.assert_allclose(poses[-1, 2], 2 * np.pi)
    np.testing.assert_allclose(velocities([step], [0.0, 0.5]), [[2, 0, np.pi]])
