"""Small checks without real data. Run: python -m pytest"""
import json

import numpy as np
import pandas as pd

from infofuse.calibration import sensor_to_vehicle, transform_points
from infofuse.lidar import DT, PCD_FIELDS, compact, group_lidar, read_pcd
from infofuse.paths import LIDAR_NPY

HEADER = f"VERSION 0.7\nFIELDS {' '.join(PCD_FIELDS)}\nPOINTS 3\nDATA ascii\n"
ROWS = "1 2 3 587.5 7 0 0 0 0 0\n1 2 4 587.5 9 0 0 0 0 1\n4 5 6 587.59 8 0 0 0 1 0\n"


def test_pcd_second_returns_and_relative_time(tmp_path):
    path = tmp_path / "1733386108.534412.pcd"
    path.write_text(HEADER + ROWS)
    out = compact(read_pcd(path))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[:, :3], [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(out[:, DT], [0, 0.09], atol = 1e-6)


def test_extrinsic_is_sensor_to_vehicle(tmp_path):
    path = tmp_path / "calibration.json"
    extrinsic = {"rotation": [0, 0, np.pi / 2], "translation": [1, 0, 0.5]}
    path.write_text(json.dumps({"lidar": [{"name": "L", "extrinsic_param": extrinsic}]}))
    T = sensor_to_vehicle("lidar", "L", path)
    np.testing.assert_allclose(transform_points(T, np.array([[2.0, 0, 0]])), [[1, 2, 0.5]], atol = 1e-12)


def test_group_lidar_uses_npy_and_skips_far_scans():
    rows = [("lidar0", 0.0, "a/10.0.pcd"), ("radar1", 0.0, "r.pcd"), ("lidar1", 0.001, "b/10.001.pcd"),
            ("lidar0", 0.1, "a/10.1.pcd"), ("lidar1", 0.2, "b/10.2.pcd")]
    groups = group_lidar(pd.DataFrame(rows, columns = ["sensor", "t", "path"]))
    assert groups == [
        {"t": 0.0, "lidar0": LIDAR_NPY / "lidar0" / "10.0.npy", "lidar1": LIDAR_NPY / "lidar1" / "10.001.npy"},
        {"t": 0.1, "lidar0": LIDAR_NPY / "lidar0" / "10.1.npy"},
    ]
