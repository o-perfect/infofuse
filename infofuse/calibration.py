"""Sensor -> vehicle transforms (origin at rear axle, x forward, y left, z up)"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from infofuse.paths import CALIBRATION


def sensor_to_vehicle(kind, name, path = CALIBRATION):
    """4x4 transform of one sensor, e.g. sensor_to_vehicle("lidar", "LidarInnoFront")."""
    with open(path, encoding = "utf-8") as f:
        sensors = json.load(f)[kind]
    extrinsic = next(s for s in sensors if s["name"] == name)["extrinsic_param"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(extrinsic["rotation"]).as_matrix()
    T[:3, 3] = extrinsic["translation"]
    return T


def transform_points(T, xyz):
    """Apply a 4x4 transform to an (N, 3) array."""
    return xyz @ T[:3, :3].T + T[:3, 3]
