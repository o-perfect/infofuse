"""Frames: sensor -> vehicle transforms from calibration.json, planar poses (x, y, yaw) and their integration.

Vehicle frame: origin at the rear axle, x forward, y left, z up.
"""
import json

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from infofuse.paths import CALIBRATION


# --- Sensor -> vehicle (calibration.json) ---
def sensor_to_vehicle(kind, name, path=CALIBRATION):
    """4x4 transform of one sensor, e.g. sensor_to_vehicle("lidar", "LidarInnoFront")."""
    with open(path, encoding="utf-8") as f:
        sensors = json.load(f)[kind]
    extrinsic = next(s for s in sensors if s["name"] == name)["extrinsic_param"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(extrinsic["rotation"]).as_matrix()
    T[:3, 3] = extrinsic["translation"]
    return T


def transform_points(T, xyz):
    """Apply a 4x4 transform to an (N, 3) array."""
    return xyz @ T[:3, :3].T + T[:3, 3]


# --- Planar poses ---
def rot2d(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def to_world(pose, x, y):
    """Points (x, y) of the frame at pose = (x, y, yaw) -> outer frame. Pose entries may be arrays."""
    px, py, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return px + c * x - s * y, py + s * x + c * y


def from_world(pose, x, y):
    """Inverse of to_world."""
    px, py, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = x - px, y - py
    return c * dx + s * dy, -s * dx + c * dy


def move(xyz, motion):
    """Apply (tx, ty, yaw) to an (N, 3) array, z unchanged."""
    return np.column_stack([xyz[:, :2] @ rot2d(motion[2]).T + motion[:2], xyz[:, 2]])


def compose(a, b):
    """Pose a followed by motion b expressed in the frame of a."""
    return np.append(a[:2] + rot2d(a[2]) @ b[:2], a[2] + b[2])


def integrate(increments):
    """(N, 3) increments (dx, dy, dyaw) -> (N + 1, 3) poses, starting from 0."""
    poses = [np.zeros(3)]
    for step in increments:
        poses.append(compose(poses[-1], step))
    return np.array(poses)


def integrate_ego(ego):
    """Pose table (t, x, y, yaw) in the start frame from ego velocities (t, vx, vy, w), vehicle frame."""
    t = ego["t"].to_numpy()
    vx, vy, w = (ego[k].fillna(0.0).to_numpy() for k in ("vx", "vy", "w"))
    yaw = cumulative_trapezoid(w, t, initial=0)
    c, s = np.cos(yaw), np.sin(yaw)
    x = cumulative_trapezoid(c * vx - s * vy, t, initial=0)
    y = cumulative_trapezoid(s * vx + c * vy, t, initial=0)
    return pd.DataFrame({"t": t, "x": x, "y": y, "yaw": yaw})


def pose_at(pose, t):
    """(x, y, yaw) of a pose table interpolated at t."""
    yaw = np.unwrap(pose["yaw"].to_numpy())
    return tuple(np.interp(t, pose["t"], v) for v in (pose["x"], pose["y"], yaw))
