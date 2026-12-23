"""Pinhole camera with lens distortion: points in the vehicle frame -> pixels.

1. vehicle -> camera frame with the extrinsic (z forward along the optical axis, x right, y down);
2. perspective: (x / z, y / z);
3. lens distortion (OpenCV model, k1 k2 p1 p2 [k3]) and intrinsic matrix, in cv2.projectPoints.
The intrinsics in calibration.json are for 3840 x 2160: they are scaled to the image size.
"""
import json
from typing import NamedTuple

import cv2
import numpy as np

from infofuse.calibration import sensor_to_vehicle
from infofuse.paths import CALIBRATION

MIN_DEPTH = 0.5      # [m] points closer to the camera plane (or behind it) are not projected
MAX_TAN = 0.9        # tan of the largest angle from the axis: farther out the distortion model is not valid


class Camera(NamedTuple):
    T: np.ndarray       # 4x4 camera -> vehicle
    K: np.ndarray       # 3x3 intrinsic matrix, for size
    dist: np.ndarray
    size: tuple         # (width, height) [px]


def load_camera(name = "Cam60FrontRight", size = (1920, 1080), path = CALIBRATION):
    with open(path, encoding = "utf-8") as f:
        intrinsic = next(c for c in json.load(f)["camera"] if c["name"] == name)["intrinsic_param"]
    if intrinsic["camera_model"] != "opencv_pinhole":
        raise ValueError(f"{name}: only pinhole cameras (the 60 deg ones)")
    scale = np.diag([size[0] / intrinsic["camera_width"], size[1] / intrinsic["camera_height"], 1.0])
    return Camera(sensor_to_vehicle("camera", name, path), scale @ np.array(intrinsic["camera_matrix"]),
                  np.array(intrinsic["distortion_coeffcients"], float), tuple(size))


def project(xyz, cam):
    """(N, 2) pixels of (N, 3) points in the vehicle frame, NaN where the camera cannot see them.
    Pixels can lie outside the image."""
    p = (np.asarray(xyz, float) - cam.T[:3, 3]) @ cam.T[:3, :3]
    uv = np.full((len(p), 2), np.nan)
    ok = p[:, 2] > MIN_DEPTH
    ok[ok] = np.hypot(p[ok, 0], p[ok, 1]) / p[ok, 2] < MAX_TAN
    if ok.any():
        uv[ok] = cv2.projectPoints(p[ok], np.zeros(3), np.zeros(3), cam.K, cam.dist)[0][:, 0]
    return uv


def box_corners(x, y, heading, length, width, z_low, z_high):
    """(8, 3) corners of an upright box: 4 at the bottom, then the 4 above them, same order."""
    c, s = np.cos(heading), np.sin(heading)
    along, across = np.array([c, s]) * length / 2, np.array([-s, c]) * width / 2
    base = np.array([along + across, along - across, -along - across, -along + across]) + [x, y]
    return np.vstack([np.column_stack([base, np.full(4, z)]) for z in (z_low, z_high)])
