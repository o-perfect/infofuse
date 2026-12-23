"""Camera projection checks, no data needed. Run: python -m pytest"""
import json

import numpy as np

from infofuse.camera import box_corners, load_camera, project


def camera(tmp_path, dist = (0, 0, 0, 0)):
    """Camera at x = 2, z = 0.5 looking along vehicle x: camera x = -y, camera y = -z."""
    rotvec = np.array([-1.0, 1.0, -1.0]) * 2 * np.pi / 3 / np.sqrt(3)
    entry = {"name": "Cam", "extrinsic_param": {"rotation": rotvec.tolist(), "translation": [2.0, 0.0, 0.5]},
             "intrinsic_param": {"camera_model": "opencv_pinhole", "camera_width": 3840, "camera_height": 2160,
                                 "camera_matrix": [[3800, 0, 1920], [0, 3800, 1080], [0, 0, 1]],
                                 "distortion_coeffcients": list(dist)}}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"camera": [entry]}))
    return load_camera("Cam", (1920, 1080), path)


def test_point_on_the_axis_and_to_the_left(tmp_path):
    uv = project([[12, 0, 0.5], [12, 1, 0.5], [12, 0, 1.5]], camera(tmp_path))
    np.testing.assert_allclose(uv, [[960, 540], [960 - 190, 540], [960, 540 - 190]], atol = 1e-6)


def test_points_behind_or_far_off_axis_are_nan(tmp_path):
    assert np.isnan(project([[-5, 0, 0.5], [2.1, 0, 0.5], [5, 10, 0.5]], camera(tmp_path))).all()


def test_barrel_distortion_pulls_points_to_the_centre(tmp_path):
    point = [[12, 4, 0.5]]
    straight, bent = project(point, camera(tmp_path)), project(point, camera(tmp_path, (-0.38, 0.07, 0, 0)))
    assert straight[0, 0] < bent[0, 0] < 960


def test_box_corners():
    box = box_corners(10, 2, np.pi / 2, 3.0, 1.0, -0.3, 1.4)
    np.testing.assert_allclose(np.ptp(box, axis = 0), [1.0, 3.0, 1.7])
    np.testing.assert_allclose(box.mean(axis = 0), [10, 2, 0.55])
