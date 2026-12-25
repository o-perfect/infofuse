"""Radar tracker checks on synthetic data. Run: python -m pytest"""
import numpy as np
import pandas as pd

from infofuse.geometry import integrate_ego
from infofuse.tracking import run

DT = 0.05


def test_integrate_ego_full_circle_returns_to_start():
    t = np.linspace(0, 2 * np.pi / 0.5, 12001)
    ego = pd.DataFrame({"t": t, "vx": 1.0, "vy": 0.0, "w": 0.5})
    pose = integrate_ego(ego).iloc[-1]
    np.testing.assert_allclose([pose["x"], pose["y"], pose["yaw"]], [0, 0, 2 * np.pi], atol = 1e-4)
    mid = integrate_ego(ego[t <= np.pi / 0.5]).iloc[-1]          # half circle: 2 r = 4 m to the left
    np.testing.assert_allclose([mid["x"], mid["y"]], [0, 4], atol = 1e-3)


def detections(objects, times, p_detect = 0.6, seed = 0):
    """Detection table for objects = [(start xy, velocity, t_end)], car standing at the origin."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in times:
        for xy0, v, t_end in objects:
            if t > t_end or rng.random() > p_detect:
                continue
            xy = np.add(xy0, np.multiply(v, t)) + rng.normal(0, 0.1, 2)
            u = xy / np.linalg.norm(xy)
            rows.append({"t": t, "x": xy[0], "y": xy[1], "vr": u @ v + rng.normal(0, 0.05),
                         "ux": u[0], "uy": u[1], "length": 0.5, "frac_radar8": 0.0})
    return pd.DataFrame(rows)


def standing(times):
    return pd.DataFrame({"t": times, "x": 0.0, "y": 0.0, "yaw": 0.0})


def test_two_objects_give_two_confirmed_tracks_with_their_velocity():
    times = np.arange(0, 10, DT)
    objects = [((10, 5), (2.0, -1.0), 99), ((-8, -6), (-1.0, 0.5), 99)]
    tracks = run(times, standing(times), detections(objects, times))
    conf = tracks[tracks["confirmed"]]
    assert conf["id"].nunique() == 2
    last = conf[conf["t"] == times[-1]].sort_values("x")
    np.testing.assert_allclose(last[["vx", "vy"]], [[-1.0, 0.5], [2.0, -1.0]], atol = 0.2)


def test_track_is_deleted_after_t_delete_without_hits():
    times = np.arange(0, 10, DT)
    det = detections([((10, 5), (1.0, 0.0), 4.0)], times, p_detect = 1.0)
    tracks = run(times, standing(times), det, t_delete = 2.5)
    assert tracks["id"].nunique() == 1
    assert 6.4 <= tracks["t"].max() <= 6.6


def test_no_detections_no_tracks():
    times = np.arange(0, 2, DT)
    empty = pd.DataFrame(columns = ["t", "x", "y", "vr", "ux", "uy", "length", "frac_radar8"], dtype = float)
    assert run(times, standing(times), empty).empty


def test_lidar_alone_confirms_an_object_the_radar_does_not_see():
    times, lidar_times = np.arange(0, 6, DT), np.arange(0.02, 6, 0.1)
    empty = detections([], times[:1]).reindex(columns = ["t", "x", "y", "vr", "ux", "uy", "length", "frac_radar8"])
    lidar = detections([((3, 1), (0.7, 0.0), 99)], lidar_times, p_detect = 0.9)
    tracks = run(times, standing(times), empty, lidar_times = lidar_times, lidar_det = lidar)
    conf = tracks[tracks["confirmed"]]
    assert conf["id"].nunique() == 1 and set(conf.loc[conf["hit"], "sensor"]) == {"lidar"}
    np.testing.assert_allclose(conf.iloc[-1][["vx", "vy"]].astype(float), [0.7, 0.0], atol = 0.3)


def test_radar_and_lidar_share_one_track():
    times, lidar_times = np.arange(0, 6, DT), np.arange(0.02, 6, 0.1)
    objects = [((10, 5), (2.0, -1.0), 99)]
    tracks = run(times, standing(times), detections(objects, times), lidar_times = lidar_times,
                 lidar_det = detections(objects, lidar_times, seed = 1))
    conf = tracks[tracks["confirmed"] & tracks["hit"]]
    assert conf["id"].nunique() == 1 and set(conf["sensor"]) == {"radar", "lidar"}


def test_static_false_detections_are_never_confirmed():
    times, lidar_times = np.arange(0, 6, DT), np.arange(0.02, 6, 0.1)
    empty = detections([], times[:1]).reindex(columns = ["t", "x", "y", "vr", "ux", "uy", "length", "frac_radar8"])
    lidar = detections([((8, 3), (0.0, 0.0), 99)], lidar_times, p_detect = 1.0)
    assert not run(times, standing(times), empty, lidar_times = lidar_times, lidar_det = lidar)["confirmed"].any()


def test_two_pieces_of_one_object_give_one_track():
    times, lidar_times = np.arange(0, 6, DT), np.arange(0.02, 6, 0.1)
    front, back = ((10, 5), (2.0, 0.0), 99), ((8, 5), (2.0, 0.0), 99)
    late = detections([back], times, seed = 1).query("t > 2")
    det = pd.concat([detections([front], times, p_detect = 0.9), late]).sort_values("t")
    tracks = run(times, standing(times), det)
    assert tracks.loc[tracks["confirmed"], "id"].nunique() == 1
