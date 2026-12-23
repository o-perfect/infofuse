"""Radar loading checks on synthetic data. Run: python -m pytest"""
import numpy as np

from infofuse.radar import load_radar_group, read_pcd_ascii, to_vehicle

HEADER = ("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rcs doppler\nSIZE 4 4 4 4 4\n"
          "TYPE F F F F F\nCOUNT 1 1 1 1 1\nWIDTH {n}\nHEIGHT 1\n"
          "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA ascii\n")


def test_read_pcd_ascii_and_empty(tmp_path):
    path = tmp_path / "1.pcd"
    path.write_text(HEADER.format(n=2) + "1 2 3 4 5\n6 7 8 9 10\n")
    np.testing.assert_allclose(read_pcd_ascii(path), [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    path.write_text(HEADER.format(n=0))
    assert read_pcd_ascii(path).shape == (0, 5)


def test_to_vehicle_direction_is_rotated_not_shifted():
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]     # sensor x points left (+y)
    T[:3, 3] = [3, 1, 0.5]
    out = to_vehicle(np.array([[2.0, 0, 0, 7, -1.5]]), T)
    np.testing.assert_allclose(out["xyz"], [[3, 3, 0.5]])
    np.testing.assert_allclose(out["dir"], [[0, 1, 0]], atol=1e-12)
    assert out["range"][0] == 2 and out["doppler"][0] == -1.5 and out["rcs"][0] == 7


def test_load_radar_group_only_the_chosen_radars(tmp_path):
    group, extr = {"t": 0.0}, {}
    for n in (1, 8):
        path = tmp_path / f"radar{n}.pcd"
        path.write_text(HEADER.format(n=1) + "2 0 0 7 -1\n")
        group[f"radar{n}"], extr[f"radar{n}"] = path, np.eye(4)
    assert list(load_radar_group(group, extr)["sensor"]) == [1, 8]
    assert list(load_radar_group(group, extr, radars=("radar1", "radar7"))["sensor"]) == [1]
