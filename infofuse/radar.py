"""Radar loading and sensor -> vehicle frame transform (origin rear axle, x forward, y left, z up)."""
import numpy as np

from infofuse.calibration import sensor_to_vehicle, transform_points
from infofuse.paths import CALIBRATION

# folder name -> calibration name (calibration PDF)
RADAR_NAMES = {
    "radar1": "RadarFrontLeft",
    "radar2": "RadarLeftFront",
    "radar3": "RadarLeftRear",
    "radar4": "RadarRearLeft",
    "radar5": "RadarFrontRight",
    "radar6": "RadarRightFront",
    "radar7": "RadarRightRear",
    "radar8": "RadarRearRight",
}


def radar_extrinsics(path=CALIBRATION) -> dict:
    """{'radar1': 4x4 sensor -> vehicle, ...} using the folder names."""
    return {folder: sensor_to_vehicle("radar", name, path) for folder, name in RADAR_NAMES.items()}


def read_pcd_ascii(path) -> np.ndarray:
    """(N, n_fields) float array from an ASCII .pcd. Empty files give (0, n_fields)."""
    with open(path) as f:
        n_fields = 0
        for line in f:
            if line.startswith("FIELDS"):
                n_fields = len(line.split()) - 1
            if line.startswith("DATA"):
                if line.split()[1] != "ascii":
                    raise ValueError(f"{path}: not ASCII")
                break
        body = f.read()
    if not body.strip():
        return np.empty((0, n_fields))
    return np.loadtxt(body.splitlines(), ndmin=2)


def to_vehicle(points: np.ndarray, T: np.ndarray) -> dict:
    """One radar scan (x y z rcs doppler) -> xyz, dir (unit radar -> point), doppler, rcs, range; vehicle frame."""
    p = points[:, :3]
    rng = np.linalg.norm(p, axis=1)
    unit = p / np.maximum(rng, 1e-9)[:, None]
    return {
        "xyz": transform_points(T, p),
        "dir": unit @ T[:3, :3].T,
        "doppler": points[:, 4],
        "rcs": points[:, 3],
        "range": rng,
    }


def load_radar_group(group: dict, extr: dict, radars=None) -> dict:
    """The radars of one group_radar() group in one point set (default all 8, missing ones skipped).

    Same arrays as to_vehicle(), plus sensor (radar number) and origin (radar position) per point.
    """
    parts = []
    for folder in sorted(RADAR_NAMES if radars is None else radars):
        if folder not in group:
            continue
        T = extr[folder]
        scan = to_vehicle(read_pcd_ascii(group[folder]), T)
        n = len(scan["doppler"])
        scan["sensor"] = np.full(n, int(folder[5:]))
        scan["origin"] = np.tile(T[:3, 3], (n, 1))
        parts.append(scan)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
