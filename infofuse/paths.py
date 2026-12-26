"""Data locations, following the layout in data/README.md"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
CALIBRATION = DATA / "calibration.json"
LIDAR_PCD = DATA / "20241205_lidar_pcd" / "20241205"
DERIVED = DATA / "derived"
LIDAR_NPY = DERIVED / "lidar_npy"
FIGURES = DERIVED / "figures"
RADAR_EGO = DERIVED / "radar_ego.csv"
LIDAR_ODOM = DERIVED / "lidar_odom.csv"
RADAR_DET = DERIVED / "radar_detections.csv"
LIDAR_DET = DERIVED / "lidar_detections.csv"
LIDAR_STEPS = DERIVED / "lidar_steps.csv"
KF_FUSED = DERIVED / "kf_radar+lidar+gnss.csv"


def cached_csv(path, compute, force=False):
    """Read path, or compute() the table and save it there if missing or force."""
    if path.exists() and not force:
        print(f"using {path.name}, --force recomputes it")
        return pd.read_csv(path)
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"saved {path}")
    return table
