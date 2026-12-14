"""Data locations, following the layout in data/README.md"""
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CALIBRATION = DATA / "calibration.json"
LIDAR_PCD = DATA / "20241205_lidar_pcd" / "20241205"
LIDAR_NPY = DATA / "derived" / "lidar_npy"
FIGURES = DATA / "derived" / "figures"
