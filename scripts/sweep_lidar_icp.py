"""Lidar ICP parameter sweep on the standing start and the turn, against the radar ego-velocity.

Run: python -m scripts.sweep_lidar_icp    -> derived/lidar_icp_sweep.csv
"""
from itertools import product
import time

import numpy as np
import pandas as pd

from infofuse.lidar import group_lidar
from infofuse.lidar_icp import MAX_CURVATURE, icp, prepare
from infofuse.lidar_merge import clean_scan, merge_scan
from infofuse.paths import DATA
from sync import build_index

VOXELS = (0.1, 0.2, 0.5)         # [m]
MAX_RANGES = (30, 60)            # [m]
MIN_RANGES = (0, 3)              # [m]
PARTS = {"standing": (0.2, 3.0), "turn": (7.0, 14.0)}    # [s]

radar = pd.read_csv(DATA / "derived" / "radar_ego.csv")
groups = group_lidar(build_index(DATA))[1:]    # the first lidar2 frame is partial
configs = list(product(VOXELS, MAX_RANGES, MIN_RANGES, (MAX_CURVATURE,)))
configs.append((0.2, 60, 3, 1.0))              # reference without the flatness filter
rows = []
for part, (start, end) in PARTS.items():
    state = {}
    t_last = None
    for group in (g for g in groups if start <= g["t"] <= end):
        cloud, t = merge_scan(group), group["t"]
        reference = np.array([np.interp(t, radar["t"], radar[c]) for c in ("vx", "vy", "w")])
        for config in configs:
            voxel, max_range, min_range, max_curvature = config
            tic = time.perf_counter()
            scan = prepare(clean_scan(cloud, max_range, voxel), min_range, max_curvature)
            if t_last is None:
                state[config] = scan, np.zeros(3)
                continue
            fit = icp(scan, *state[config])
            seconds = time.perf_counter() - tic
            state[config] = scan, fit["motion"]
            rows.append((part, *config, *(fit["motion"] / (t - t_last) - reference), seconds, len(scan["xyz"])))
        t_last = t
        print(f"{part} {t:.1f} s", flush = True)

KEYS = ["voxel", "max_range", "min_range", "max_curvature"]
names = ["part", *KEYS, "vx", "vy", "w", "seconds", "points"]
errors = pd.DataFrame(rows, columns = names)
table = []
for config, e in errors.groupby(KEYS):
    row = dict(zip(KEYS, config))
    for part in PARTS:
        p = e[e["part"] == part]
        for c in ("vx", "vy", "w"):
            row[f"rmse_{c}_{part}"] = np.sqrt(np.mean(p[c]**2))
        row[f"bias_vx_{part}"] = p["vx"].mean()
    table.append({**row, "seconds": e["seconds"].mean(), "points": e["points"].mean()})
table = pd.DataFrame(table)
table.round(5).to_csv(DATA / "derived" / "lidar_icp_sweep.csv", index = False)
print(table.round(4).to_string(index = False))
