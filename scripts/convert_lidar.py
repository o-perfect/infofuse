"""Convert all lidar .pcd files to .npy without second returns. Run: python -m scripts.convert_lidar"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from infofuse.lidar import compact, frame_files, read_pcd
from infofuse.paths import LIDAR_NPY, LIDAR_PCD

N_WORKERS = max(1, (os.cpu_count() or 2) - 2)


def convert(job):
    """Convert one frame (skipped if already done), return points before/after."""
    src, dst = job
    if dst.exists():
        return None
    points = read_pcd(src)
    out = compact(points)
    tmp = dst.with_suffix(".tmp")    # an interrupted run never leaves a broken .npy
    with open(tmp, "wb") as f:
        np.save(f, out)
    tmp.replace(dst)
    return len(points), len(out)


if __name__ == "__main__":
    for lidar in range(3):
        files, _ = frame_files(lidar, LIDAR_PCD, ".pcd")
        out_dir = LIDAR_NPY / f"lidar{lidar}"
        out_dir.mkdir(parents = True, exist_ok = True)
        jobs = [(f, out_dir / f"{f.stem}.npy") for f in files]
        with ProcessPoolExecutor(N_WORKERS) as pool:
            counts = [c for c in pool.map(convert, jobs, chunksize = 8) if c]
        before, after = np.sum(counts, axis = 0) if counts else (0, 0)
        dropped = f", {100 * (1 - after / before):.1f} % second returns dropped" if counts else ""
        print(f"lidar{lidar}: {len(counts)} converted, {len(files) - len(counts)} skipped{dropped}")
