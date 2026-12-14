"""Time handling for the 2024-12-05 sequence.

Step 2: build_index() lists every measurement (radar scan, lidar scan,
        GNSS row) sorted by time, without loading any point clouds.
Step 3: estimate_offset() finds a clock offset between two sensors by
        comparing their speed curves.

All sensors use Unix time:
  radar filenames  = ns   (1733386108330967040.pcd)
  lidar filenames  = s    (1733386108.500441.pcd)
  GNSS TimeStamp   = s    (1733386108.48)
Times are kept as int ns for sorting, plus float seconds since start (t).
"""
from pathlib import Path

import numpy as np
import pandas as pd


def _sec_str_to_ns(s: str) -> int:
    """'1733386108.500441' -> int ns, parsed as text to avoid float rounding."""
    sec, _, frac = s.partition(".")
    return int(sec) * 10**9 + int((frac + "000000000")[:9])


def build_index(data_dir="data") -> pd.DataFrame:
    """One row per measurement, sorted by time.

    Columns: t_ns, t (s since first measurement), sensor, path, gnss_row.
    sensor is 'radar1'..'radar8', 'lidar0'..'lidar2' or 'gnss'.
    """
    data_dir = Path(data_dir)
    rows = []

    for d in sorted((data_dir / "20241205_radar_pcd").glob("*_radar*")):
        sensor = "radar" + d.name.split("_radar")[-1]
        for f in d.glob("*.pcd"):
            rows.append((int(f.stem), sensor, str(f), -1))

    for d in sorted((data_dir / "20241205_lidar_pcd" / "20241205").glob("lidar*")):
        for f in d.glob("*.pcd"):
            rows.append((_sec_str_to_ns(f.stem), d.name, str(f), -1))

    gnss = load_gnss(data_dir)
    for i, t_ns in enumerate(gnss["t_ns"]):
        rows.append((int(t_ns), "gnss", "", i))

    idx = pd.DataFrame(rows, columns=["t_ns", "sensor", "path", "gnss_row"])
    idx = idx.sort_values("t_ns", kind="stable").reset_index(drop=True)
    idx["t"] = (idx["t_ns"] - idx["t_ns"].iloc[0]) / 1e9
    return idx


def load_gnss(data_dir="data") -> pd.DataFrame:
    """GNSS table with clean column names, t_ns, and a 'fix' flag."""
    path = Path(data_dir) / "20241205160828_GNSS.txt"
    df = pd.read_csv(path, skipinitialspace=True, dtype={"TimeStamp (s)": str})
    df.columns = [c.split(" (")[0].lower() for c in df.columns]
    df["t_ns"] = df["timestamp"].map(_sec_str_to_ns)
    df["fix"] = (df["latitude"] != 0) & (df["longitude"] != 0)
    return df


def group_radar(idx: pd.DataFrame, ref="radar1", window=0.025) -> list[dict]:
    """Group the 8 radars into cycles for 'all radars together' RANSAC.

    For each scan of the reference radar, take the closest scan of every other
    radar within +-window seconds. Returns a list of {'t': ..., 'radar3': path, ...}.
    At 20 Hz the scans in a group are at most ~25 ms apart, which is fine for
    ego-velocity (the car barely changes speed in that time).
    """
    radar = idx[idx["sensor"].str.startswith("radar")]
    by_sensor = {s: g[["t", "path"]].to_numpy() for s, g in radar.groupby("sensor")}
    groups = []
    for t_ref, p_ref in by_sensor[ref]:
        g = {"t": float(t_ref), ref: p_ref}
        for s, arr in by_sensor.items():
            if s == ref:
                continue
            ts = arr[:, 0].astype(float)
            k = int(np.argmin(np.abs(ts - t_ref)))
            if abs(ts[k] - t_ref) <= window:
                g[s] = arr[k, 1]
        groups.append(g)
    return groups


def estimate_offset(t_a, v_a, t_b, v_b, max_lag=1.0, step=0.01):
    """Clock offset of sensor B relative to sensor A, from speed curves.

    Returns (offset, lags, scores). Adding `offset` to B's timestamps lines B
    up with A. Needs some speed changes in the data (start, stop, braking);
    at constant speed the peak is flat and the result means nothing.
    """
    t_a, v_a, t_b, v_b = map(np.asarray, (t_a, v_a, t_b, v_b))
    lo = max(t_a.min(), t_b.min()) + max_lag
    hi = min(t_a.max(), t_b.max()) - max_lag
    grid = np.arange(lo, hi, step)
    a = np.interp(grid, t_a, v_a)

    lags = np.arange(-max_lag, max_lag + step / 2, step)
    scores = np.array([np.corrcoef(a, np.interp(grid, t_b + lag, v_b))[0, 1]
                       for lag in lags])
    return lags[np.argmax(scores)], lags, scores


if __name__ == "__main__":
    import sys

    idx = build_index(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(idx.groupby("sensor")["t"].agg(["count", "min", "max"]).round(2))
