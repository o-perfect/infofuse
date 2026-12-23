"""Radar, lidar and GNSS measurements in one time-sorted table for infofuse.kf.run().

Times are seconds since the first measurement of build_index(), the same t as radar_ego.csv and
lidar_odom.csv. The radar is the time reference; LAG is subtracted from the other sensors' times
(both found by speed cross-correlation against the radar, see README "Known data issues"):
- lidar 0.14 s: on the ICP velocities stamped at t_mid (fix/lidar-timing). If lidar_odom.csv has
  no t_mid column, t is used (~9 ms earlier, within the accuracy of the lag).
- GNSS 0.36 s: found on the speed; assumed to hold for the position too.
"""
import pandas as pd

from infofuse.gnss import load_gnss_local
from infofuse.paths import DATA

LAG = {"radar": 0.0, "lidar": 0.14, "gnss": 0.36}    # [s] subtracted from the sensor's t
RADAR = DATA / "derived" / "radar_ego.csv"
LIDAR = DATA / "derived" / "lidar_odom.csv"
COLUMNS = ["t", "sensor", "z1", "z2"]


def velocity_rows(df, sensor, t_col="t"):
    """Rows (t, sensor, vx, w) from an ego-velocity table, failed fits dropped."""
    df = df.dropna(subset=[t_col, "vx", "w"])
    return pd.DataFrame({"t": df[t_col].to_numpy(), "sensor": sensor,
                         "z1": df["vx"].to_numpy(), "z2": df["w"].to_numpy()})


def gnss_rows(gnss, t0_ns):
    """Rows (t, 'gnss', x, y) from load_gnss_local(), t in s since t0_ns."""
    return pd.DataFrame({"t": (gnss["t_ns"].to_numpy() - t0_ns) / 1e9, "sensor": "gnss",
                         "z1": gnss["x"].to_numpy(), "z2": gnss["y"].to_numpy()})


def merge(parts, lags=True):
    """Concatenate sensor tables, subtract LAG if lags, sort by time (stable)."""
    meas = pd.concat(parts, ignore_index=True)[COLUMNS]
    if lags:
        meas["t"] = meas["t"] - meas["sensor"].map(LAG).fillna(0.0)
    return meas.sort_values("t", kind="stable").reset_index(drop=True)


def load_measurements(lags=True, data_dir=DATA, radar=RADAR, lidar=LIDAR):
    """All three sensors. Needs radar_ego.csv (scripts.radar_ego) and lidar_odom.csv
    (scripts.lidar_odometry)."""
    from sync import build_index

    lidar_df = pd.read_csv(lidar)
    t0_ns = int(build_index(data_dir)["t_ns"].iloc[0])
    parts = [velocity_rows(pd.read_csv(radar), "radar"),
             velocity_rows(lidar_df, "lidar", "t_mid" if "t_mid" in lidar_df else "t"),
             gnss_rows(load_gnss_local(data_dir), t0_ns)]
    return merge(parts, lags)
