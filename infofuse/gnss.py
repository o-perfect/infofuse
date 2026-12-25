"""GNSS positions in a local metric frame (x east, y north), bad rows removed.

What the raw GNSS table looks like (see data/README.md, "GNSS"):
- no fix (lat/lon = 0) until ~11.4 s
- after the first fix the position still jumps 1-4.5 m within 0.1-0.4 s
  (4-19 m/s, radar says ~0.5 m/s) until 1733386127.14; from the next row on
  (1733386127.58, ~19.3 s) steps fit the radar speed
- some rows repeat the previous lat/lon exactly 0.06-0.13 s later: the position
  was not updated, so they are not new position measurements
- altitude drifts ~18 m: not used

The local frame is flat (equirectangular with WGS84 radii at the origin), fine
for a ~40 m drive. Yaw is kept raw (deg): it turns the same way as the radar
yaw rate, but is ~18 deg off the driving direction on the straight part.
"""
import numpy as np
import pandas as pd

from infofuse.paths import DATA
from infofuse.sync import load_gnss

WGS84_A = 6378137.0                 # [m] semi-major axis
WGS84_E2 = 6.69437999014e-3         # first eccentricity squared
GOOD_FROM_NS = 1733386127_580000000  # first row after the start-up jumps


def latlon_to_local(lat, lon, lat0, lon0):
    """Degrees -> (x east, y north) [m] around (lat0, lon0)."""
    phi0 = np.deg2rad(lat0)
    w = 1 - WGS84_E2 * np.sin(phi0) ** 2
    r_north = WGS84_A * (1 - WGS84_E2) / w**1.5       # meridian radius
    r_east = WGS84_A / np.sqrt(w)                       # prime vertical radius
    x = r_east * np.cos(phi0) * np.deg2rad(np.asarray(lon) - lon0)
    y = r_north * np.deg2rad(np.asarray(lat) - lat0)
    return x, y


def clean(gnss: pd.DataFrame, good_from_ns=GOOD_FROM_NS) -> pd.DataFrame:
    """Keep fix rows from good_from_ns on whose lat/lon changed since the row before.

    gnss is the table from infofuse.sync.load_gnss(). The repeat check runs on all fix
    rows, so a repeated position right after the cut is dropped too.
    """
    fix = gnss[gnss["fix"]]
    moved = (fix["latitude"].diff() != 0) | (fix["longitude"].diff() != 0)
    return fix[moved & (fix["t_ns"] >= good_from_ns)].reset_index(drop=True)


def load_gnss_local(data_dir=DATA, good_from_ns=GOOD_FROM_NS) -> pd.DataFrame:
    """Cleaned GNSS rows with x, y [m] around the first kept row.

    Columns: t_ns, x, y, velocity, yaw (raw deg) and the original columns.
    The origin is in .attrs['lat0'], .attrs['lon0'].
    """
    df = clean(load_gnss(data_dir), good_from_ns)
    lat0, lon0 = df["latitude"].iloc[0], df["longitude"].iloc[0]
    df["x"], df["y"] = latlon_to_local(df["latitude"], df["longitude"], lat0, lon0)
    df.attrs.update(lat0=lat0, lon0=lon0)
    return df
