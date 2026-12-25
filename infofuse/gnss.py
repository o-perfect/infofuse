"""GNSS positions in a flat local frame (x east, y north), bad rows removed (README, known data issues)."""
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
    """Fix rows of infofuse.sync.load_gnss() from good_from_ns on whose lat/lon changed since the fix before."""
    fix = gnss[gnss["fix"]]
    moved = (fix["latitude"].diff() != 0) | (fix["longitude"].diff() != 0)
    return fix[moved & (fix["t_ns"] >= good_from_ns)].reset_index(drop=True)


def load_gnss_local(data_dir=DATA, good_from_ns=GOOD_FROM_NS) -> pd.DataFrame:
    """Cleaned GNSS rows with x, y [m] around the first kept row (origin in .attrs lat0, lon0)."""
    df = clean(load_gnss(data_dir), good_from_ns)
    lat0, lon0 = df["latitude"].iloc[0], df["longitude"].iloc[0]
    df["x"], df["y"] = latlon_to_local(df["latitude"], df["longitude"], lat0, lon0)
    df.attrs.update(lat0=lat0, lon0=lon0)
    return df
