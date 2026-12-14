"""GNSS conversion and cleaning on synthetic data. Run: python -m pytest"""
import numpy as np
import pandas as pd

from infofuse.gnss import clean, latlon_to_local


def test_one_degree_matches_standard_series_at_31_deg():
    # Length of one degree from the usual series expansions (WGS84).
    phi = np.deg2rad(31.0)
    m_per_deg_lat = 111132.954 - 559.822 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
    m_per_deg_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi) + 0.118 * np.cos(5 * phi)
    x, y = latlon_to_local(31.0 + 1e-4, 121.0 + 1e-4, 31.0, 121.0)
    np.testing.assert_allclose([x, y], [1e-4 * m_per_deg_lon, 1e-4 * m_per_deg_lat], rtol=1e-4)
    assert latlon_to_local(31.0, 121.0, 31.0, 121.0) == (0.0, 0.0)


def test_clean_drops_no_fix_early_and_repeated_rows():
    gnss = pd.DataFrame({
        "t_ns":      [10, 20, 30, 40, 50, 60],
        "latitude":  [0.0, 31.0, 31.1, 31.1, 31.2, 31.2],
        "longitude": [0.0, 121.0, 121.0, 121.0, 121.0, 121.1],
    })
    gnss["fix"] = gnss["latitude"] != 0
    out = clean(gnss, good_from_ns=30)
    # 10: no fix, 20: before the cut, 40: same lat/lon as 30
    assert out["t_ns"].tolist() == [30, 50, 60]
