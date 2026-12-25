"""EKF on a synthetic drive. Run: python -m pytest"""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from infofuse.geometry import rot2d
from infofuse.kf import Model, ctrv_f, ctrv_jacobian, ctrv_noise, fit_rigid_2d, run

DT = 0.05
# noise of drive(), and process noise for its 1 m/s^2 start and yaw-rate steps (harsher than the car)
SIM = {"r_std": {"radar": (0.05, 0.02), "lidar": (0.05, 0.02), "gnss": (0.3, 0.3)},
       "model": Model(ctrv_f, ctrv_jacobian, partial(ctrv_noise, sigma_a=0.5, sigma_alpha=0.3))}


def drive(seed=0, gnss_theta=0.7, gnss_t=(5.0, -3.0), noise=1.0):
    """Stand 2 s, straight 10 s, turn left 90 deg in 8 s, straight 10 s, at up to 2 m/s.

    Returns the true states at DT and a measurement table: radar at 20 Hz, lidar at 10 Hz
    (both v, w with noise) and GNSS at 5 Hz from 6 s on, in a frame rotated by gnss_theta and
    shifted by gnss_t relative to the start frame. noise scales all measurement noise.
    """
    rng = np.random.default_rng(seed)
    noisy = lambda std, n=None: noise * rng.normal(0, std, n)
    t = np.arange(0, 30, DT)
    v = np.clip(t - 2, 0, 2)
    w = np.where((t >= 12) & (t < 20), np.pi / 2 / 8, 0.0)
    x = [np.array([0, 0, 0, v[0], w[0]])]
    for k in range(1, len(t)):
        s = ctrv_f(x[-1], DT)
        s[3:] = v[k], w[k]
        x.append(s)
    x = np.array(x)

    rows = []
    for k in range(len(t)):
        rows.append((t[k], "radar", v[k] + noisy(0.05), w[k] + noisy(0.02)))
        if k % 2 == 0:
            rows.append((t[k], "lidar", v[k] + noisy(0.05), w[k] + noisy(0.02)))
        if k % 4 == 0 and t[k] >= 6:
            g = rot2d(gnss_theta).T @ (x[k, :2] - gnss_t) + noisy(0.3, 2)
            rows.append((t[k], "gnss", *g))
    meas = pd.DataFrame(rows, columns=["t", "sensor", "z1", "z2"])
    return t, x, meas


def at(out, t, cols):
    """Filter output at the true times (last row per time)."""
    last = out.groupby("t").last()
    return np.column_stack([np.interp(t, last.index, last[c]) for c in cols])


def test_ctrv_straight_limit_is_continuous():
    x = np.array([1.0, 2.0, 0.3, 2.0, 0.0])
    turning = x.copy()
    turning[4] = 2e-4                    # just above the straight-line threshold
    np.testing.assert_allclose(ctrv_f(x, 0.1)[:2], ctrv_f(turning, 0.1)[:2], atol=1e-4)
    np.testing.assert_allclose(ctrv_jacobian(x, 0.1), ctrv_jacobian(turning, 0.1), atol=1e-4)


@pytest.mark.parametrize("w", [0.0, 0.4, -1.2])
def test_ctrv_jacobian_matches_finite_differences(w):
    # eps above the straight-line threshold: that branch is only the w -> 0 limit of x, y
    x, dt, eps = np.array([1.0, -2.0, 0.8, 3.0, w]), 0.1, 1e-3
    numeric = np.column_stack([(ctrv_f(x + e, dt) - ctrv_f(x - e, dt)) / (2 * eps) for e in eps * np.eye(5)])
    np.testing.assert_allclose(ctrv_jacobian(x, dt), numeric, atol=1e-6)


def test_fit_rigid_2d_recovers_transform():
    src = np.random.default_rng(1).uniform(-10, 10, (20, 2))
    theta, t = fit_rigid_2d(src, src @ rot2d(-2.5).T + [3, 4])
    assert theta == pytest.approx(-2.5)
    np.testing.assert_allclose(t, [3, 4], atol=1e-9)


@pytest.mark.parametrize("noise, max_err, yaw_err", [(0.0, 0.2, 1e-3), (1.0, 3.0, 0.1)])
def test_velocity_sensors_follow_the_path(noise, max_err, yaw_err):
    # noise-free: 5 cm (radar, 20 Hz) / 11 cm (lidar, 10 Hz) offset, the filtered v lags during the
    # 2 s acceleration (constant-velocity prior), then stays constant
    # with noise the error is a heading random walk: 0.1-2.1 m over seeds 0-5 on a ~45 m drive
    t, x, meas = drive(noise=noise)
    for use in (["radar"], ["lidar"], ["radar", "lidar"]):
        out = run(meas, use=use, **SIM)
        assert set(out["sensor"]) == set(use)
        err = np.hypot(*(at(out, t, ["x", "y"]) - x[:, :2]).T)
        assert err.max() < max_err, use
        assert out["yaw"].iloc[-1] == pytest.approx(np.pi / 2, abs=yaw_err)


def test_gnss_is_aligned_and_used():
    t, x, meas = drive()
    out = run(meas, **SIM)
    assert out.attrs["gnss_theta"] == pytest.approx(0.7, abs=0.1)
    used = out[out["sensor"] == "gnss"]["nis"].notna()
    assert 0 < used.sum() < len(used)                     # the first fixes only align
    late = t > 15
    err = np.hypot(*(at(out, t, ["x", "y"]) - x[:, :2])[late].T)
    assert err.max() < 0.6
    # NIS of a well-tuned filter averages the measurement dimension (2)
    assert 1 < out["nis"].mean() < 3


def test_gnss_only_runs_in_gnss_frame():
    t, x, meas = drive(gnss_theta=0.0, gnss_t=(0.0, 0.0))
    out = run(meas, use=["gnss"], **SIM)
    assert out.attrs["frame"] == "gnss" and set(out["sensor"]) == {"gnss"}
    late = t > 22                                          # after the turn has settled
    err = np.hypot(*(at(out, t, ["x", "y"]) - x[:, :2])[late].T)
    assert err.max() < 0.8
    assert out["yaw"].iloc[-1] == pytest.approx(np.pi / 2, abs=0.2)


def test_rejects_unknown_sensor():
    with pytest.raises(ValueError):
        run(drive()[2], use=["camera"])


def test_merge_subtracts_lags_and_sorts():
    from infofuse.kf_inputs import LAG, gnss_rows, merge, velocity_rows

    radar = velocity_rows(pd.DataFrame({"t": [0.0, 0.5], "vx": [1.0, np.nan], "w": [0.1, 0.2]}), "radar")
    lidar = velocity_rows(pd.DataFrame({"t": [0.1], "t_mid": [0.4], "vx": [2.0], "w": [0.3]}), "lidar", "t_mid")
    gnss = gnss_rows(pd.DataFrame({"t_ns": [10**9 + 500_000_000], "x": [3.0], "y": [4.0]}), t0_ns=10**9)
    out = merge([radar, lidar, gnss])
    assert out["sensor"].tolist() == ["radar", "gnss", "lidar"]      # NaN radar row dropped
    np.testing.assert_allclose(out["t"], [0.0, 0.5 - LAG["gnss"], 0.4 - LAG["lidar"]])
    assert merge([radar, lidar, gnss], lags=False)["t"].tolist() == [0.0, 0.4, 0.5]
