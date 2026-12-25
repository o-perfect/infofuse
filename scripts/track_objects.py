"""Multi-object tracking (GNN + KF) on the whole sequence.

1. Radar only, lidar only and radar + lidar, same ego pose and settings.
2. Radar only, with the radar ego pose, for several confirm/delete settings.
Run: python -m scripts.track_objects [--radar-pose]    (pose of part 1: fused KF, or the integrated radar velocity)
Needs radar_ego.csv, kf_radar+lidar+gnss.csv, radar_detections.csv, lidar_detections.csv, lidar_steps.csv.
Saves tracks_<sensors>.csv, tracking_compare.csv, radar_tracks.csv, radar_tracking_compare.csv,
figures/fused_tracking.png, radar_tracking.png.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infofuse.geometry import integrate_ego, pose_at, to_world
from infofuse.kf import load_pose
from infofuse.paths import DERIVED, LIDAR_DET, LIDAR_STEPS, RADAR_DET, RADAR_EGO
from infofuse.plotting import INK, MUTED, PALETTE, save, style
from infofuse.tracking import M_HITS, T_CONFIRM, T_DELETE, confirmed_part, run, track_spans

LONG, SHORT = 5.0, 2.0      # [s] long tracks; confirmed tracks shorter than SHORT are probably ghosts
SETTINGS = [(6, 0.5, 1.5), (6, 0.5, 2.5), (8, 1.0, 1.5), (8, 1.0, 2.5)]   # (hits, in [s], delete after [s])


def compare_sensors(times, pose, radar, lidar, lidar_times):
    """Part 1: tracks and summary for radar, lidar and radar + lidar."""
    with_lidar = {"lidar_times": lidar_times, "lidar_det": lidar}
    runs = {"radar": run(times, pose, radar),
            "lidar": run(times, pose, radar.iloc[:0], **with_lidar),
            "radar+lidar": run(times, pose, radar, **with_lidar)}
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(20, 7), sharex=True, sharey=True)
    for ax, (name, tracks) in zip(axes, runs.items()):
        tracks.to_csv(DERIVED / f"tracks_{name}.csv", index=False, float_format="%.4f")
        hits = tracks[tracks["confirmed"] & tracks["hit"]]
        span = track_spans(tracks)
        long_hits = hits[hits["id"].isin(span.index[span["duration"] >= LONG])]
        nis = {s: g["d2"].mean() for s, g in long_hits.groupby("sensor")}
        rows.append({"sensors": name, "confirmed": len(span), "long": int((span["duration"] >= LONG).sum()),
                     "short": int((span["duration"] < SHORT).sum()), "track_time_s": span["duration"].sum(),
                     "nis_radar_3dof": nis.get("radar"), "nis_lidar_2dof": nis.get("lidar")})
        print(f"{name}: longest confirmed tracks\n{span.head(10).round(1).to_string()}")
        cx, cy, _ = pose_at(pose, hits["t"])
        dist = np.hypot(hits["x"] - cx, hits["y"] - cy)
        for n, k in enumerate(span.index):
            m = hits["id"] == k
            top = n < len(PALETTE)
            ax.plot(hits["t"][m], dist[m], lw=2 if top else 1, color=PALETTE[n] if top else "#999999",
                    label=f"track {k} ({span.loc[k, 'duration']:.0f} s)" if top else None)
        ax.set_title(name, loc="left")
        ax.set_xlabel("time (s)")
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("distance from the car (m)")
    fig.tight_layout()
    save(fig, "fused_tracking.png")
    table = pd.DataFrame(rows)
    table.to_csv(DERIVED / "tracking_compare.csv", index=False, float_format="%.3f")
    print(table.round(2).to_string(index=False))


def compare_row(tracks, setting):
    span = track_spans(tracks)
    long_ids = span.index[span["duration"] >= LONG]
    nis = tracks.loc[tracks["id"].isin(long_ids) & tracks["confirmed"] & tracks["hit"], "d2"].dropna()
    return {"M": setting[0], "t_confirm_s": setting[1], "t_delete_s": setting[2],
            "tracks_started": tracks["id"].nunique(), "confirmed": len(span),
            "confirmed_long": len(long_ids), "confirmed_short": int((span["duration"] < SHORT).sum()),
            "long_median_s": span.loc[long_ids, "duration"].median(),
            "nis_long_mean": nis.mean(), "nis_long_median": nis.median(), "nis_updates": len(nis)}


def compare_settings(times, pose, det):
    """Part 2: radar-only tracks for each of SETTINGS; the default setting is saved and plotted."""
    rows, runs = [], {}
    for setting in SETTINGS:
        runs[setting] = run(times, pose, det, *setting)
        rows.append(compare_row(runs[setting], setting))
    table = pd.DataFrame(rows)
    table.to_csv(DERIVED / "radar_tracking_compare.csv", index=False, float_format="%.3f")
    print(table.round(2).to_string(index=False))

    default = (M_HITS, T_CONFIRM, T_DELETE)
    tracks = runs[default] if default in runs else run(times, pose, det)
    tracks.to_csv(DERIVED / "radar_tracks.csv", index=False, float_format="%.4f")
    span = track_spans(tracks)
    print(f"default {M_HITS} hits in {T_CONFIRM} s, delete {T_DELETE} s; longest confirmed tracks:")
    print(span.head(10).round(1).to_string())

    conf = confirmed_part(tracks)
    cx, cy, _ = pose_at(pose, conf["t"])
    dist = np.hypot(conf["x"] - cx, conf["y"] - cy)
    top = list(span.index[:len(PALETTE)])
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    ax[0].scatter(det["t"], np.hypot(det["x"], det["y"]), s=4, color=MUTED, label="detections")
    ax[1].scatter(*to_world(pose_at(pose, det["t"]), det["x"], det["y"]), s=4, color=MUTED)
    for k in span.index:
        m = (conf["id"] == k).to_numpy()
        color, lw, label = ("#666666", 1, None)
        if k in top:
            color, lw, label = PALETTE[top.index(k)], 2, f"track {k} ({span.loc[k, 'duration']:.0f} s)"
        ax[0].plot(conf["t"][m], dist[m], color=color, lw=lw, label=label)
        ax[1].plot(conf["x"][m], conf["y"][m], color=color, lw=lw)
    ax[1].plot(pose["x"], pose["y"], color=INK, lw=2.5, label="our car (radar pose)")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("distance from the car (m)")
    ax[0].set_title(f"Confirmed radar tracks, {M_HITS} hits in {T_CONFIRM} s, delete after {T_DELETE} s", loc="left")
    ax[0].legend(frameon=False, fontsize=8, loc="upper right")
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("x (m, start frame)")
    ax[1].set_ylabel("y (m)")
    ax[1].legend(frameon=False, loc="upper left")
    style(*ax)
    fig.tight_layout()
    save(fig, "radar_tracking.png")


ego, radar_det = pd.read_csv(RADAR_EGO), pd.read_csv(RADAR_DET)
times, radar_pose = ego["t"].to_numpy(), integrate_ego(ego)
print(f"{len(times)} radar steps, {radar_det['t'].nunique()} with detections, {len(radar_det)} detections")
use_radar_pose = "--radar-pose" in sys.argv
print("ego pose (part 1):", "radar" if use_radar_pose else "KF radar + lidar + GNSS")
compare_sensors(times, radar_pose if use_radar_pose else load_pose(), radar_det, pd.read_csv(LIDAR_DET),
                pd.read_csv(LIDAR_STEPS)["t"].to_numpy())
compare_settings(times, radar_pose, radar_det)
