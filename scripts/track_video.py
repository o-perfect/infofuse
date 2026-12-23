"""Video: tracked objects as 3D boxes on the camera image, next to the view from above.

Run: python -m scripts.track_video [--frames FOLDER] [--from T] [--to T]
FOLDER: camera frames as .jpg, file name = Unix time in microseconds, "_60fr" after it is fine (default data/cameras/60fr_jpg).
Needs derived/tracks_radar+lidar.csv (scripts.fused_tracking), derived/kf_radar+lidar+gnss.csv
(scripts.fuse_ego), radar_detections.csv and lidar_detections.csv.
Saves derived/figures/track_video.mp4.

The camera is only used to look at the tracks. Boxes are made from the track: centre = track position,
heading = track velocity, length = typical size of the lidar clusters on the track, fixed height.
Known: boxes fed by the radar are ~1.4 deg too far left (radar mounting yaw, not corrected).
A track without detections stays in the video, moved by the prediction only, until its last detection:
the stretches longer than GAP are printed at the end, to comment on them.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from infofuse.camera import box_corners, load_camera, project
from infofuse.paths import DATA, FIGURES
from infofuse.tracking import pose_at, rot
from sync import build_index

DERIVED = DATA / "derived"
CAMERA_LAG = 0.0               # [s] subtracted from the camera times, never measured
HEIGHT = 720                   # [px] of the video; the view from above is a square of this side
VIEW = 40.0                    # [m] from bottom to top of the view from above
CAR_AT = 0.68                  # our car, fraction of the height from the top
FPS = 20                       # camera rate; a missing frame is replaced by repeating the one before
TRAIL = 3.0                    # [s] past of the track in the view from above
GROUND_Z, BOX_HEIGHT = -0.33, 1.7       # [m]
BOX_WIDTH = 0.8                # [m]
BOX_LENGTH = (0.8, 3.0)        # [m] limits; the first one if the lidar never saw the object
GAP = 0.5                      # [s] without detections, only for the printed list: nothing is hidden
MATCH = 1.5                    # [m] lidar cluster to track, for the box length
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
RADAR_COLOR, LIDAR_COLOR, GREY, DARK = (0, 165, 242), (224, 125, 37), (205, 205, 205), (40, 40, 40)   # BGR
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def bgr(color):
    return tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))


def text(image, label, at, color, scale = 0.55):
    """Text with a white outline, readable on any background."""
    at = (int(at[0]), int(at[1]))
    cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def to_vehicle(xy, pose):
    """Start frame -> vehicle frame at pose (x, y, yaw)."""
    return (np.asarray(xy, float) - pose[:2]) @ rot(pose[2])


def load_tracks():
    """{id: table} of the confirmed tracks, from the confirmation to the last hit."""
    tracks = pd.read_csv(DERIVED / "tracks_radar+lidar.csv")
    last_hit = tracks[tracks["hit"]].groupby("id")["t"].max()
    tracks = tracks[tracks["confirmed"] & (tracks["t"] <= tracks["id"].map(last_hit))]
    return dict(iter(tracks.groupby("id")))


def track_length(track, lidar, pose):
    """Median size of the lidar clusters on the track."""
    sizes = []
    for h in track[track["hit"] & (track["sensor"] == "lidar")].itertuples():
        near = lidar[np.abs(lidar["t"] - h.t) < 1e-3]
        x, y = to_vehicle([h.x, h.y], np.array(pose_at(pose, h.t)))
        near = near[np.hypot(near["x"] - x, near["y"] - y) < MATCH]
        sizes += list(near[["length", "width"]].max(axis = 1))
    return float(np.clip(np.median(sizes), *BOX_LENGTH)) if sizes else BOX_LENGTH[0]


def state_at(track, t):
    """(x, y, vx, vy) at time t, None outside the track."""
    if not track["t"].iloc[0] <= t <= track["t"].iloc[-1]:
        return None
    return np.array([np.interp(t, track["t"], track[k]) for k in ("x", "y", "vx", "vy")])


def draw_box(image, cam, xy, velocity, length, color, label):
    corners = box_corners(*xy, np.arctan2(velocity[1], velocity[0]), length, BOX_WIDTH,
                          GROUND_Z, GROUND_Z + BOX_HEIGHT)
    uv = project(corners, cam)
    if np.isnan(uv).any() or uv[:, 0].max() < 0 or uv[:, 0].min() > cam.size[0]:
        return
    for a, b in EDGES:
        cv2.line(image, tuple(uv[a].astype(int).tolist()), tuple(uv[b].astype(int).tolist()), color, 2, cv2.LINE_AA)
    text(image, label, (np.clip(uv[:, 0].min(), 5, cam.size[0] - 130), max(uv[:, 1].min() - 8, 50)), color)


def gaps(tracks):
    """Stretches longer than GAP between two detections of a drawn track: table id, start, end, seconds."""
    rows = []
    for k, track in tracks.items():
        hits = track["t"][track["hit"]].to_numpy()
        rows += [(k, a, b, b - a) for a, b in zip(hits[:-1], hits[1:]) if b - a > GAP]
    return pd.DataFrame(rows, columns = ["id", "start", "end", "seconds"]).sort_values("start")


def read_image(path):
    """cv2.imread fails on Windows when the folder name has an accent."""
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def frame_time_us(path):
    """1733386108448355.jpg or 1733386108448355_60fr.jpg -> 1733386108448355."""
    return int(path.stem.split("_")[0])


def pixel(xy):
    """Vehicle frame -> view from above (x up, y left)."""
    scale = HEIGHT / VIEW
    return int(HEIGHT / 2 - xy[1] * scale), int(HEIGHT * CAR_AT - xy[0] * scale)


def draw_background(radar, lidar):
    """View from above: range circles, our car and the detections of this moment."""
    top = np.full((HEIGHT, HEIGHT, 3), 255, np.uint8)
    for r in range(10, int(VIEW), 10):
        cv2.circle(top, pixel((0, 0)), int(r * HEIGHT / VIEW), GREY, 1, cv2.LINE_AA)
        text(top, f"{r} m", pixel((r + 0.3, 0)), (140, 140, 140), 0.45)
    cv2.rectangle(top, pixel((2.0, 0.6)), pixel((-0.6, -0.6)), DARK, -1)
    for table, color in ((radar, RADAR_COLOR), (lidar, LIDAR_COLOR)):
        for d in table.itertuples():
            cv2.circle(top, pixel((d.x, d.y)), 4, color, -1, cv2.LINE_AA)
    for k, (name, color) in enumerate((("radar detection", RADAR_COLOR), ("lidar detection", LIDAR_COLOR))):
        cv2.circle(top, (16, HEIGHT - 40 + 22 * k), 4, color, -1, cv2.LINE_AA)
        text(top, name, (28, HEIGHT - 35 + 22 * k), DARK, 0.45)
    return top


parser = argparse.ArgumentParser()
parser.add_argument("--frames", type = Path, default = DATA / "cameras" / "60fr_jpg")
parser.add_argument("--from", dest = "start", type = float, default = 0.0)
parser.add_argument("--to", dest = "end", type = float, default = np.inf)
args = parser.parse_args()

t0_ns = int(build_index(DATA)["t_ns"].iloc[0])
frames = sorted(args.frames.glob("*.jpg"), key = frame_time_us)
frame_t = np.array([(frame_time_us(f) * 1000 - t0_ns) / 1e9 for f in frames]) - CAMERA_LAG
frames = [(f, t) for f, t in zip(frames, frame_t) if args.start <= t <= args.end]
if len(frames) < 2:
    raise SystemExit(f"no camera frames in {args.frames} between {args.start} and {args.end} s")
pose = pd.read_csv(DERIVED / "kf_radar+lidar+gnss.csv")[["t", "x", "y", "yaw"]].drop_duplicates("t", keep = "last")
radar, lidar = (pd.read_csv(DERIVED / f"{s}_detections.csv") for s in ("radar", "lidar"))
tracks = load_tracks()
length = {k: track_length(g, lidar, pose) for k, g in tracks.items()}
by_length = sorted(tracks, key = lambda k: len(tracks[k]), reverse = True)
colors = {k: bgr(COLORS[n % len(COLORS)]) for n, k in enumerate(by_length)}

h, w = read_image(frames[0][0]).shape[:2]
cam = load_camera(size = (HEIGHT * w // h, HEIGHT))
FIGURES.mkdir(parents = True, exist_ok = True)
out = FIGURES / "track_video.mp4"
# relative path: no accents from the folders above the repo
video = cv2.VideoWriter(os.path.relpath(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (cam.size[0] + HEIGHT, HEIGHT))
if not video.isOpened():
    raise SystemExit(f"cannot write {out}")
written = 0
for n, (path, t) in enumerate(frames):
    image = cv2.resize(read_image(path), cam.size, interpolation = cv2.INTER_AREA)
    car = np.array(pose_at(pose, t))
    top = draw_background(radar[np.abs(radar["t"] - t) < 0.03], lidar[np.abs(lidar["t"] - t) < 0.06])
    for k, track in tracks.items():
        state = state_at(track, t)
        if state is None:
            continue
        xy, velocity = to_vehicle(state[:2], car), state[2:] @ rot(car[2])
        label = f"#{k}  {np.hypot(*velocity):.1f} m/s"
        draw_box(image, cam, xy, velocity, length[k], colors[k], label)
        trail = track[(track["t"] > t - TRAIL) & (track["t"] <= t)][["x", "y"]].to_numpy()
        points = np.array([pixel(p) for p in to_vehicle(trail, car)] + [pixel(xy)], np.int32)
        cv2.polylines(top, [points], False, colors[k], 2, cv2.LINE_AA)
        cv2.circle(top, pixel(xy), 9, colors[k], 2, cv2.LINE_AA)
        text(top, label, (pixel(xy)[0] + 13, pixel(xy)[1] + 5), colors[k], 0.45)
    text(image, f"t = {t:.1f} s", (15, HEIGHT - 15), DARK, 0.7)
    until = frames[n + 1][1] if n + 1 < len(frames) else t + 1 / FPS
    while written < round((until - frames[0][1]) * FPS):
        video.write(np.hstack([image, top]))
        written += 1
    if n % 200 == 0:
        print(f"  frame {n} / {len(frames)}", flush = True)
video.release()
print(f"{len(frames)} camera frames, {written / FPS:.1f} s, saved {out}")
print(f"drawn without detections for more than {GAP} s:\n{gaps(tracks).round(1).to_string(index = False)}")
