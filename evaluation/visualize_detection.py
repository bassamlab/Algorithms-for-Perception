"""Per-frame rerun.io overlay of every detection fitter on LUMPI, plus a
per-fitter Kalman tracker to show what smoothing buys.

Logs the raw LUMPI point cloud (colored by sensor id), each labelled vehicle's
GT box, the raw per-frame fit from each detector at `world/fit/{name}/box`,
and (unless `--no-track`) the tracked output at `world/track/{name}/box`. The
rerun timeline is keyed on the LUMPI frame index so the blueprint panel can
toggle fitters and trackers on and off and scrub across the recording.

Reuses constants and helpers from `evaluation/detection.py` so the geometry
shown matches what the benchmark scores. Tracking goes through the shared
`KalmanTracker` from `detection_and_tracking/helper_kalman_tracker.py` so the
viewer and the demo agree on the motion model.

Usage:
    python evaluation/visualize_detection.py                # spawn viewer
    python evaluation/visualize_detection.py --measurement 5
    python evaluation/visualize_detection.py --max-frames 20
    python evaluation/visualize_detection.py --no-track     # detections only
    python evaluation/visualize_detection.py --save out.rrd # write recording
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rerun as rr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "vendor" / "LUMPI-SDK-Python"))
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))
sys.path.insert(0, str(PROJECT_ROOT / "detection_and_tracking"))

from objects.LumpiParser import LumpiParser

from detection import (
    FITTERS,
    LUMPI_ROOT,
    MEASUREMENT,
    VEHICLE_CLASSES,
    crop_to_box,
    lidar_origins,
)
from helper_kalman_tracker import KalmanTracker

MIN_POINTS = 5
DT_DEFAULT = 0.1  # LUMPI is ~10 Hz
GATE_DIST = 3.0  # NN association gate (m), matches the kalman demo
MAX_MISSES = 5  # frames a track may go unmatched before deletion

GT_COLOR = (0, 220, 0)
FITTER_COLORS = {
    "baseline": (200, 200, 200),
    "CHRC": (255, 120, 0),
    "LSF": (0, 160, 255),
    "LSJ": (220, 60, 220),
    "MOA": (255, 230, 0),
}


def yaw_to_quat_xyzw(yaw):
    """Rotation about +Z by `yaw` (radians) as an xyzw quaternion."""
    return np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])


def sensor_colors(sensor_ids):
    """Stable per-sensor RGB color from a small palette, indexed by sensor id."""
    palette = np.array(
        [
            [200, 80, 80],
            [80, 200, 80],
            [80, 80, 200],
            [200, 200, 80],
            [80, 200, 200],
            [200, 80, 200],
        ],
        dtype=np.uint8,
    )
    return palette[sensor_ids.astype(np.int64) % len(palette)]


def log_boxes(path, centers, half_sizes, yaws, color, labels):
    if not centers:
        rr.log(path, rr.Clear(recursive=False))
        return
    rr.log(
        path,
        rr.Boxes3D(
            centers=np.asarray(centers, dtype=np.float32),
            half_sizes=np.asarray(half_sizes, dtype=np.float32),
            quaternions=[rr.Quaternion(xyzw=yaw_to_quat_xyzw(y)) for y in yaws],
            colors=np.tile(np.asarray(color, dtype=np.uint8), (len(centers), 1)),
            labels=labels,
        ),
    )


def tracker_boxes(tracker):
    centers, halves, yaws, labels = [], [], [], []
    for tr in tracker.tracks:
        last = tr["last_det"]
        z_ground = last["z"]
        height = last["height"]
        centers.append([tr["x"][0, 0], tr["x"][1, 0], z_ground])
        halves.append([tr["L"] / 2.0, tr["W"] / 2.0, height / 2.0])
        yaws.append(tr["x"][4, 0])
        labels.append(f"t{tr['id']}")
    return centers, halves, yaws, labels


def visualize(root, measurement_id, max_frames=None, track=True, dt=DT_DEFAULT):
    lp = LumpiParser(str(root))
    lp.read_point_cloud_file_list(measurement_id)
    lp.read_track(str(Path(root) / f"Measurement{measurement_id}" / "Label.csv"))
    origins = lidar_origins(lp, measurement_id)

    n_frames = len(lp.point_cloud_files)
    if max_frames is not None:
        n_frames = min(n_frames, max_frames)

    trackers = (
        {
            name: KalmanTracker(dt=dt, gate=GATE_DIST, max_misses=MAX_MISSES)
            for name in FITTERS
        }
        if track
        else None
    )

    for i in range(n_frames):
        if i not in lp.indexOrdered or not lp.read_point_cloud(i):
            continue

        rr.set_time("frame", sequence=i)

        xyz = lp.get_xyz()
        sids = lp.get_points_meta()[:, 0].astype(np.int64)
        rr.log(
            "world/lidar/points",
            rr.Points3D(
                positions=xyz.astype(np.float32),
                colors=sensor_colors(sids),
                radii=0.05,
            ),
        )

        gt_centers, gt_half, gt_yaws, gt_labels = [], [], [], []
        fit_buckets = {name: ([], [], [], []) for name in FITTERS}
        fit_dets = {name: [] for name in FITTERS}

        for vid, pose in lp.indexOrdered[i].items():
            if pose.classId not in VEHICLE_CLASSES or pose.score != 4:
                continue

            gx, gy, gz = (
                float(pose.position[0]),
                float(pose.position[1]),
                float(pose.position[2]),
            )
            gyaw = float(pose.heading)
            gl, gw, gh = float(pose.dim[0]), float(pose.dim[1]), float(pose.dim[2])

            gt_centers.append([gx, gy, gz])
            gt_half.append([gl / 2.0, gw / 2.0, gh / 2.0])
            gt_yaws.append(gyaw)
            gt_labels.append(f"v{vid}")

            inside = crop_to_box(xyz, (gx, gy, gyaw, gl, gw), gz, gh)
            if not inside.any():
                continue
            cluster_utm = xyz[inside, :2]
            cluster_sids = sids[inside]

            best_sid, best_count = None, 0
            for sid in origins:
                count = int((cluster_sids == sid).sum())
                if count > best_count:
                    best_sid, best_count = sid, count
            if best_sid is None or best_count < MIN_POINTS:
                continue

            origin = origins[best_sid]
            cluster_local = cluster_utm[cluster_sids == best_sid] - origin

            for name, fit in FITTERS.items():
                det = fit(cluster_local)
                fx = det["x"] + origin[0]
                fy = det["y"] + origin[1]
                centers, halves, yaws, labels = fit_buckets[name]
                centers.append([fx, fy, gz])
                halves.append([det["length"] / 2.0, det["width"] / 2.0, gh / 2.0])
                yaws.append(det["yaw"])
                labels.append(f"v{vid}/s{best_sid}")
                fit_dets[name].append(
                    {
                        "x": fx,
                        "y": fy,
                        "yaw": det["yaw"],
                        "length": det["length"],
                        "width": det["width"],
                        "z": gz,
                        "height": gh,
                    }
                )

        log_boxes("world/gt/box", gt_centers, gt_half, gt_yaws, GT_COLOR, gt_labels)
        for name, (centers, halves, yaws, labels) in fit_buckets.items():
            log_boxes(
                f"world/fit/{name}/box",
                centers,
                halves,
                yaws,
                FITTER_COLORS.get(name, (180, 180, 180)),
                labels,
            )

        if trackers is not None:
            for name, tracker in trackers.items():
                tracker.step(fit_dets[name])
                centers, halves, yaws, labels = tracker_boxes(tracker)
                log_boxes(
                    f"world/track/{name}/box",
                    centers,
                    halves,
                    yaws,
                    FITTER_COLORS.get(name, (180, 180, 180)),
                    labels,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=int, default=MEASUREMENT)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Skip the per-fitter Kalman tracker; show raw detections only.",
    )
    parser.add_argument(
        "--dt", type=float, default=DT_DEFAULT, help="Frame period for the tracker (s)."
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Write recording to this .rrd file instead of spawning a viewer.",
    )
    args = parser.parse_args()

    rr.init("lumpi_detection_fitters", spawn=args.save is None)
    if args.save is not None:
        rr.save(args.save)

    visualize(
        LUMPI_ROOT,
        args.measurement,
        max_frames=args.max_frames,
        track=not args.no_track,
        dt=args.dt,
    )


if __name__ == "__main__":
    main()
