"""
Per-sensor LiDAR fitter benchmark on LUMPI.
"""

import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "vendor" / "LUMPI-SDK-Python"))
sys.path.insert(0, str(PROJECT_ROOT / "detection_and_tracking"))

from objects.LumpiParser import LumpiParser  # noqa: E402
from helper_fit_detection import helper_fit_detection  # noqa: E402
from helper_fit_detection_chrc import helper_fit_detection_chrc  # noqa: E402
from helper_fit_detection_lsf import helper_fit_detection_lsf  # noqa: E402
from helper_fit_detection_lsj import helper_fit_detection_lsj  # noqa: E402
from helper_fit_detection_moa import helper_fit_detection_moa  # noqa: E402
from helper_fit_detection_sbca import helper_fit_detection_sbca  # noqa: E402

FITTERS = {
    "baseline": helper_fit_detection,
    "CHRC": helper_fit_detection_chrc,
    "LSF": helper_fit_detection_lsf,
    "LSJ": helper_fit_detection_lsj,
    "MOA": helper_fit_detection_moa,
    "SBCA": helper_fit_detection_sbca,
}

LUMPI_ROOT = Path(os.environ.get("LUMPI_ROOT", PROJECT_ROOT / "data" / "LUMPI"))
MEASUREMENT = 4
VEHICLE_CLASSES = {1, 4, 5}  # car, bus, truck


def lidar_origins(parser, measurement_id):
    """{session_id: [x, y] in UTM} for the LiDARs in this measurement."""
    return {
        int(sid): np.array(info["extrinsic"], dtype=float)[:2, 3]
        for sid, info in parser.meta["session"].items()
        if info.get("type") == "lidar"
        and int(info.get("experimentId", -1)) == int(measurement_id)
    }


def crop_to_box(xyz, gt, z_center, z_height, z_margin=0.2):
    """Boolean mask of points inside the GT box (BEV footprint + z gate)."""
    x, y, yaw, length, width = gt
    c, s = np.cos(-yaw), np.sin(-yaw)
    rel = (xyz[:, :2] - [x, y]) @ np.array([[c, -s], [s, c]]).T
    z_lo = z_center - z_height / 2.0 - z_margin
    z_hi = z_center + z_height / 2.0 + z_margin
    return (
        (np.abs(rel[:, 0]) <= length / 2.0)
        & (np.abs(rel[:, 1]) <= width / 2.0)
        & (xyz[:, 2] >= z_lo)
        & (xyz[:, 2] <= z_hi)
    )


def abs_yaw_err(fit_yaw, gt_yaw):
    """Wrapped to [0, pi/4] -- a rectangle is invariant under pi/2 rotations."""
    return abs(((fit_yaw - gt_yaw + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)


def dim_err(fit_l, fit_w, gt_l, gt_w):
    """Compare longer-to-longer, shorter-to-shorter (yaw can swap L<->W)."""
    fl, fw = max(fit_l, fit_w), min(fit_l, fit_w)
    gl, gw = max(gt_l, gt_w), min(gt_l, gt_w)
    return abs(fl - gl), abs(fw - gw)


def bev_iou(fit, gt):
    """BEV IoU of two oriented rectangles (x, y, yaw, L, W)."""
    gx, gy = gt[0], gt[1]

    def rect(x, y, yaw, L, W):
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array(
            [[L / 2, W / 2], [-L / 2, W / 2], [-L / 2, -W / 2], [L / 2, -W / 2]],
            dtype=np.float32,
        )
        return local @ np.array([[c, -s], [s, c]], dtype=np.float32).T + np.array(
            [x - gx, y - gy], dtype=np.float32
        )

    a, b = rect(*fit), rect(*gt)
    inter, _ = cv2.intersectConvexConvex(a, b, handleNested=True)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 1e-9 else 0.0


def iter_per_sensor(root, measurement_id, min_points=5):
    """Yield (cluster_local, gt, sensor_origin) per (frame, vehicle, sensor)."""
    lp = LumpiParser(str(root))
    lp.read_point_cloud_file_list(measurement_id)
    lp.read_track(str(Path(root) / f"Measurement{measurement_id}" / "Label.csv"))
    origins = lidar_origins(lp, measurement_id)
    for i in range(len(lp.point_cloud_files)):
        if i not in lp.indexOrdered or not lp.read_point_cloud(i):
            continue
        xyz = lp.get_xyz()[:, :3]
        sensor_ids = lp.get_points_meta()[:, 0].astype(np.int64)
        for pose in lp.indexOrdered[i].values():
            if pose.classId not in VEHICLE_CLASSES or pose.score != 4:
                continue
            gt = (
                float(pose.position[0]),
                float(pose.position[1]),
                float(pose.heading),
                float(pose.dim[0]),
                float(pose.dim[1]),
            )
            inside = crop_to_box(xyz, gt, float(pose.position[2]), float(pose.dim[2]))
            if not inside.any():
                continue
            cluster_utm = xyz[inside, :2]
            cluster_sids = sensor_ids[inside]
            for sid, origin in origins.items():
                mask = cluster_sids == sid
                if mask.sum() < min_points:
                    continue
                yield cluster_utm[mask] - origin, gt, origin


def evaluate(root, measurement_id):
    metrics = {
        name: {
            k: []
            for k in (
                "yaw",
                "pos",
                "len",
                "wid",
                "iou",
                "ms",
                "len_bias",
                "len_alg",
            )
        }
        for name in FITTERS
    }
    for cluster_local, gt, origin in iter_per_sensor(root, measurement_id):
        gx, gy, gyaw, gl, gw = gt

        c_g, s_g = np.cos(gyaw), np.sin(gyaw)
        rel = (cluster_local + origin - [gx, gy]) @ np.array([[c_g, -s_g], [s_g, c_g]])
        vis_l = float(np.ptp(rel[:, 0]))

        for name, fit in FITTERS.items():
            t0 = time.perf_counter()
            det = fit(cluster_local)
            metrics[name]["ms"].append((time.perf_counter() - t0) * 1000.0)
            x = det["x"] + origin[0]
            y = det["y"] + origin[1]
            metrics[name]["yaw"].append(np.rad2deg(abs_yaw_err(det["yaw"], gyaw)))
            metrics[name]["pos"].append(float(np.hypot(x - gx, y - gy)))
            le, we = dim_err(det["length"], det["width"], gl, gw)
            fl = max(det["length"], det["width"])
            metrics[name]["len_bias"].append(fl - gl)
            metrics[name]["len_alg"].append(fl - vis_l)
            metrics[name]["len"].append(le)
            metrics[name]["wid"].append(we)
            metrics[name]["iou"].append(
                bev_iou((x, y, det["yaw"], det["length"], det["width"]), gt)
            )
    return metrics


def report(metrics):
    print(
        f"{'fitter':>10}  {'n':>5}  {'yaw(deg)':>10}  {'pos(m)':>8}  {'len med/p90':>12}  {'len bias':>8}  {'len alg':>8}  {'IoU':>6}  {'time(ms)':>9}"
    )
    for name, m in metrics.items():
        n = len(m["yaw"])
        if n == 0:
            print(f"{name:>10}  {n:>5}    -- no observations --")
            continue
        print(
            f"{name:>10}  {n:>5}  "
            f"{np.mean(m['yaw']):>10.2f}  {np.mean(m['pos']):>8.3f}  "
            f"{np.median(m['len']):>6.3f}/{np.percentile(m['len'], 90):>5.2f}  "
            f"{np.mean(m['len_bias']):>+8.3f}  {np.mean(m['len_alg']):>+8.3f}  "
            f"{np.mean(m['iou']):>6.3f}  {np.mean(m['ms']):>9.3f}"
        )


def plot(metrics):
    colors = plt.cm.tab10(np.linspace(0, 1, len(FITTERS)))
    for key, xlabel, xlim in [
        ("yaw", "abs. yaw error (deg)", (0, 45)),
        ("iou", "BEV IoU", (0, 1)),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for color, (name, m) in zip(colors, metrics.items()):
            if not m[key]:
                continue
            v = np.sort(m[key])
            ax.plot(v, np.arange(len(v)) / len(v), label=name, color=color)
        ax.set(xlabel=xlabel, ylabel="CDF", xlim=xlim)
        ax.grid(True)
        ax.legend()
        fig.tight_layout()

    fig, ax = plt.subplots(figsize=(7, 5))
    means = [np.mean(metrics[n]["ms"]) for n in FITTERS]
    ax.bar(list(FITTERS), means, color=colors)
    ax.set(xlabel="fitter", ylabel="mean runtime (ms)")
    ax.grid(True, axis="y")
    fig.tight_layout()

    plt.show()


def main():
    metrics = evaluate(LUMPI_ROOT, MEASUREMENT)
    report(metrics)
    plot(metrics)


if __name__ == "__main__":
    main()
