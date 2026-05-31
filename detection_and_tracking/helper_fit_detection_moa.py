"""
Minimum-Occlusion-Area L-shape fit

Ding et al., "Efficient Convex-Hull-Based Vehicle Pose Estimation Method for
3D LiDAR" (TRR 2024).
"""

import cv2
import numpy as np


def helper_fit_detection_moa(points):
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]

    hull = cv2.convexHull(points.reshape(-1, 1, 2)).reshape(-1, 2)
    hull_area = float(cv2.contourArea(hull))

    azi = np.arctan2(hull[:, 1], hull[:, 0])
    p_left = hull[int(np.argmin(azi))]
    p_right = hull[int(np.argmax(azi))]
    scale = 1e6
    wedge = np.array(
        [
            [0.0, 0.0],
            p_left * scale / np.linalg.norm(p_left),
            p_right * scale / np.linalg.norm(p_right),
        ],
        dtype=np.float32,
    )
    if cv2.contourArea(wedge, oriented=True) < 0:
        wedge = wedge[::-1]

    candidates = np.linspace(0.0, np.pi / 2.0, 180, endpoint=False)
    best_area = np.inf
    best_yaw = 0.0
    for theta in candidates:
        c, s = np.cos(-theta), np.sin(-theta)
        rot = hull @ np.array([[c, -s], [s, c]]).T
        lo, hi = rot.min(0), rot.max(0)
        corners_local = np.array(
            [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]],
            dtype=np.float32,
        )
        r_back = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=np.float32,
        )
        rect = corners_local @ r_back.T
        if cv2.contourArea(rect, oriented=True) < 0:
            rect = rect[::-1]
        inter_area, _ = cv2.intersectConvexConvex(rect, wedge, handleNested=True)
        occl = float(inter_area) - hull_area
        if occl < best_area:
            best_area = occl
            best_yaw = float(theta)

    yaw = best_yaw

    c, s = np.cos(-yaw), np.sin(-yaw)
    proj = points @ np.array([[c, -s], [s, c]]).T
    lo, hi = proj.min(0), proj.max(0)
    length, width = hi - lo
    r_back = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    center = r_back @ ((lo + hi) / 2.0)

    return {
        "type": "box",
        "x": float(center[0]),
        "y": float(center[1]),
        "yaw": float(yaw),
        "length": float(length),
        "width": float(width),
        "r": 0.0,
        "existence": float(1.0 / (1.0 + np.exp(-0.05 * (n - 100.0)))),
    }
