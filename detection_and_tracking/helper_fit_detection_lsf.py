"""
Corner-Edge L-shape fit.

Zhao et al., "L-Shape Fitting-Based Vehicle Pose Estimation and Tracking
Using 3D-LiDAR" (T-IV 2021).
"""

import cv2
import numpy as np


def helper_fit_detection_lsf(points):
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]

    d_idx = int(np.argmin(np.linalg.norm(points, axis=1)))
    ang = np.arctan2(points[:, 1], points[:, 0])
    rel = ((ang - ang[d_idx] + np.pi) % (2.0 * np.pi)) - np.pi
    set_a = points[rel < 0.0]
    set_b = points[rel >= 0.0]

    if len(set_a) >= 2 and len(set_b) >= 2:
        yaw_a = fit_line_yaw(set_a)
        yaw_b = fit_line_yaw(set_b)
        delta = (yaw_b - yaw_a) % np.pi
    else:
        yaw_a = yaw_b = 0.0
        delta = 0.0
    if abs(delta - np.pi / 2.0) < np.deg2rad(20.0):
        dir_a = np.array([np.cos(yaw_a), np.sin(yaw_a)])
        dir_b = np.array([np.cos(yaw_b), np.sin(yaw_b)])
        ext_a = float(np.ptp(set_a @ dir_a))
        ext_b = float(np.ptp(set_b @ dir_b))
        yaw = yaw_a if ext_a >= ext_b else yaw_b
    else:
        yaw = fit_line_yaw(points)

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


def fit_line_yaw(pts):
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return float(np.arctan2(vy, vx))
