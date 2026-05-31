"""
Closeness-criterion L-shape fit with optional orientation prior.

Song et al., "L-Shape-Model-Based Vehicle Tracking With Joint Kinematic and
Geometric Estimation Using Lidar" (T-AES 2023).
"""

import numpy as np


def helper_fit_detection_lsj(points, yaw_prior=np.nan, sigma_prior=np.deg2rad(5.0)):
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]

    if np.isnan(yaw_prior):
        candidates = np.linspace(0.0, np.pi / 2.0, 90, endpoint=False)
    else:
        candidates = yaw_prior + np.linspace(-3.0 * sigma_prior, 3.0 * sigma_prior, 30)

    cos_k = np.cos(candidates)
    sin_k = np.sin(candidates)
    e1 = points[:, 0:1] * cos_k + points[:, 1:2] * sin_k
    e2 = -points[:, 0:1] * sin_k + points[:, 1:2] * cos_k
    d1 = np.minimum(e1.max(0) - e1, e1 - e1.min(0))
    d2 = np.minimum(e2.max(0) - e2, e2 - e2.min(0))
    d = np.maximum(np.minimum(d1, d2), 0.01)
    yaw = float(candidates[np.argmax((1.0 / d).sum(0))])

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
