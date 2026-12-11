"""
Convex-Hull + Min-Area-Rect fit with orientation correction.

Naujoks & Wuensche, "An Orientation Corrected Bounding Box Fit Based on the
Convex Hull under Real Time Constraints" (IV 2018).
"""

import cv2
import numpy as np


def helper_fit_detection_chrc(points):
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if n < 3:
        return _fallback(points, n)

    hull = (
        cv2.convexHull(points.astype(np.float32).reshape(-1, 1, 2))
        .reshape(-1, 2)
        .astype(np.float64)
    )
    if hull.shape[0] < 3:
        return _fallback(points, n)
    rect = cv2.minAreaRect(hull.astype(np.float32))
    corners = cv2.boxPoints(rect).astype(np.float64)

    if cv2.contourArea(corners.astype(np.float32), oriented=True) < 0:
        corners = corners[::-1]
    side0 = corners[1] - corners[0]
    beta = float(np.arctan2(side0[1], side0[0]))
    diffs = hull[:, None, :] - hull[None, :, :]
    i, j = np.unravel_index(np.argmax((diffs**2).sum(-1)), diffs.shape[:2])
    pl, ph = hull[i], hull[j]
    line = ph - pl
    line_len = np.linalg.norm(line)
    if line_len < 1e-9:
        return _fallback(points, n)
    line_unit = line / line_len
    line_normal = np.array([-line[1], line[0]]) / line_len
    d_perp = np.abs((hull - pl) @ line_normal)
    t = (hull - pl) @ line_unit
    d_end = np.maximum(np.minimum(t, line_len - t), 0.0)
    p3 = hull[int(np.argmax(d_perp - 0.01 * d_end))]

    p_med = np.zeros(2)
    for it in range(2):
        w = (
            np.ones(n)
            if it == 0
            else 1.0 / np.maximum(np.linalg.norm(points - p_med, axis=1), 1e-9)
        )
        half = w.sum() / 2.0
        ox = np.argsort(points[:, 0])
        oy = np.argsort(points[:, 1])
        p_med = np.array(
            [
                points[ox, 0][np.searchsorted(np.cumsum(w[ox]), half)],
                points[oy, 1][np.searchsorted(np.cumsum(w[oy]), half)],
            ]
        )

    line_yaw = beta
    best = np.inf
    for a, b in [(ph, pl), (ph, p3), (pl, p3)]:
        seg = b - a
        seg_len = np.linalg.norm(seg)
        if seg_len < 1e-9:
            continue
        n_seg = np.array([-seg[1], seg[0]]) / seg_len
        dist = abs(n_seg @ (p_med - a))
        if dist < best:
            best = dist
            line_yaw = float(np.arctan2(seg[1], seg[0]))

    delta_alpha = ((beta - line_yaw + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0
    anchor = pl if np.linalg.norm(p3 - pl) < np.linalg.norm(p3 - ph) else ph
    c, s = np.cos(-delta_alpha), np.sin(-delta_alpha)
    R = np.array([[c, -s], [s, c]])
    corners = (corners - anchor) @ R.T + anchor

    deltas = np.zeros_like(corners)
    for k in range(4):
        p1, p2 = corners[k], corners[(k + 1) % 4]
        seg = p2 - p1
        seg_len = np.linalg.norm(seg)
        if seg_len < 1e-9:
            continue
        n_out = np.array([seg[1], -seg[0]]) / seg_len
        d_out = (hull - p1) @ n_out
        if d_out.max() <= 0:
            continue
        p_star = hull[int(np.argmax(d_out))]
        foot = p1 + ((p_star - p1) @ seg / seg_len**2) * seg
        delta = p_star - foot
        deltas[k] += delta
        deltas[(k + 1) % 4] += delta
    corners = corners + deltas

    side01 = corners[1] - corners[0]
    side12 = corners[2] - corners[1]
    length = float(np.linalg.norm(side01))
    width = float(np.linalg.norm(side12))
    center = corners.mean(axis=0)
    yaw = float(np.arctan2(side01[1], side01[0]))
    if width > length:
        length, width = width, length
        yaw += np.pi / 2.0

    return {
        "type": "box",
        "x": float(center[0]),
        "y": float(center[1]),
        "yaw": yaw,
        "length": length,
        "width": width,
        "r": 0.0,
        "existence": float(1.0 / (1.0 + np.exp(-0.05 * (n - 100.0)))),
    }


def _fallback(pts, n):
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    return {
        "type": "box",
        "x": cx,
        "y": cy,
        "yaw": 0.0,
        "length": 0.1,
        "width": 0.1,
        "r": 0.0,
        "existence": float(1.0 / (1.0 + np.exp(-0.05 * (n - 100.0)))),
    }
