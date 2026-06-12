"""
Minimum-Occlusion-Area L-shape fit.

Ding et al., "Efficient Convex-Hull-Based Vehicle Pose Estimation Method for
3D LiDAR" (TRR 2024).
"""

import cv2
import numpy as np

_NUM_THETAS = 180
_EPS = 1e-9


def helper_fit_detection_moa(points):
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n < 3:
        return _fallback(pts, n)

    hull = (
        cv2.convexHull(pts.astype(np.float32).reshape(-1, 1, 2), clockwise=False)
        .reshape(-1, 2)
        .astype(np.float64)
    )
    n_hull = hull.shape[0]
    if n_hull < 3:
        return _fallback(pts, n)

    azi = np.arctan2(hull[:, 1], hull[:, 0])
    p_l_idx = int(np.argmin(azi))
    p_r_idx = int(np.argmax(azi))
    if p_l_idx == p_r_idx:
        return _fallback(pts, n)

    p_l = hull[p_l_idx]
    p_r = hull[p_r_idx]
    nl = np.linalg.norm(p_l)
    nr = np.linalg.norm(p_r)
    if nl < _EPS or nr < _EPS:
        return _fallback(pts, n)
    p_l_unit = p_l / nl
    p_r_unit = p_r / nr

    iter_dir_l = _visible_iter_dir(p_l_idx, hull, n_hull)
    iter_dir_r = _visible_iter_dir(p_r_idx, hull, n_hull)

    edge_to_line = (1, 2, 3, 0)

    best_area = np.inf
    best_yaw = 0.0
    for theta in np.linspace(0.0, np.pi / 2.0, _NUM_THETAS, endpoint=False):
        e1 = np.array([np.cos(theta), np.sin(theta)])
        e2 = np.array([-np.sin(theta), np.cos(theta)])
        c1 = hull @ e1
        c2 = hull @ e2
        c1_min, c1_max = float(c1.min()), float(c1.max())
        c2_min, c2_max = float(c2.min()), float(c2.max())

        lines = (
            (e1, c1_min),
            (e2, c2_min),
            (e1, c1_max),
            (e2, c2_max),
        )
        visible = (c1_min > 0.0, c2_min > 0.0, c1_max < 0.0, c2_max < 0.0)

        corners = np.array(
            [
                c1_min * e1 + c2_min * e2,
                c1_max * e1 + c2_min * e2,
                c1_max * e1 + c2_max * e2,
                c1_min * e1 + c2_max * e2,
            ]
        )

        proj_l = _projection_line_idx(p_l_unit, corners, edge_to_line, visible)
        proj_r = _projection_line_idx(p_r_unit, corners, edge_to_line, visible)
        if proj_l is None or proj_r is None:
            continue

        area_r, gap_r = _walk_occlusion(
            hull, n_hull, p_r_idx, p_l_idx, iter_dir_r, lines[proj_r], n_hull
        )
        area_l, _ = _walk_occlusion(
            hull, n_hull, p_l_idx, p_r_idx, iter_dir_l, lines[proj_l], gap_r
        )
        total = area_l + area_r
        if total < best_area:
            best_area = total
            best_yaw = float(theta)

    yaw = best_yaw
    e1 = np.array([np.cos(yaw), np.sin(yaw)])
    e2 = np.array([-np.sin(yaw), np.cos(yaw)])
    c1 = hull @ e1
    c2 = hull @ e2
    c1_min, c1_max = float(c1.min()), float(c1.max())
    c2_min, c2_max = float(c2.min()), float(c2.max())
    length = c1_max - c1_min
    width = c2_max - c2_min
    center = 0.5 * (c1_min + c1_max) * e1 + 0.5 * (c2_min + c2_max) * e2

    if width > length:
        length, width = width, length
        yaw += np.pi / 2.0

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


def _visible_iter_dir(idx, hull, n_hull):
    nxt = (idx + 1) % n_hull
    cross = hull[idx, 0] * hull[nxt, 1] - hull[idx, 1] * hull[nxt, 0]
    scale = max(1.0, abs(hull[idx, 0]) + abs(hull[idx, 1])) * max(
        1.0, abs(hull[nxt, 0]) + abs(hull[nxt, 1])
    )
    if abs(cross) > _EPS * scale:
        return +1 if cross < 0 else -1
    prv = (idx - 1) % n_hull
    cross_b = hull[prv, 0] * hull[idx, 1] - hull[prv, 1] * hull[idx, 0]
    return -1 if cross_b < 0 else +1


def _projection_line_idx(p_unit, corners, edge_to_line, visible):
    best_t = np.inf
    best_line = None
    visible_hits = []
    near_misses = []
    for ei in range(4):
        c0 = corners[ei]
        c1 = corners[(ei + 1) % 4]
        d_seg = c1 - c0
        det = p_unit[0] * (-d_seg[1]) - p_unit[1] * (-d_seg[0])
        if abs(det) < _EPS:
            continue
        t = (c0[0] * (-d_seg[1]) - c0[1] * (-d_seg[0])) / det
        s = (p_unit[0] * c0[1] - p_unit[1] * c0[0]) / det
        line_idx = edge_to_line[ei]
        if t < -_EPS or s < -_EPS or s > 1.0 + _EPS:
            miss = max(0.0, -t) + max(0.0, -s) + max(0.0, s - 1.0)
            near_misses.append((0 if visible[line_idx] else 1, miss, line_idx))
            continue
        if visible[line_idx]:
            visible_hits.append((t, line_idx))
        if t < best_t - _EPS:
            best_t = t
            best_line = line_idx
    if visible_hits:
        visible_hits.sort()
        return visible_hits[0][1]
    if best_line is not None:
        return best_line
    if near_misses:
        near_misses.sort()
        return near_misses[0][2]
    return None


def _walk_occlusion(hull, n_hull, start_idx, end_idx, direction, line, iter_max):
    normal, c = line
    line_dir = np.array([-normal[1], normal[0]])
    area = 0.0
    idx = start_idx
    prev_h = None
    for _ in range(iter_max):
        if idx == end_idx:
            break
        nxt = (idx + direction) % n_hull
        pc = hull[idx]
        pn = hull[nxt]
        seg = pn - pc
        h = float(seg @ line_dir)
        if prev_h is not None and h * prev_h < 0.0:
            break
        d_c = abs(float(normal @ pc) - c)
        d_n = abs(float(normal @ pn) - c)
        area += (d_c + d_n) * h / 2.0
        prev_h = h
        idx = nxt
    gap_num = 0
    while idx != end_idx:
        idx = (idx + direction) % n_hull
        gap_num += 1
    return abs(area), gap_num
