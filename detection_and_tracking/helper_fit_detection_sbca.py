"""
Search-based rectangle fit: closeness criterion, area criterion where closeness ignores too many
points (SBCA).

Zhang et al., "Efficient L-Shape Fitting for Vehicle Detection Using Laser Scanners" (IV 2017).
The orientation is searched in steps of 1 degree (Algo. 2). The closeness criterion (Algo. 4)
counts only the points within 0.4 m of the nearest edge of the enclosing rectangle, each with the
inverse of its squared distance (from 0.1 m). Where the points spread over the footprint (a roof
seen from above) or the L of points is noisy, the closeness box ignores many of them and its
orientation is arbitrary. If the share of the points farther than 0.4 m from the nearest edge of
the closeness box exceeds max_discarded_share, the box of the smallest area that contains all
points (area criterion, Algo. 3) is taken instead.

This is the default box fitting of the UFIL object tracking library (SbcaBoxFitting).
"""

import numpy as np

CLOSENESS_MIN_DISTANCE = 0.1
CLOSENESS_MAX_DISTANCE = 0.4


def _edge_distances(points, candidates):
    """Distance of every point to the nearest edge of the enclosing rectangle per orientation,
    shape (N, K), and the projections on both axes."""
    cos_k = np.cos(candidates)
    sin_k = np.sin(candidates)
    c1 = points[:, 0:1] * cos_k + points[:, 1:2] * sin_k
    c2 = -points[:, 0:1] * sin_k + points[:, 1:2] * cos_k
    d1 = np.minimum(c1.max(0) - c1, c1 - c1.min(0))
    d2 = np.minimum(c2.max(0) - c2, c2 - c2.min(0))
    return np.minimum(d1, d2), c1, c2


def _closeness(points, candidates):
    d, _, _ = _edge_distances(points, candidates)
    d2 = d * d
    beta = np.where(
        d2 > CLOSENESS_MAX_DISTANCE**2, 0.0, 1.0 / np.maximum(d2, CLOSENESS_MIN_DISTANCE**2)
    )
    return beta.sum(0)


def _area(points, candidates):
    _, c1, c2 = _edge_distances(points, candidates)
    return -(c1.max(0) - c1.min(0)) * (c2.max(0) - c2.min(0))


def discarded_share(points, yaw):
    """Share of the points the closeness criterion ignores for a box in the orientation yaw."""
    d, _, _ = _edge_distances(points, np.array([yaw]))
    return float(np.mean(d[:, 0] > CLOSENESS_MAX_DISTANCE))


def helper_fit_detection_sbca(
    points, yaw_prior=np.nan, window=0.3 * np.pi, max_discarded_share=0.2
):
    """Fit a box to the 2D points (N, 2). With a yaw prior (e.g. of the track) the orientation is
    searched within +-window around it, else over 90 degrees (a rectangle repeats every 90)."""
    points = np.asarray(points, dtype=float)[:, :2]
    n = points.shape[0]

    if np.isnan(yaw_prior):
        candidates = np.deg2rad(np.arange(-90.0, 0.0 + 1e-6, 1.0))
    else:
        candidates = yaw_prior + np.deg2rad(
            np.arange(-np.rad2deg(window), np.rad2deg(window) + 1e-6, 1.0)
        )

    yaw = float(candidates[np.argmax(_closeness(points, candidates))])
    criterion = "closeness"
    if discarded_share(points, yaw) > max_discarded_share:
        yaw = float(candidates[np.argmax(_area(points, candidates))])
        criterion = "area"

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
        "yaw": yaw,
        "length": float(length),
        "width": float(width),
        "r": 0.0,
        "criterion": criterion,
        "existence": float(1.0 / (1.0 + np.exp(-0.05 * (n - 100.0)))),
    }
