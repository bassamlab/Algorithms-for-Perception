"""Constant-velocity / constant-yaw-rate Kalman tracker.

State x = [px, py, vx, vy, yaw, yaw_rate]^T
Measurement z = [px, py, yaw]

The matrix builders and the predict/update steps are exposed as plain
functions for single-track use (see
`demo_kalman_motion_model_over_time.py`). The `KalmanTracker` class wraps
them with nearest-neighbour data association, optional track aging, and an
EMA-smoothed length/width state for multi-target tracking (see
`demo_kalman_detection_clustering.py` and `evaluation/visualize_detection.py`).
"""

import numpy as np

DEFAULT_POS_STD = 0.2
DEFAULT_YAW_STD = np.deg2rad(5.0)
DEFAULT_ACCEL_STD = 0.5
DEFAULT_YAW_ACC_STD = 0.2


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


def motion_matrices(dt, accel_std=DEFAULT_ACCEL_STD, yaw_acc_std=DEFAULT_YAW_ACC_STD):
    """Return (F, Q) for the 6-D CV/CYR motion model at step `dt`."""
    F = np.array(
        [
            [1, 0, dt, 0, 0, 0],
            [0, 1, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, dt],
            [0, 0, 0, 0, 0, 1],
        ],
        dtype=float,
    )
    dt2 = 0.5 * dt**2
    G = np.array(
        [[dt2, 0, 0], [0, dt2, 0], [dt, 0, 0], [0, dt, 0], [0, 0, dt2], [0, 0, dt]],
        dtype=float,
    )
    W = np.diag([accel_std, accel_std, yaw_acc_std])
    Q = G @ W @ G.T
    return F, Q


def measurement_matrices(pos_std=DEFAULT_POS_STD, yaw_std=DEFAULT_YAW_STD):
    """Return (H, R) for the [px, py, yaw] measurement model."""
    H = np.array(
        [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]], dtype=float
    )
    R = np.diag([pos_std**2, pos_std**2, yaw_std**2])
    return H, R


def predict(x, P, F, Q):
    """Standard KF prediction."""
    return F @ x, F @ P @ F.T + Q


def update(x, P, z, H, R, yaw_idx=2):
    """Standard KF update. Wraps the yaw component of the residual and the
    yaw component of the updated state (index 4) so the angle stays in
    (-pi, pi]."""
    y = z - H @ x
    if yaw_idx is not None:
        y[yaw_idx, 0] = wrap_angle(y[yaw_idx, 0])
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x_new = x + K @ y
    P_new = (np.eye(x.shape[0]) - K @ H) @ P
    x_new[4, 0] = wrap_angle(x_new[4, 0])
    return x_new, P_new


class KalmanTracker:
    """Multi-track CV/CYR Kalman tracker with NN gating.

    Each track is a dict: {x, P, L, W, misses, id}. `L` / `W` are
    EMA-smoothed from incoming detections; the filter only estimates the
    pose (px, py, yaw) and its derivatives.

    `max_misses=None` disables track aging (tracks live forever); set it to
    a small integer to drop tracks unmatched for that many frames.
    """

    def __init__(
        self,
        dt,
        gate=3.0,
        max_misses=None,
        dim_ema=0.3,
        pos_std=DEFAULT_POS_STD,
        yaw_std=DEFAULT_YAW_STD,
        accel_std=DEFAULT_ACCEL_STD,
        yaw_acc_std=DEFAULT_YAW_ACC_STD,
    ):
        self.F, self.Q = motion_matrices(dt, accel_std, yaw_acc_std)
        self.H, self.R = measurement_matrices(pos_std, yaw_std)
        self.gate = gate
        self.max_misses = max_misses
        self.dim_ema = dim_ema
        self.tracks = []
        self._next_id = 0

    def predict(self):
        for tr in self.tracks:
            tr["x"], tr["P"] = predict(tr["x"], tr["P"], self.F, self.Q)

    def update(self, detections):
        """detections: list of dicts with keys x, y, yaw, length, width."""
        unmatched = list(range(len(detections)))
        matched_ids = set()

        for tr in self.tracks:
            if not unmatched:
                break
            tx, ty = tr["x"][0, 0], tr["x"][1, 0]
            dists = [
                np.hypot(detections[k]["x"] - tx, detections[k]["y"] - ty)
                for k in unmatched
            ]
            best = int(np.argmin(dists))
            if dists[best] >= self.gate:
                continue

            det = detections[unmatched[best]]
            z = np.array([[det["x"]], [det["y"]], [det["yaw"]]], dtype=float)
            tr["x"], tr["P"] = update(tr["x"], tr["P"], z, self.H, self.R)
            tr["L"] = (1 - self.dim_ema) * tr["L"] + self.dim_ema * det["length"]
            tr["W"] = (1 - self.dim_ema) * tr["W"] + self.dim_ema * det["width"]
            tr["last_det"] = det
            tr["misses"] = 0
            matched_ids.add(tr["id"])
            unmatched.pop(best)

        for tr in self.tracks:
            if tr["id"] not in matched_ids:
                tr["misses"] += 1

        for k in unmatched:
            det = detections[k]
            self.tracks.append(
                {
                    "x": np.array(
                        [[det["x"]], [det["y"]], [0.0], [0.0], [det["yaw"]], [0.0]],
                        dtype=float,
                    ),
                    "P": np.eye(6, dtype=float),
                    "L": det["length"],
                    "W": det["width"],
                    "last_det": det,
                    "misses": 0,
                    "id": self._next_id,
                }
            )
            self._next_id += 1

        if self.max_misses is not None:
            self.tracks = [tr for tr in self.tracks if tr["misses"] <= self.max_misses]

    def step(self, detections):
        self.predict()
        self.update(detections)
