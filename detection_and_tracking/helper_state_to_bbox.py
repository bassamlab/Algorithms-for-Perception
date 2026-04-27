import numpy as np


def helper_state_to_bbox(x, length, width):
    x = np.asarray(x, dtype=float).ravel()
    yaw = x[4]

    corners = np.array(
        [
            [length / 2.0, width / 2.0],
            [length / 2.0, -width / 2.0],
            [-length / 2.0, -width / 2.0],
            [-length / 2.0, width / 2.0],
            [length / 2.0, width / 2.0],
        ],
        dtype=float,
    )

    r_mat = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]], dtype=float)
    corners = (r_mat @ corners.T).T

    corners[:, 0] += x[0]
    corners[:, 1] += x[1]
    return corners
