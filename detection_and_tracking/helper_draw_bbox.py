import numpy as np


def helper_draw_bbox(ax, det, color="r", linewidth=2.0):
    if det["type"] == "cylinder":
        ang = np.linspace(0.0, 2.0 * np.pi, 50)
        x = det["x"] + det["r"] * np.cos(ang)
        y = det["y"] + det["r"] * np.sin(ang)
        ax.plot(x, y, color=color, linewidth=linewidth)
        return

    length = det["length"]
    width = det["width"]
    yaw = det["yaw"]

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

    corners[:, 0] += det["x"]
    corners[:, 1] += det["y"]

    ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=linewidth)
