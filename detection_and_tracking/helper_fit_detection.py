import numpy as np


def helper_fit_detection(points, yaw_prior=np.nan):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be an array with shape (N, 2)")

    n = points.shape[0]

    xmin = np.min(points[:, 0])
    xmax = np.max(points[:, 0])
    ymin = np.min(points[:, 1])
    ymax = np.max(points[:, 1])

    dx = xmax - xmin
    dy = ymax - ymin

    diameter = 2.0 * np.sqrt((dx * dy) / np.pi)
    min_diameter = 1.0

    detection = {
        "type": "box",
        "x": 0.0,
        "y": 0.0,
        "yaw": 0.0,
        "length": 0.0,
        "width": 0.0,
        "r": 0.0,
    }

    if diameter < min_diameter:
        cx = float(np.mean(points[:, 0]))
        cy = float(np.mean(points[:, 1]))

        r = float(np.mean(np.sqrt((points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2)))

        detection["type"] = "cylinder"
        detection["x"] = cx
        detection["y"] = cy
        detection["r"] = r
        detection["yaw"] = 0.0
        detection["length"] = 2.0 * r
        detection["width"] = 2.0 * r
    else:
        if np.isnan(yaw_prior):
            yaw_candidates = np.linspace(-np.pi / 2.0, np.pi / 2.0, 40)
        else:
            yaw_candidates = np.linspace(
                yaw_prior - np.pi * 0.3, yaw_prior + np.pi * 0.3, 20
            )

        best_area = np.inf
        best_yaw = 0.0
        best_bounds = np.array([0.0, 0.0, 0.0, 0.0])

        for yaw in yaw_candidates:
            r_mat = np.array(
                [[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]],
                dtype=float,
            )
            proj = (r_mat @ points.T).T

            xmin = np.min(proj[:, 0])
            xmax = np.max(proj[:, 0])
            ymin = np.min(proj[:, 1])
            ymax = np.max(proj[:, 1])

            length = xmax - xmin
            width = ymax - ymin
            area = length * width

            if area < best_area:
                best_area = area
                best_yaw = float(yaw)
                best_bounds = np.array([xmin, xmax, ymin, ymax], dtype=float)

        xmin, xmax, ymin, ymax = best_bounds
        length = xmax - xmin
        width = ymax - ymin

        r_mat = np.array(
            [
                [np.cos(best_yaw), -np.sin(best_yaw)],
                [np.sin(best_yaw), np.cos(best_yaw)],
            ],
            dtype=float,
        )

        center_local = np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0], dtype=float)
        center_global = r_mat @ center_local

        detection["type"] = "box"
        detection["x"] = float(center_global[0])
        detection["y"] = float(center_global[1])
        detection["length"] = float(length)
        detection["width"] = float(width)
        detection["yaw"] = best_yaw

    n0 = 100.0
    k = 0.05
    detection["existence"] = float(1.0 / (1.0 + np.exp(-k * (n - n0))))

    return detection
