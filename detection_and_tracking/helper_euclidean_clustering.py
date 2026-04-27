import numpy as np


def helper_euclidean_clustering(points, thresh):
    """Cluster 2D points using simple Euclidean region growing."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be an array with shape (N, 2)")

    visited = np.zeros(points.shape[0], dtype=bool)
    clusters = []

    for i in range(points.shape[0]):
        if visited[i]:
            continue

        idx = [i]
        queue = [i]
        visited[i] = True

        while queue:
            p = queue.pop(0)
            d = np.sqrt(np.sum((points - points[p]) ** 2, axis=1))
            neighbors = np.where(d < thresh)[0]

            for n in neighbors:
                if not visited[n]:
                    visited[n] = True
                    queue.append(n)
                    idx.append(n)

        clusters.append(points[np.array(idx), :])

    return clusters
