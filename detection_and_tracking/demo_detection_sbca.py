import numpy as np
import matplotlib.pyplot as plt

try:
    from .helper_draw_bbox import helper_draw_bbox
    from .helper_euclidean_clustering import helper_euclidean_clustering
    from .helper_fit_detection_sbca import helper_fit_detection_sbca
except ImportError:
    from helper_draw_bbox import helper_draw_bbox
    from helper_euclidean_clustering import helper_euclidean_clustering
    from helper_fit_detection_sbca import helper_fit_detection_sbca


def main():
    num_frames = 40

    cluster_centers = np.array([[0.0, 0.0], [10.0, 2.0], [20.0, -4.0]], dtype=float)
    velocity = np.array([[0.5, 0.0], [-0.5, 0.0], [-1.0, 0.0]], dtype=float)

    lengths = np.array([4.5, 2.0, 5.0], dtype=float)
    widths = np.array([1.8, 0.8, 2.2], dtype=float)
    orientations = np.array([0.0, np.pi, 0.0], dtype=float)

    dist_thresh = 0.5

    prev_detections = []

    plt.figure()
    for t in range(num_frames):
        plt.clf()
        p = np.empty((0, 3), dtype=float)

        for i in range(cluster_centers.shape[0]):
            cluster_centers[i, :] += velocity[i, :]

            cx, cy = cluster_centers[i, 0], cluster_centers[i, 1]
            length, width, theta = lengths[i], widths[i], orientations[i]

            if i == 1:
                # Points over the whole footprint (a roof seen from above): the closeness box
                # ignores most of them, so SBCA takes the area box.
                r_mat = np.array(
                    [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
                    dtype=float,
                )
                local = (np.random.rand(120, 2) - 0.5) * np.array([length, width])
                pts = local @ r_mat.T + np.array([cx, cy]) + np.random.randn(120, 2) * 0.02
                z = np.abs(np.random.randn(120, 1)) * 0.3
                p = np.vstack([p, np.hstack([pts, z])])
                continue

            # L-shape: points on the two edges adjacent to the LiDAR-facing corner.
            r_mat = np.array(
                [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
                dtype=float,
            )
            corners = np.array(
                [
                    [length / 2.0, width / 2.0],
                    [-length / 2.0, width / 2.0],
                    [-length / 2.0, -width / 2.0],
                    [length / 2.0, -width / 2.0],
                ]
            ) @ r_mat.T + np.array([cx, cy])
            closest = int(np.argmin(np.linalg.norm(corners, axis=1)))
            e1 = np.linspace(corners[closest], corners[(closest + 1) % 4], 60)
            e2 = np.linspace(corners[closest], corners[(closest - 1) % 4], 60)
            pts = np.vstack([e1, e2]) + np.random.randn(120, 2) * 0.02

            z = np.abs(np.random.randn(120, 1)) * 0.3
            p = np.vstack([p, np.hstack([pts, z])])

        clusters = helper_euclidean_clustering(p[:, :2], dist_thresh)

        ax1 = plt.subplot(3, 1, 1)
        ax1.scatter(p[:, 0], p[:, 1], s=5, c="k")
        ax1.set_title(f"Point Cloud Frame {t + 1}")
        ax1.set_xlim(-25, 25)
        ax1.set_ylim(-8, 5)
        ax1.grid(True)
        ax1.set_aspect("equal", adjustable="box")
        ax1.plot([-25, 25], [2.4, 2.4], "k-")
        ax1.plot([-25, 25], [-1.8, -1.8], "k-")
        ax1.plot([-25, 25], [-6.0, -6.0], "k-")

        ax2 = plt.subplot(3, 1, 2)
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(clusters), 1)))
        for c, pts in enumerate(clusters):
            ax2.scatter(pts[:, 0], pts[:, 1], s=10, color=colors[c])
        ax2.plot([-25, 25], [2.4, 2.4], "k-")
        ax2.plot([-25, 25], [-1.8, -1.8], "k-")
        ax2.plot([-25, 25], [-6.0, -6.0], "k-")
        ax2.set_title("Detected Clusters")
        ax2.set_xlim(-25, 25)
        ax2.set_ylim(-8, 5)
        ax2.grid(True)
        ax2.set_aspect("equal", adjustable="box")

        ax3 = plt.subplot(3, 1, 3)
        new_detections = []
        for pts in clusters:
            center = pts.mean(0)

            # Nearest-previous-detection match to supply the orientation prior.
            yaw_prior = np.nan
            if prev_detections:
                d = np.array(
                    [
                        np.linalg.norm(center - np.array([pd["x"], pd["y"]]))
                        for pd in prev_detections
                    ]
                )
                k = int(np.argmin(d))
                if d[k] < 3.0:
                    yaw_prior = prev_detections[k]["yaw"]

            detection = helper_fit_detection_sbca(pts, yaw_prior=yaw_prior)
            new_detections.append(detection)
            ax3.scatter(pts[:, 0], pts[:, 1], s=5, c="k")
            helper_draw_bbox(ax3, detection)
            ax3.annotate(detection["criterion"], (detection["x"], detection["y"] + 1.5), ha="center")
        prev_detections = new_detections

        ax3.plot([-25, 25], [2.4, 2.4], "k-")
        ax3.plot([-25, 25], [-1.8, -1.8], "k-")
        ax3.plot([-25, 25], [-6.0, -6.0], "k-")
        ax3.set_title("Detected Objects (SBCA fit: closeness, area if > 20 % of the points ignored)")
        ax3.set_xlim(-25, 25)
        ax3.set_ylim(-8, 5)
        ax3.grid(True)
        ax3.set_aspect("equal", adjustable="box")

        plt.tight_layout()
        plt.pause(0.01)

    plt.show()


if __name__ == "__main__":
    main()
