import numpy as np
import matplotlib.pyplot as plt

try:
    from .helper_kalman_tracker import motion_matrices, measurement_matrices, predict, update
except ImportError:
    from helper_kalman_tracker import motion_matrices, measurement_matrices, predict, update


def main():
    dt = 0.1
    num_steps = 100

    px_true = np.linspace(0.0, 20.0, num_steps)
    py_true = 2.0 * np.sin(px_true / 4.0)

    theta_true = np.arctan2(
        np.diff(np.concatenate([[py_true[0]], py_true])),
        np.diff(np.concatenate([[px_true[0]], px_true])),
    )

    pos_noise = 0.3
    theta_noise = np.deg2rad(5.0)

    x = np.zeros((6, 1), dtype=float)
    p = np.eye(6, dtype=float)
    f, q = motion_matrices(dt)
    h, r = measurement_matrices(pos_std=pos_noise, yaw_std=theta_noise)

    x_est = np.zeros((6, num_steps), dtype=float)
    z_store = np.zeros((3, num_steps), dtype=float)

    for k in range(num_steps):
        z = np.array(
            [
                [px_true[k] + np.random.randn() * pos_noise],
                [py_true[k] + np.random.randn() * pos_noise],
                [theta_true[k] + np.random.randn() * theta_noise],
            ],
            dtype=float,
        )
        z_store[:, k] = z.ravel()

        x, p = predict(x, p, f, q)
        x, p = update(x, p, z, h, r)

        x_est[:, k] = x.ravel()

    plt.subplot(2, 1, 1)
    plt.plot(px_true, py_true, "k--", linewidth=1.5, label="True trajectory")
    plt.plot(z_store[0, :], z_store[1, :], "o", label="Measurements")
    plt.plot(x_est[0, :], x_est[1, :], linewidth=2, label="Estimated trajectory")
    plt.legend()
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Kalman State Estimation")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(np.rad2deg(theta_true), "k--", linewidth=1.5, label="True")
    plt.plot(np.rad2deg(z_store[2, :]), "o", label="Measured")
    plt.plot(np.rad2deg(x_est[4, :]), linewidth=2, label="Estimated")
    plt.legend()
    plt.xlabel("Time step")
    plt.ylabel("Orientation [deg]")
    plt.title("Orientation Estimation")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
