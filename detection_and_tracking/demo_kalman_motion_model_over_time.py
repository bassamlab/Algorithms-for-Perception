import numpy as np
import matplotlib.pyplot as plt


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

    h = np.array(
        [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]],
        dtype=float,
    )
    r = np.diag([pos_noise**2, pos_noise**2, theta_noise**2])

    f = np.array(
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

    q_ax = 0.5
    q_ay = 0.5
    q_yaw = 0.2
    w = np.diag([q_ax, q_ay, q_yaw])

    dt2 = 0.5 * dt**2
    g = np.array(
        [[dt2, 0, 0], [0, dt2, 0], [dt, 0, 0], [0, dt, 0], [0, 0, dt2], [0, 0, dt]],
        dtype=float,
    )
    q = g @ w @ g.T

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

        x_pred = f @ x
        p_pred = f @ p @ f.T + q

        y = z - h @ x_pred
        s = h @ p_pred @ h.T + r
        k_gain = p_pred @ h.T @ np.linalg.inv(s)

        x = x_pred + k_gain @ y
        p = (np.eye(6) - k_gain @ h) @ p_pred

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
