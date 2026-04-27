import numpy as np
import matplotlib.pyplot as plt


def helper_compute_probability(d_cell, d, sig, p_min, p_ref, p_max):
    sig_safe = max(float(sig), 1e-12)
    if d_cell < d:
        return -2.0 * (p_max - p_ref) / (1.0 + np.exp((d - d_cell) / sig_safe)) + p_max
    if d_cell == d:
        return p_ref
    return -2.0 * (p_ref - p_min) / (1.0 + np.exp((d - d_cell) / sig_safe)) + 2.0 * p_ref - p_min


def main():
    p_max = 0.9
    p_ref = 0.5
    p_min = 0.1
    alpha = 0.9

    d_l_max = 30
    delta_d_l = 0.1
    d_i_l = np.arange(0.5 * delta_d_l, d_l_max + 1e-12, delta_d_l)
    num_cells = len(d_i_l)

    l_ref = np.log(p_ref / (1.0 - p_ref))
    l_d_i_l = l_ref * np.ones_like(d_i_l)

    d_true = 3.0
    num_datapoints = 50
    d_l = d_true + (np.random.rand(num_datapoints) - 0.5) * (5.0 * np.random.rand(num_datapoints) ** 1)
    sig_l = np.abs(d_l - d_true)
    d_l[:10] = np.linspace(0, d_true, 10)
    d_l[30:35] = 10.0

    d_est = np.zeros_like(d_l)
    sig_est = np.zeros_like(sig_l)

    for h in range(num_datapoints):
        d_h = d_l[h]
        sig_h = sig_l[h]

        for i in range(num_cells):
            p_d_i_l_d = helper_compute_probability(d_i_l[i], d_h, sig_h, p_min, p_ref, p_max)
            l_d_i_l[i] = np.log(p_d_i_l_d / (1.0 - p_d_i_l_d)) + alpha * l_d_i_l[i] - l_ref

        cdf_l = 1.0 - 1.0 / (1.0 + np.exp(l_d_i_l))
        p_l = np.concatenate([np.diff(1.0 - cdf_l), [0.0]])

        d_est[h] = np.sum(p_l * d_i_l)
        sig_est[h] = np.sqrt(np.sum(p_l * (d_i_l - d_est[h]) ** 2))

    print(f"Final Estimated Length: {d_est[-1]}")
    print(f"Final Estimated Variance: {sig_est[-1]}")

    upper_bound = d_est + sig_est * 3.0
    lower_bound = d_est - sig_est * 3.0
    grid_points = np.linspace(0, 5, num_datapoints)

    plt.figure()
    plt.plot(grid_points, d_true * np.ones(num_datapoints), "k--", linewidth=1.5, label="True Length")
    plt.errorbar(grid_points, d_l, sig_l, fmt="o", linewidth=1.5, label="Measurements")
    plt.fill_between(grid_points, lower_bound, upper_bound, color="#EDB120", alpha=0.2, label="95% Confidence")
    plt.plot(grid_points, d_est, color="#EDB120", linewidth=2.0, label="Estimate")

    plt.title("Length Estimation")
    plt.xlabel("Time Step")
    plt.ylabel("Length")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
