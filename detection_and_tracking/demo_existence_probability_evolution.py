import numpy as np
import matplotlib.pyplot as plt


def main():
    num_steps = 120
    history_size = 20
    dt = 0.1

    decay_factor = 0.08

    vel_threshold = 2.0
    yaw_threshold = 1.0
    aspect_ratio_threshold = 1.0
    volume_threshold = 1.0

    w_association = 0.3
    w_velocity = 0.1
    w_yaw = 0.1
    w_age = 0.3
    w_aspect_ratio = 0.1
    w_volume = 0.1

    association = np.zeros(num_steps, dtype=float)
    association[:80] = 1.0

    velocity = 5.0 + 0.05 * np.random.randn(num_steps)
    yaw_rate = 0.1 + 0.02 * np.random.randn(num_steps)
    lengths = 4.5 + 0.05 * np.random.randn(num_steps)
    widths = 1.8 + 0.05 * np.random.randn(num_steps)
    heights = 1.6 + 0.02 * np.random.randn(num_steps)

    existence = np.zeros(num_steps, dtype=float)

    f_age = np.zeros(num_steps, dtype=float)
    f_assoc = np.zeros(num_steps, dtype=float)
    f_vel = np.zeros(num_steps, dtype=float)
    f_yaw = np.zeros(num_steps, dtype=float)
    f_ar = np.zeros(num_steps, dtype=float)
    f_vol = np.zeros(num_steps, dtype=float)

    hist_assoc = []
    hist_vel = []
    hist_yaw = []
    hist_ar = []
    hist_vol = []

    consecutive_misses = 0

    for k in range(num_steps):
        hist_assoc.append(float(association[k]))
        hist_vel.append(float(velocity[k]))
        hist_yaw.append(float(yaw_rate[k]))

        ar = widths[k] / lengths[k]
        vol = lengths[k] * widths[k] * heights[k]
        hist_ar.append(float(ar))
        hist_vol.append(float(vol))

        if len(hist_assoc) > history_size:
            hist_assoc.pop(0)
            hist_vel.pop(0)
            hist_yaw.pop(0)
            hist_ar.pop(0)
            hist_vol.pop(0)

        n = len(hist_assoc)

        age = (k + 1) * dt
        age_k = 0.4
        age_offset = 5.0
        f_age[k] = 1.0 / (1.0 + np.exp(-age_k * (age - age_offset)))

        f_assoc[k] = np.sum(hist_assoc) / n

        vel_std = np.std(hist_vel)
        f_vel[k] = 1.0 - min(1.0, vel_std / vel_threshold)

        yaw_std = np.std(hist_yaw)
        f_yaw[k] = 1.0 - min(1.0, yaw_std / yaw_threshold)

        ar_std = np.std(hist_ar)
        f_ar[k] = 1.0 - min(1.0, ar_std / aspect_ratio_threshold)

        vol_std = np.std(hist_vol)
        f_vol[k] = 1.0 - min(1.0, vol_std / volume_threshold)

        p = (
            w_association * f_assoc[k]
            + w_velocity * f_vel[k]
            + w_yaw * f_yaw[k]
            + w_age * f_age[k]
            + w_aspect_ratio * f_ar[k]
            + w_volume * f_vol[k]
        )

        if association[k] == 0:
            consecutive_misses += 1
        else:
            consecutive_misses = 0

        miss_decay = 1.0 - min(1.0, consecutive_misses * decay_factor)
        ramp = min(1.0, n * decay_factor)

        p = p * miss_decay * ramp
        existence[k] = max(0.0, min(1.0, p))

    plt.subplot(2, 1, 1)
    plt.plot(f_age, linewidth=2, label="Age")
    plt.plot(f_assoc, linewidth=2, label="Association")
    plt.plot(f_vel, linewidth=2, label="Velocity")
    plt.plot(f_yaw, linewidth=2, label="Yaw Rate")
    plt.plot(f_ar, linewidth=2, label="Aspect Ratio")
    plt.plot(f_vol, linewidth=2, label="Volume")
    plt.legend()
    plt.title("Existence Factors Over Time")
    plt.xlabel("Time Step")
    plt.ylabel("Factor Value")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(existence, linewidth=2)
    plt.axhline(0.5, linestyle="--", color="k")
    plt.title("Existence Probability Over Time")
    plt.xlabel("Time Step")
    plt.ylabel("Probability")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
