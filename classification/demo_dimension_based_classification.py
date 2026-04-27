import numpy as np
import matplotlib.pyplot as plt

from helper_calculate_class_probs import helper_calculate_class_probs


def normpdf(x, mu, sig):
    return (1.0 / (np.sqrt(2.0 * np.pi) * sig)) * np.exp(-((x - mu) ** 2) / (2.0 * sig**2))


def main():
    classes = [
        ("Pedestrian", 1.0, 0.2),
        ("Cyclist", 1.8, 0.3),
        ("Motorcycle", 2.2, 0.5),
        ("Car", 4.8, 0.74),
        ("Truck", 12.0, 2.0),
    ]

    measured_length = 2.5378
    measured_sig = 0.2950

    probs, likelihoods = helper_calculate_class_probs(classes, measured_length, measured_sig)
    probs = probs[:, 0]

    x = np.arange(0.0, 20.001, 0.001)
    colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

    plt.figure()
    plt.grid(True)

    for i, (class_name, class_mu, class_sig) in enumerate(classes):
        plt.plot(
            x,
            normpdf(x, class_mu, class_sig),
            label=class_name,
            linewidth=1.5,
            color=colors[i],
        )

    confidence = float(np.max(likelihoods))
    print("--- Results ---")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("---------------")

    for i, (class_name, _, _) in enumerate(classes):
        print(f"Class: {class_name}")
        print(f"Posterior Probability: {probs[i] * 100:.2f}%")

    plt.plot(
        x,
        normpdf(x, measured_length, measured_sig),
        linewidth=2.0,
        color="black",
        label="Measurement",
    )
    plt.axvline(measured_length, color="black", linestyle="--", label="Measured Length")

    plt.legend(loc="upper right", fontsize=10)
    plt.title("Class and Measurement Likelihoods", fontsize=14, fontweight="bold")
    plt.xlabel("Length (m)", fontsize=12)
    plt.ylabel("Probability Density", fontsize=12)
    plt.xlim(0, 20)
    y_min, y_max = plt.ylim()
    plt.ylim(y_min, y_max + 0.5)
    plt.show()


if __name__ == "__main__":
    main()
