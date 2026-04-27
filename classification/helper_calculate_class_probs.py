import numpy as np


def helper_calculate_class_probs(classes, mean_value, sig_value, prior=1e-5):
    """Compute class likelihoods and posterior probabilities.

    Args:
        classes: Iterable of (class_name, class_mean, class_std_dev).
        mean_value: Scalar or 1D array of measured means.
        sig_value: Scalar or 1D array of measurement std dev values.
        prior: Shared class prior.

    Returns:
        probs: Posterior probabilities with shape (num_classes, num_measurements).
        likelihoods: Likelihood values with shape (num_classes, num_measurements).
    """
    mean_arr = np.atleast_1d(np.asarray(mean_value, dtype=float))
    sig_arr = np.atleast_1d(np.asarray(sig_value, dtype=float))

    if sig_arr.size == 1:
        sig_arr = np.full_like(mean_arr, float(sig_arr.item()))
    elif sig_arr.shape != mean_arr.shape:
        raise ValueError("sig_value must be scalar or match mean_value shape")

    num_classes = len(classes)
    likelihoods = np.zeros((num_classes, mean_arr.size), dtype=float)

    for i, (_, class_mu, class_sig) in enumerate(classes):
        combined_sig = np.sqrt(class_sig**2 + sig_arr**2)
        likelihoods[i, :] = (1.0 / (np.sqrt(2.0 * np.pi) * combined_sig)) * np.exp(
            -((mean_arr - class_mu) ** 2) / (2.0 * combined_sig**2)
        )

    marginal_measured = np.sum(likelihoods * prior, axis=0)
    probs = np.divide(
        likelihoods * prior,
        marginal_measured,
        out=np.zeros_like(likelihoods),
        where=marginal_measured > 0,
    )

    return probs, likelihoods
