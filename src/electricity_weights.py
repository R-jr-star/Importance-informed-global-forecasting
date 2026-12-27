"""Series-level target weights for the Electricity experiments."""
import numpy as np

from .weights import normalize


def target_risk(method, counts, scores, q, variance, alpha, beta, gamma):
    """Return target series probabilities; minibatch multipliers are risk/q."""
    if method in ("original", "feature_only"):
        return normalize(q)
    if method == "series_uniform":
        return np.full(len(q), 1 / len(q))
    if method == "window_weighted":
        return normalize(np.asarray(q, float) * np.asarray(scores, float) ** alpha)
    if gamma != 0 and variance is None:
        raise ValueError("A nonzero reliability exponent requires pilot variance estimates")
    precision = (np.ones(len(q)) if variance is None else
                 np.median(variance) / np.asarray(variance, float))
    return normalize(np.asarray(scores, float) ** alpha
                     * np.asarray(counts, float) ** beta * precision ** gamma)
