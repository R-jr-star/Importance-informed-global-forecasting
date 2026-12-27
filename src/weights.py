from __future__ import annotations

import numpy as np

# External industry-margin proxies, not measured Walmart margins; M5 also uses historical unit prices.
MARGINS = {"FOODS": 0.26, "HOBBIES": 0.35, "HOUSEHOLD": 0.40}
MARGIN_SOURCE = {
    "citation": "Gaur, Fisher & Raman (2005), Management Science 51(2):181–194",
    "doi": "10.1287/mnsc.1040.0298",
    "table": "Table 2 of publicly available May 2004 manuscript",
    "mapping": {"FOODS": "Food Stores", "HOBBIES": "Hobby, Toy, And Game Shops",
                "HOUSEHOLD": "Home Furniture & Equip Stores"},
    "qualification": "External industry scenario, not measured Walmart category margins; "
                     "HOUSEHOLD-to-home-furniture mapping is an author-approved proxy.",
}


def normalize(scores):
    """Normalize pi_i = c_i / sum_k c_k, preserving genuine zero weights."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Weights must be a finite nonempty vector")
    if (scores < 0).any() or scores.sum() <= 0:
        raise ValueError("Weights must be nonnegative with positive total")
    return scores / scores.sum()


def transform(scores, alpha=1., sigma=0., seed=0, groups=None):
    """Perturb TRAINING weights only; callers retain original evaluation scores."""
    # Training importance is proportional to c_i**alpha, optionally after
    # multiplication by exp(N(0, sigma^2)); groups share perturbations.
    if alpha <= 0 or sigma < 0:
        raise ValueError("alpha must be positive and sigma nonnegative")
    c = np.asarray(scores, dtype=float).copy()
    normalize(c)
    if sigma:
        rng = np.random.default_rng(seed)
        if groups is None:
            c *= np.exp(rng.normal(0, sigma, len(c)))
        else:
            keys, inv = np.unique(groups, return_inverse=True)
            c *= np.exp(rng.normal(0, sigma, len(keys)))[inv]
    if alpha == 1.:
        return c
    positive = c > 0
    # Compute powers in log space, subtracting the maximum to avoid overflow.
    # Only relative weights matter here; they need not sum to one.
    logs = np.full_like(c, -np.inf)
    logs[positive] = alpha * np.log(c[positive])
    return np.exp(logs - logs[positive].max())


def series_risk(method, counts, scores, sampler=None, adaptive=None, beta=None):
    """Return total series weights r_i, not per-window or minibatch multipliers.

    For mean window losses L_i, the objective is sum_i r_i L_i.
    Pooled AR: original r_i=n_i/sum(n), window-weighted r_i proportional
    to n_i*c_i, and the proposed economic-only weights proportional to c_i.
    DeepAR: original r_i=q_i and window-weighted r_i proportional to q_i*c_i;
    sampled losses require the multiplier u_i=r_i/q_i.
    """
    counts = np.asarray(counts, dtype=float)
    if (counts <= 0).any():
        raise ValueError("Every training series needs a valid window")
    original = normalize(counts) if sampler is None else normalize(sampler)
    if method in ("original", "feature"):
        return original
    if method == "window":
        return normalize(original * scores)
    if method == "ours":
        return normalize(scores)
    if method == "adaptive":
        if beta is None or not 0 <= beta <= 1:
            raise ValueError("adaptive length correction needs beta in [0, 1]")
        # beta=0 is Ours; beta=1 is Window. Intermediate values retain only
        # part of the implicit training-window-count weight.
        return normalize(np.asarray(scores, float) * counts**beta)
    if method == "uniform":
        return np.full(len(counts), 1 / len(counts))
    if method == "validation":
        if adaptive is None:
            raise ValueError("validation weighting needs independent pilot weights")
        return normalize(adaptive)
    raise ValueError(f"Unknown objective: {method}")


def scale_sampler(counts, scales):
    """Return DeepAR series sampling probabilities q_i proportional to n_i*s_i.

    Windows are sampled uniformly within a selected series.
    """
    return normalize(np.asarray(counts) * np.asarray(scales))
