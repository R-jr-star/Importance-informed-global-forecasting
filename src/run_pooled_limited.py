"""One limited-history pooled-AR fit in original observation units."""
from __future__ import annotations

import numpy as np

from .models.pooled_ar import fit_predict
from .preprocessing import history_mean_scales, scale_histories


def fit_forecast(method, histories, covariates, future_cov, scores, lag, l2, beta=None,
                 gamma=None, alpha=None, diagnostics=False, observed_updates=None,
                 variance_options=None):
    """Scale from supplied histories, fit, predict, and restore original units."""
    scales = history_mean_scales(histories)
    scaled = scale_histories(histories, scales)
    scaled_updates = (None if observed_updates is None else
                      np.asarray(observed_updates, float) / scales[:, None])
    result = fit_predict(method, scaled, covariates, future_cov, scores, lag, l2,
                         return_diagnostics=diagnostics, beta=beta, gamma=gamma,
                         alpha=alpha, observed_updates=scaled_updates,
                         variance_options=variance_options)
    if diagnostics:
        prediction, diagnostic = result
    else:
        prediction, diagnostic = result, None
    return prediction * scales[:, None], scales, diagnostic
