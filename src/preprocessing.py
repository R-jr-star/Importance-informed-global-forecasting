"""Leakage-safe transformations shared by forecasting runners."""
from __future__ import annotations

import numpy as np


def history_mean_scales(histories):
    """Return one positive mean-absolute-value scale per training history.

    Only values already present in the supplied histories are read, so callers
    can safely recompute the scales at every rolling forecast origin.
    """
    scales = np.asarray([np.mean(np.abs(np.asarray(h, dtype=float))) for h in histories])
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("history_mean scaling needs a positive finite scale for every series")
    return scales


def scale_histories(histories, scales):
    """Divide each series by its own pre-forecast scale."""
    scales = np.asarray(scales, dtype=float)
    if len(histories) != len(scales):
        raise ValueError("One scale is required for every history")
    return [np.asarray(h, dtype=float) / scale for h, scale in zip(histories, scales)]
