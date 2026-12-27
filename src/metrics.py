"""One panel/origin at a time. No seed pooling and no weight redefinition."""
from __future__ import annotations

import numpy as np

from .weights import normalize


def evaluate(target, prediction, histories, scores, samples=None, season=7,
             history_scales=None):
    """Evaluate one panel and origin; targets and forecasts have shape [series, horizon].

    Histories precede the forecast; scores are fixed reference importance values,
    not perturbed training weights. Optional samples have shape
    [draws, series, horizon] and support probabilistic evaluation.
    """
    y = np.asarray(target, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    if y.ndim != 2 or y.shape != pred.shape:
        raise ValueError("Expected target and prediction shaped [series, horizon]")
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite forecasts must be reported, not silently excluded")
    observed = np.isfinite(y)
    # Genuine zeros are observed; only nonfinite targets are treated as missing.
    counts = observed.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("An entire series has no observed forecast targets")
    pi = normalize(scores)
    if len(pi) != len(y) or len(histories) != len(y):
        raise ValueError("Series metadata do not match forecasts")
    histories = [np.asarray(h, dtype=float) for h in histories]
    means = np.array([np.nanmean(h) for h in histories])
    # The caller supplies each series' actually available pre-cutoff history.
    # Structural leading zeros before the series start are excluded, while
    # genuine zeros after start remain part of the plain data mean.
    scales = (np.array([np.nanmean(np.abs(h)) for h in histories])
              if history_scales is None else np.asarray(history_scales, float))
    if scales.shape != (len(y),):
        raise ValueError("history_scales must contain one value per series")
    valid_scale = np.isfinite(means) & (means > 0)
    valid_swmse = np.isfinite(scales) & (scales > 0)
    abs_pred = pred
    # The caller supplies point predictions; DeepAR uses the predictive median
    # for every point metric and samples for probabilistic metrics.
    abs_error = np.where(observed, np.abs(y - abs_pred), 0.)
    sq_error = np.where(observed, (y - pred)**2, 0.)
    mae = abs_error.sum(axis=1) / counts
    # Average squared errors over horizons within each series before aggregation.
    # WMSE is neither scaled by historical means nor square-rooted.
    mse = sq_error.sum(axis=1) / counts
    srmse = np.divide(np.sqrt(sq_error.sum(axis=1) / counts), means,
                       out=np.full(len(y), np.nan), where=valid_scale)
    # sRMSE_i = RMSE_i / historical mean; zero means do not yield valid scores.
    totals = np.where(observed, np.abs(y), 0.).sum(axis=1)
    total = totals.sum()
    nd_i = np.divide(abs_error.sum(axis=1), totals,
                     out=np.full(len(y), np.nan), where=totals > 0)
    mase = []
    # MASE_i uses mean(|history[t] - history[t-season]|) from pre-forecast history.
    for h, error in zip(histories, mae):
        diffs = np.abs(h[season:] - h[:-season]) if len(h) > season else np.array([])
        valid = diffs[np.isfinite(diffs)]
        denominator = valid.mean() if len(valid) else np.nan
        mase.append(error / denominator if denominator > 0 else np.nan)
    valid_mase = np.isfinite(mase)
    scaled_mse = np.divide(mse, scales**2, out=np.full(len(y), np.nan), where=valid_swmse)
    swmse = (pi @ scaled_mse if np.all(valid_swmse | (pi == 0)) else np.nan)
    result = {
        "MAE": mae.mean(), "WMAE": pi @ mae,
        "MSE": mse.mean(), "WMSE": pi @ mse,
        "SMSE": np.nanmean(scaled_mse) if valid_swmse.any() else np.nan,
        "SWMSE": swmse, "SWMSE_valid_series": int(valid_swmse.sum()),
        # ND is aggregate absolute error divided by aggregate absolute targets;
        # ND_w averages per-series ratios using pi_i. FRP=sum(c_i*MAE_i)
        # is an error-exposure proxy, not realized profit loss.
        "ND": abs_error.sum() / total if total > 0 else np.nan,
        "ND_w": np.sum(pi[pi > 0] * nd_i[pi > 0]),
        "sRMSE": srmse.mean(), "sRMSE_w": np.sum(pi[pi > 0]*srmse[pi > 0]),
        "sRMSE_valid_series": int(valid_scale.sum()),
        "FRP": np.asarray(scores) @ mae,
        "MASE": np.asarray(mase)[valid_mase].mean() if valid_mase.any() else np.nan,
        "MASE_valid_series": int(valid_mase.sum()),
        "observed_targets": int(observed.sum()), "series": len(y),
    }
    if samples is not None:
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 3 or samples.shape[1:] != y.shape or len(samples) < 2:
            raise ValueError("Expected samples shaped [draw>=2, series, horizon]")
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite forecast samples")
        for rho in (0.5, 0.9):
            # Pinball loss max(rho*e, (rho-1)*e), with e=y-predicted quantile;
            # this is not normalized rho-risk.
            diff = y - np.quantile(samples, rho, axis=0)
            loss = np.where(observed, np.maximum(rho*diff, (rho-1)*diff), 0.)
            per_series = loss.sum(axis=1) / counts
            result[f"rho_{rho}"] = loss.sum() / counts.sum()
            result[f"rho_{rho}_w"] = pi @ per_series
        draws = len(samples)
        ordered = np.sort(samples, axis=0)
        # Fair CRPS = mean_s|x_s-y| - sum_{s!=t}|x_s-x_t|/[2*S*(S-1)].
        # A sorting identity avoids allocating an S-by-S difference matrix.
        coefficients = (2*np.arange(1, draws+1)-draws-1)[:, None, None]
        crps = np.abs(samples-y).mean(axis=0) - (coefficients*ordered).sum(axis=0)/(draws*(draws-1))
        crps_i = np.where(observed, crps, 0.).sum(axis=1)/counts
        result["CRPS"] = np.mean(crps_i)
        result["CRPS_w"] = pi @ crps_i
        for coverage in (0.8, 0.95):
            # Report coverage and width together for central prediction intervals.
            tail = (1-coverage)/2
            lo, hi = np.quantile(samples, [tail, 1-tail], axis=0)
            hit = (lo <= y) & (y <= hi) & observed
            result[f"coverage_{coverage}"] = np.mean(hit.sum(axis=1)/counts)
            result[f"width_{coverage}"] = np.mean(np.where(observed, hi-lo, 0.).sum(axis=1)/counts)
    return result


def aggregate(rows):
    """Equal average over origins; report missing-metric counts explicitly."""
    # Average equally over forecast origins without pooling window samples.
    if not rows:
        raise ValueError("No evaluation origins")
    metrics = {}
    for key in rows[0]:
        values = np.array([r.get(key, np.nan) if r.get(key) is not None else np.nan for r in rows], float)
        finite = np.isfinite(values)
        metrics[key] = float(values[finite].mean()) if finite.any() else None
        if not finite.all():
            metrics[key+"_valid_origins"] = int(finite.sum())
    return metrics
