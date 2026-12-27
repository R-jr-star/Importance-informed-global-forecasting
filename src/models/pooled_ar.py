from __future__ import annotations

import numpy as np

from ..weights import normalize, series_risk


def calendar_row(cov):
    """Return one finite row of known calendar features."""
    values = np.asarray(cov, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a finite nonempty calendar-feature row")
    return values.tolist()


class PooledAR:
    """Linear AR with shared lag effects and series-specific fixed intercepts."""

    def __init__(self, lag=3, l2=.01, method="ours", beta=None, gamma=None,
                 alpha=None, variance_options=None):
        # An integer means conventional AR(p). A sequence such as (1, 7)
        # includes only those exact lags.
        if np.isscalar(lag):
            value = int(lag)
            lags = tuple(range(1, value+1))
        else:
            lags = tuple(sorted({int(value) for value in lag}))
        if not lags or lags[0] <= 0:
            raise ValueError("AR lags must be positive")
        self.lags, self.max_lag = lags, max(lags)
        self.lag, self.l2, self.method = self.max_lag, l2, method
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        options = variance_options or {}
        self.variance_pseudocount = float(options.get("shrinkage_pseudocount", 10.))
        self.variance_floor_fraction = float(options.get("floor_fraction", .05))
        if self.variance_pseudocount < 0 or not 0 < self.variance_floor_fraction <= 1:
            raise ValueError("Invalid residual-variance shrinkage settings")

    def row(self, history, cov, series):
        """Build one design row from fixed effects, lags and calendar data."""
        lagged = np.asarray([history[-lag] for lag in self.lags], float)
        x = [1.] + [float(series == k) for k in range(1, self.series)]
        x += lagged.tolist()+calendar_row(cov)
        if self.method == "feature":
            x += (lagged*self.z[series]).tolist()
        return x

    def fit(self, histories, covariates, scores):
        """Create all valid windows and solve the selected weighted objective."""
        self.series = len(histories)
        feature = np.log1p(scores)
        self.z = (feature-feature.mean())/max(feature.std(), 1e-12)
        rows, targets, ids = [], [], []
        for i, (history, cov) in enumerate(zip(histories, covariates)):
            for t in range(self.max_lag, len(history)):
                if not np.isfinite(history[t-self.max_lag:t+1]).all():
                    continue
                rows.append(self.row(history[:t], cov[t], i))
                targets.append(history[t])
                ids.append(i)
        x, y, ids = np.asarray(rows), np.asarray(targets), np.asarray(ids)
        counts = np.bincount(ids, minlength=self.series)
        if (counts == 0).any():
            raise ValueError("AR series has no valid training rows")

        self.center = x.mean(axis=0)
        self.center[0] = 0.
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.
        x = (x-self.center)/self.scale

        def solve(weights):
            # Minimize weighted squared error plus ridge. The global intercept
            # is unpenalized; series fixed effects retain the common penalty.
            penalty = np.eye(x.shape[1])*np.sqrt(self.l2/2)
            penalty[0, 0] = 0.
            return np.linalg.lstsq(
                np.vstack([x*np.sqrt(weights[:, None]), penalty]),
                np.r_[y*np.sqrt(weights), np.zeros(x.shape[1])], rcond=None
            )[0]

        self.raw_residual_variance = None
        self.shrunk_residual_variance = None
        if self.method == "adaptive_risk":
            # The pilot is fit only on the current training history. Residual
            # variance is therefore available before the forecast target.
            pilot = solve(np.full(len(y), 1/len(y)))
            residual = y-x@pilot
            variance = np.array([
                np.mean(residual[ids == i]**2) for i in range(self.series)
            ])
            positive = variance[variance > 0]
            if not len(positive):
                raise ValueError("Cannot estimate residual variance weights")
            center = float(np.median(positive))
            raw = np.maximum(variance, .01*center)
            shrink = self.variance_pseudocount/(self.variance_pseudocount+counts)
            shrunk = (1-shrink)*variance+shrink*center
            shrunk = np.maximum(shrunk, self.variance_floor_fraction*center)
            self.raw_residual_variance = raw
            self.shrunk_residual_variance = shrunk
            self.variance_center = center

            if (self.alpha is None or self.beta is None or self.gamma is None
                    or not 0 <= self.alpha <= 1
                    or not 0 <= self.beta <= 1
                    or not 0 <= self.gamma <= 1):
                raise ValueError("Adaptive risk needs alpha, beta and gamma in [0, 1]")
            economic = np.asarray(scores, float)
            if (economic < 0).any():
                raise ValueError("Economic scores must be nonnegative")
            risk = normalize(economic**self.alpha * counts**self.beta
                             * (center/shrunk)**self.gamma)
            row_weights = risk[ids]/counts[ids]
        else:
            risk = series_risk(self.method, counts, scores, beta=self.beta)
            # Total series weight r_i is divided equally across its n_i rows.
            row_weights = risk[ids]/counts[ids]

        self.coef = solve(row_weights)
        self._training_x, self._training_y = x, y
        self._training_ids, self._row_weights = ids, row_weights
        self._series_total_weights = np.array([
            row_weights[ids == i].sum() for i in range(self.series)
        ])
        return self

    def diagnostics(self):
        """Describe AR stability, residual behavior and fitted weights."""
        start = self.series
        stop = start+len(self.lags)
        ar = self.coef[start:stop]/self.scale[start:stop]
        # Convert coefficients from standardized design columns back to the
        # mean-scaled response model.  Series intercepts remain in model space;
        # forecasts are later multiplied by each history mean.
        coefficients = self.coef/self.scale
        adjusted_global_intercept = float(
            coefficients[0]-np.dot(coefficients, self.center))
        series_intercepts = np.full(self.series, adjusted_global_intercept)
        if self.series > 1:
            series_intercepts[1:] += coefficients[1:self.series]
        names = (["global_intercept"]
                 + [f"series_effect_{index}" for index in range(1, self.series)]
                 + [f"lag_{lag}" for lag in self.lags])
        calendar_count = len(coefficients)-stop
        if self.method == "feature":
            calendar_count -= len(self.lags)
        names += [f"calendar_{index}" for index in range(calendar_count)]
        if self.method == "feature":
            names += [f"importance_lag_{lag}" for lag in self.lags]
        ar_full = np.zeros(self.max_lag)
        ar_full[np.asarray(self.lags)-1] = ar
        roots = np.roots(np.r_[1., -ar_full])
        residual = self._training_y-self._training_x@self.coef
        contributions = np.array([
            np.sum(self._row_weights[self._training_ids == i]
                   * residual[self._training_ids == i]**2)
            for i in range(self.series)
        ])
        total = contributions.sum()

        def acf(values, lag):
            values = np.asarray(values, float)
            if len(values) <= lag:
                return np.nan
            values = values-values.mean()
            denominator = values@values
            return (float(values[:-lag]@values[lag:]/denominator)
                    if denominator > 0 else np.nan)

        acf1, acf7, bias = [], [], []
        for i in range(self.series):
            values = residual[self._training_ids == i]
            acf1.append(acf(values, 1))
            acf7.append(acf(values, 7))
            bias.append(float(values.mean()))
        return {
            "ar_lags": list(self.lags), "ar_coefficients": ar.tolist(),
            "coefficient_names": names,
            "coefficients_standardized_design": self.coef.tolist(),
            "coefficients_model_scale": coefficients.tolist(),
            "adjusted_global_intercept_model_scale": adjusted_global_intercept,
            "series_intercepts_model_scale": series_intercepts.tolist(),
            "companion_root_moduli": np.abs(roots).tolist(),
            "stable": bool(np.all(np.abs(roots) < 1)),
            "condition_number": float(np.linalg.cond(self._training_x)),
            "residual_acf1": acf1, "residual_acf7": acf7,
            "residual_bias": bias,
            "series_total_weights": self._series_total_weights.tolist(),
            "pilot_raw_residual_variance": (
                None if self.raw_residual_variance is None
                else self.raw_residual_variance.tolist()),
            "pilot_shrunk_residual_variance": (
                None if self.shrunk_residual_variance is None
                else self.shrunk_residual_variance.tolist()),
            "objective_contribution_share": (
                contributions/total if total > 0 else np.zeros(self.series)).tolist(),
        }

    def predict(self, histories, future_cov):
        """Recursively forecast without revealing observations in the horizon."""
        out = []
        for i, history in enumerate(histories):
            work = list(history)
            forecast = []
            for cov in future_cov:
                row = (np.asarray(self.row(work, cov, i))-self.center)/self.scale
                value = float(row@self.coef)
                if not np.isfinite(value):
                    raise ValueError("AR recursive forecast diverged")
                forecast.append(value)
                work.append(value)
            out.append(forecast)
        return np.asarray(out)

    def predict_with_updates(self, histories, future_cov, observed):
        """Forecast one step, then reveal that step's realized observation."""
        observed = np.asarray(observed, dtype=float)
        if observed.shape != (len(histories), len(future_cov)):
            raise ValueError("Observed updates must be [series, horizon]")
        work = [list(history) for history in histories]
        out = np.empty_like(observed, dtype=float)
        for step, cov in enumerate(future_cov):
            for series in range(len(work)):
                row = (np.asarray(self.row(work[series], cov, series))
                       - self.center)/self.scale
                value = float(row@self.coef)
                if not np.isfinite(value):
                    raise ValueError("AR one-step forecast diverged")
                out[series, step] = value
            for series in range(len(work)):
                work[series].append(float(observed[series, step]))
        return out


def fit_predict(method, histories, covariates, future_cov, scores, lag, l2,
                return_diagnostics=False, beta=None, gamma=None, alpha=None,
                observed_updates=None,
                variance_options=None):
    """Common prediction interface for pooled, local and naive methods."""
    if method == "naive":
        if observed_updates is None:
            prediction = np.array([[history[-1]]*len(future_cov)
                                   for history in histories])
        else:
            updates = np.asarray(observed_updates, float)
            prediction = np.empty_like(updates)
            last = np.asarray([history[-1] for history in histories], float)
            for step in range(len(future_cov)):
                prediction[:, step] = last
                last = updates[:, step]
        return (prediction, None) if return_diagnostics else prediction
    if method == "seasonal_naive":
        season = len(future_cov)
        if any(len(history) < season for history in histories):
            raise ValueError("Seasonal naive needs at least one complete forecast season")
        if observed_updates is None:
            prediction = np.array([history[-season:] for history in histories])
        else:
            updates = np.asarray(observed_updates, float)
            prediction = np.empty_like(updates)
            work = [list(history) for history in histories]
            for step in range(season):
                prediction[:, step] = [history[-season] for history in work]
                for series in range(len(work)):
                    work[series].append(float(updates[series, step]))
        return (prediction, None) if return_diagnostics else prediction
    if method == "local":
        pieces = []
        for series, (history, cov) in enumerate(zip(histories, covariates)):
            model = PooledAR(lag, l2, "original").fit(
                [history], [cov], np.ones(1))
            if observed_updates is None:
                piece = model.predict([history], future_cov)
            else:
                piece = model.predict_with_updates(
                    [history], future_cov,
                    np.asarray(observed_updates)[series:series+1])
            pieces.append(piece)
        prediction = np.concatenate(pieces)
        return (prediction, None) if return_diagnostics else prediction
    model = PooledAR(lag, l2, method, beta=beta, gamma=gamma, alpha=alpha,
                     variance_options=variance_options).fit(
                         histories, covariates, scores)
    prediction = (model.predict(histories, future_cov)
                  if observed_updates is None
                  else model.predict_with_updates(
                      histories, future_cov, observed_updates))
    return (prediction, model.diagnostics()) if return_diagnostics else prediction
