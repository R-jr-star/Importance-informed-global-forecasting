"""Run the isolated M5 local-versus-original-pooling supplement.

This experiment deliberately does not compute a train-test error gap.  It saves
only genuinely out-of-sample rolling forecasts.  Hyperparameters are frozen so
that the comparison isolates local estimation versus window-uniform pooling.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import config_id, environment, load_json, save_json, save_npz
from .data.m5_daily_price_tier import M5PriceTierDailyData
from .run_pooled_limited import fit_forecast


def assigned_lengths(panel_size, seed, panel_id, profiles):
    """Return one reproducible within-panel permutation of a length profile."""
    key = str(int(panel_size))
    if key not in profiles:
        raise ValueError(f"No history-length profile for {panel_size} series")
    values = np.asarray(profiles[key], dtype=int)
    if len(values) != panel_size or len(np.unique(values)) != panel_size:
        raise ValueError("Each panel-size profile must contain distinct lengths")
    # Mixing the panel ID into the fixed seed prevents every panel from giving
    # the same department/price tier the same history length.
    rng = np.random.default_rng(int(seed) + 1009 * int(panel_id))
    return rng.permutation(values)


def validate_config(config, data):
    """Reject accidental changes that would alter the supplement's meaning."""
    if config.get("forecast_protocol") != "rolling_one_step":
        raise ValueError("Supplement requires rolling one-step forecasts")
    if config.get("methods") != ["local", "original"]:
        raise ValueError("Supplement compares only local and original pooling")
    if config.get("primary_metric") != "SMSE":
        raise ValueError("Supplement requires unweighted SMSE as primary metric")
    lag = tuple(int(value) for value in config["lag"])
    if lag != (1, 7):
        raise ValueError("Frozen supplement specification uses lags [1, 7]")
    if float(config["l2"]) != 0.01:
        raise ValueError("Frozen supplement specification uses lambda=0.01")
    if len(config["assignment_seeds"]) != 5:
        raise ValueError("Supplement requires five prespecified assignments")
    if data.manifest["horizon"] != 7 or data.manifest["origin_stride"] != 7:
        raise ValueError("Expected seven-day nonoverlapping M5 test blocks")


def run(config):
    """Fit both models for every panel, assignment and test origin."""
    data = M5PriceTierDailyData(config["data"])
    validate_config(config, data)
    root = Path(config["output"]) / f"supplementary_{config_id(config)}"
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    save_json(root / "config.json", config)
    save_json(root / "environment.json", environment())

    lag = tuple(int(value) for value in config["lag"])
    max_lag = max(lag)
    l2 = float(config["l2"])
    origins = np.asarray(data.manifest["test_origins"], dtype=int)
    horizon = int(data.manifest["horizon"])
    panels = data.manifest["panels"]
    total = len(panels) * len(config["assignment_seeds"])
    completed = 0

    for panel in panels:
        indices = np.asarray(panel["indices"], dtype=int)
        for seed in config["assignment_seeds"]:
            path = raw / f"panel_{panel['panel']:03d}_seed_{seed}.npz"
            if path.exists():
                completed += 1
                continue
            lengths = assigned_lengths(
                len(indices), seed, panel["panel"], config["history_lengths"])
            if (lengths <= max_lag).any():
                raise ValueError("Every history must exceed the maximum lag")

            target_all, scales_all = [], []
            forecasts = {method: [] for method in config["methods"]}
            frozen_panel = {**panel, "history_lengths": lengths.tolist()}
            for origin in origins:
                histories = data.histories(frozen_panel, int(origin))
                covariates = [
                    np.asarray(data.cov[origin-length:origin], dtype=float)
                    for length in lengths
                ]
                future_cov = np.asarray(
                    data.cov[origin:origin+horizon], dtype=float)
                target = np.asarray(
                    data.values[origin:origin+horizon, indices], dtype=float).T
                # Economic scores are irrelevant for local and original models.
                neutral_scores = np.ones(len(indices), dtype=float)
                origin_scales = None
                for method in config["methods"]:
                    prediction, scales, _ = fit_forecast(
                        method, histories, covariates, future_cov,
                        neutral_scores, lag, l2,
                        observed_updates=target)
                    forecasts[method].append(prediction)
                    if origin_scales is None:
                        origin_scales = scales
                    elif not np.allclose(origin_scales, scales):
                        raise RuntimeError("Models used different preprocessing scales")
                target_all.append(target)
                scales_all.append(origin_scales)

            save_npz(
                path,
                panel=np.asarray([panel["panel"]], dtype=int),
                seed=np.asarray([seed], dtype=int),
                indices=indices,
                series_ids=data.metadata.iloc[indices].id.to_numpy(dtype=str),
                history_lengths=lengths,
                training_window_counts=lengths-max_lag,
                theoretical_factor=np.sqrt((lengths-max_lag) /
                                           np.sum(lengths-max_lag)),
                origins=origins,
                origin_dates=data.calendar.iloc[origins].date.to_numpy(dtype=str),
                targets=np.asarray(target_all),
                history_scales=np.asarray(scales_all),
                prediction_local=np.asarray(forecasts["local"]),
                prediction_original=np.asarray(forecasts["original"]),
            )
            completed += 1
            print(
                f"completed {completed}/{total}: panel={panel['panel']} seed={seed}",
                flush=True)

    save_json(root / "run_manifest.json", {
        "purpose": "Empirical illustration of pooling under limited histories",
        "not_estimated": "theoretical generalization bound",
        "panels": len(panels),
        "assignment_seeds": config["assignment_seeds"],
        "test_origins": origins.tolist(),
        "horizon": horizon,
        "methods": config["methods"],
        "lag": list(lag),
        "l2": l2,
        "raw_files": total,
    })
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(run(load_json(args.config)))


if __name__ == "__main__":
    main()
