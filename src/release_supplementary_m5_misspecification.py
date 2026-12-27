"""M5 stress test for multiplicatively misspecified economic importance.

This supplement is deliberately separate from the final M5 runner.  It freezes
the lag and ridge choices already made in the main experiment, perturbs only
the economic-score input used for fitting, and always evaluates forecasts with
the unperturbed score.  Therefore any change is attributable to weight error,
not to a new data split or another round of hyperparameter selection.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import config_id, environment, load_json, save_json
from .data.m5_daily_price_tier import M5PriceTierDailyData
from .metrics import evaluate
from .run_pooled import configured_panels
from .run_pooled_limited import fit_forecast
from .weights import normalize


METHODS = {
    "economic": {"model_method": "ours", "alpha": None, "beta": None,
                 "gamma": None},
    "adaptive_risk": {"model_method": "adaptive_risk"},
}


def lognormal_perturbation(scores, sigma, standard_normal):
    """Return c_i exp(sigma*z_i); normalization is left to the model.

    The same z_i is reused across origins and sigma values for a series.  This
    represents a persistent measurement error and gives nested, common-random-
    number comparisons.  The usual -sigma**2/2 correction is omitted because
    it is common to all series and disappears after weight normalization.
    """
    scores = np.asarray(scores, float)
    z = np.asarray(standard_normal, float)
    if scores.shape != z.shape or (scores <= 0).any() or sigma < 0:
        raise ValueError("Need positive scores, matching noise, and sigma >= 0")
    return scores*np.exp(float(sigma)*z)


def _method_spec(label, config):
    if label not in METHODS:
        raise ValueError(f"Unknown sensitivity method: {label}")
    spec = dict(METHODS[label])
    if label == "adaptive_risk":
        spec.update(config["adaptive_parameters"])
    return spec


def _main_choices(root, panel, label):
    summary = load_json(root/"panels"/f"panel_{panel:03d}"/label/"summary.json")
    return {int(row["origin"]): row for row in summary["selection_per_origin"]}


def _forecast(data, panel, origin, scores, choice, spec, config):
    """Refit on the complete limited history and make rolling one-step forecasts."""
    indices = panel["indices"]
    lengths = np.asarray(panel["history_lengths"], int)
    histories = data.histories(panel, origin)
    covariates = [np.asarray(data.cov[origin-length:origin], float)
                  for length in lengths]
    target = np.asarray(
        data.values[origin:origin+config["internal_holdout"], indices], float
    ).T
    prediction, scales, diagnostic = fit_forecast(
        spec["model_method"], histories, covariates,
        np.asarray(data.cov[origin:origin+config["internal_holdout"]], float),
        scores, choice["lag"], choice["l2"], beta=spec.get("beta"),
        gamma=spec.get("gamma"), alpha=spec.get("alpha"), diagnostics=True,
        observed_updates=target, variance_options=config["variance_options"])
    return histories, target, prediction, scales, diagnostic


def _scaled_mse(target, prediction, scales):
    return np.mean(((np.asarray(target)-np.asarray(prediction))
                    / np.asarray(scales)[:, None])**2, axis=1)


def _write_rows(path, rows):
    if not rows:
        raise ValueError("No sensitivity rows were produced")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config, panel_ids=None):
    """Run all requested panels and store one tidy row per panel/origin/run."""
    if config.get("forecast_protocol") != "rolling_one_step":
        raise ValueError("Sensitivity supplement requires rolling one-step forecasts")
    data = M5PriceTierDailyData(config["data"])
    panels = configured_panels(data.manifest["panels"], config)
    if panel_ids is not None:
        wanted = set(panel_ids)
        panels = [panel for panel in panels if panel["panel"] in wanted]
    root = Path(config["output"])/f"misspecification_{config_id(config)}"
    root.mkdir(parents=True, exist_ok=True)
    save_json(root/"config.json", config)
    save_json(root/"environment.json", environment())
    main_root = Path(config["main_result_root"])
    rows = []

    for panel in panels:
        panel_id = int(panel["panel"])
        indices = panel["indices"]
        metadata = data.metadata.iloc[indices]
        # One persistent z_i vector for every panel and seed.  It is shared by
        # both fitted methods, all origins, and all sigma levels.
        noise = {int(seed): np.random.default_rng(int(seed)+1009*panel_id)
                 .standard_normal(len(indices)) for seed in config["seeds"]}
        for label in config["methods"]:
            spec = _method_spec(label, config)
            choices = _main_choices(main_root, panel_id, label)
            for origin in data.manifest["test_origins"]:
                true_scores = data.scores(indices, origin,
                                          lookbacks=panel["history_lengths"])
                choice = choices[int(origin)]
                histories, target, oracle_prediction, oracle_scales, oracle_diag = (
                    _forecast(data, panel, origin, true_scores, choice, spec, config))
                oracle_weights = np.asarray(oracle_diag["series_total_weights"], float)
                oracle_series_smse = _scaled_mse(
                    target, oracle_prediction, oracle_scales)
                oracle_aligned = float(oracle_weights@oracle_series_smse)
                oracle_metrics = evaluate(
                    target, oracle_prediction, histories, true_scores,
                    season=data.manifest["season"])
                oracle_coef = np.asarray(
                    oracle_diag["coefficients_standardized_design"], float)

                for sigma in config["sigmas"]:
                    active_seeds = [config["seeds"][0]] if float(sigma) == 0 else config["seeds"]
                    for seed in active_seeds:
                        estimated_scores = lognormal_perturbation(
                            true_scores, sigma, noise[int(seed)])
                        if float(sigma) == 0:
                            prediction, scales, diagnostic = (
                                oracle_prediction, oracle_scales, oracle_diag)
                        else:
                            _, _, prediction, scales, diagnostic = _forecast(
                                data, panel, origin, estimated_scores, choice,
                                spec, config)
                        estimated_weights = np.asarray(
                            diagnostic["series_total_weights"], float)
                        series_smse = _scaled_mse(target, prediction, scales)
                        aligned = float(oracle_weights@series_smse)
                        metrics = evaluate(target, prediction, histories, true_scores,
                                           season=data.manifest["season"])
                        coef = np.asarray(
                            diagnostic["coefficients_standardized_design"], float)
                        rows.append({
                            "panel": panel_id,
                            "store_id": panel["store_id"],
                            "cat_id": panel["cat_id"],
                            "method": label,
                            "origin": int(origin),
                            "origin_date": str(data.calendar.iloc[origin].date),
                            "sigma": float(sigma),
                            "seed": int(seed),
                            "series": len(indices),
                            "weight_l1": float(np.abs(
                                estimated_weights-oracle_weights).sum()),
                            "economic_weight_l1": float(np.abs(
                                normalize(estimated_scores)-normalize(true_scores)).sum()),
                            "coefficient_relative_shift": float(
                                np.linalg.norm(coef-oracle_coef)
                                / max(np.linalg.norm(oracle_coef), 1e-12)),
                            "oracle_aligned_smse": aligned,
                            "oracle_aligned_smse_oracle": oracle_aligned,
                            "SWMSE": metrics["SWMSE"],
                            "SWMSE_oracle": oracle_metrics["SWMSE"],
                            "WMAE": metrics["WMAE"],
                            "WMAE_oracle": oracle_metrics["WMAE"],
                            "sRMSE_w": metrics["sRMSE_w"],
                            "sRMSE_w_oracle": oracle_metrics["sRMSE_w"],
                            "SMSE": metrics["SMSE"],
                            "SMSE_oracle": oracle_metrics["SMSE"],
                            "FRP": metrics["FRP"],
                            "FRP_oracle": oracle_metrics["FRP"],
                        })
        print(f"completed panel={panel_id}", flush=True)

    _write_rows(root/"raw_results.csv", rows)
    save_json(root/"design.json", {
        "data_schema": data.manifest["schema"],
        "panels": len(panels),
        "origins": data.manifest["test_origins"],
        "noise": "c_tilde_i,o = c_i,o exp(sigma z_i); z_i fixed by panel and seed",
        "evaluation_weights": "unperturbed economic importance",
        "hyperparameters": "frozen per panel/origin from the final M5 experiment",
        "sigma_zero_repetitions": 1,
        "series_ids": data.metadata.id.astype(str).tolist(),
    })
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--panels", nargs="+", type=int)
    args = parser.parse_args()
    print(run(load_json(args.config), args.panels))


if __name__ == "__main__":
    main()
