"""M5 paper workflow with fixed series-weight exponents and local AR selection.

The global exponent search and archived result reuse are intentionally omitted.
For each panel, method and origin, select AR order and ridge penalty on the
last seven training observations, then refit and evaluate rolling one-step
forecasts over the next seven days. Outputs are generated from scratch.
"""
from __future__ import annotations

import argparse
import copy
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_json, save_json, save_npz
from .data.m5_daily_price_tier import M5PriceTierDailyData
from .metrics import aggregate, evaluate
from .models.pooled_ar import fit_predict
from .preprocessing import history_mean_scales, scale_histories


def configured_panels(source, config):
    """Use the balanced, pre-specified history-length design of the paper."""
    panels = copy.deepcopy(source)
    design = config.get("history_length_design")
    if design is None:
        return panels
    rng = np.random.default_rng(int(design.get("seed", 0)))
    by_count = design["values_by_count"]
    for count in sorted({len(panel["indices"]) for panel in panels}):
        lengths = np.asarray(by_count[str(count)], dtype=int)
        if (len(lengths) != count or (lengths <= 0).any()
                or lengths.max() > config.get("history_length_limit", 10**9)
                or lengths.min() <= max(config["lags"])):
            raise ValueError("Invalid history-length design")
        members = [panel for panel in panels if len(panel["indices"]) == count]
        base = rng.permutation(lengths)
        shifts = []
        while len(shifts) < len(members):
            shifts.extend(rng.permutation(count).tolist())
        for position, panel in enumerate(members):
            panel["history_lengths"] = (
                np.roll(base, shifts[position]).tolist()
                if design.get("balanced", False) else rng.permutation(lengths).tolist()
            )
    return panels


def fit_forecast(method, histories, covariates, future_cov, scores, lag, l2,
                 parameters, observed_updates, variance_options):
    """Fit in series-scaled space, then return predictions in original units."""
    scales = history_mean_scales(histories)
    scaled = scale_histories(histories, scales)
    updates = np.asarray(observed_updates, float) / scales[:, None]
    prediction = fit_predict(
        method, scaled, covariates, future_cov, scores, lag, l2,
        alpha=parameters.get("alpha"), beta=parameters.get("beta"),
        gamma=parameters.get("gamma"), observed_updates=updates,
        variance_options=variance_options,
    )
    return prediction * scales[:, None], scales


def fit_origin(data, panel, origin, spec, cfg):
    """Select lag/ridge on a history-only holdout and forecast one test block."""
    holdout = int(cfg["internal_holdout"])
    indices = panel["indices"]
    lengths = np.asarray(panel["history_lengths"], int)
    full = data.histories(panel, origin)
    method = spec["method"]
    options = cfg["variance_options"]
    selected = None
    if method == "seasonal_naive":
        lag, l2 = 1, 0.0
    else:
        if np.any(lengths - holdout <= max(cfg["lags"])):
            raise ValueError("Training prefixes must exceed the largest lag")
        train = [history[:-holdout] for history in full]
        validation = np.asarray([history[-holdout:] for history in full])
        train_cov = [np.asarray(data.cov[origin-length:origin-holdout], float)
                     for length in lengths]
        validation_cov = np.asarray(data.cov[origin-holdout:origin], float)
        scores = data.scores(indices, origin-holdout, lookbacks=lengths-holdout)
        trials = []
        for lag, l2 in itertools.product(cfg["lags"], cfg["l2"]):
            pred, _ = fit_forecast(method, train, train_cov, validation_cov,
                                   scores, lag, l2, spec, validation, options)
            score = evaluate(validation, pred, train, scores,
                             season=data.manifest["season"])["SWMSE"]
            trials.append({"lag": lag, "l2": l2, "validation_SWMSE": score})
        selected = min(trials, key=lambda trial: trial["validation_SWMSE"])
        lag, l2 = selected["lag"], selected["l2"]
    full_cov = [np.asarray(data.cov[origin-length:origin], float) for length in lengths]
    reference = data.scores(indices, origin, lookbacks=lengths)
    target = np.asarray(data.values[origin:origin+holdout, indices], float).T
    prediction, scales = fit_forecast(
        method, full, full_cov, np.asarray(data.cov[origin:origin+holdout], float),
        reference, lag, l2, spec, target, options,
    )
    return {
        "metrics": evaluate(target, prediction, full, reference,
                            season=data.manifest["season"]),
        "selection": selected, "prediction": prediction, "target": target,
        "reference": reference, "scales": scales,
    }


def run(cfg, output, panel_limit=None, origin_limit=None, methods=None):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(
            f"M5 output directory is not empty: {output}. "
            "Choose a new or empty output directory to avoid overwriting results.")
    data = M5PriceTierDailyData(cfg["data"])
    panels = configured_panels(data.manifest["panels"], cfg)
    if panel_limit is not None:
        panels = panels[:panel_limit]
    origins = data.manifest["test_origins"][:origin_limit]
    selected_methods = methods or list(cfg["methods"])
    unknown = set(selected_methods) - set(cfg["methods"])
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for panel in panels:
        for label in selected_methods:
            spec = cfg["methods"][label]
            path = output / "panels" / f"panel_{panel['panel']:03d}" / label
            rows, selections = [], []
            for origin in origins:
                result = fit_origin(data, panel, origin, spec, cfg)
                rows.append(result["metrics"])
                if result["selection"] is not None:
                    selections.append({"origin": origin, **result["selection"]})
                save_npz(path / f"origin_{origin}.npz", target=result["target"],
                         prediction=result["prediction"], scores_reference=result["reference"],
                         history_scales=result["scales"])
            summary = {"panel": panel["panel"], "method": label, "parameters": spec,
                       "origins": origins, "selection_per_origin": selections,
                       "metrics": aggregate(rows), "per_origin": rows}
            save_json(path / "summary.json", summary)
            records.append({"panel": panel["panel"], "store_id": panel["store_id"],
                            "cat_id": panel["cat_id"], "method": label,
                            **summary["metrics"]})
            print(f"panel={panel['panel']} method={label} SWMSE={summary['metrics']['SWMSE']:.6g}", flush=True)
    frame = pd.DataFrame(records)
    metrics = ["SWMSE", "sRMSE_w", "WMAE"]
    frame.to_csv(output / "panel_metrics.csv", index=False)
    frame.groupby("method")[metrics].mean().to_csv(output / "overall_metrics.csv")
    frame.groupby(["cat_id", "method"])[metrics].mean().to_csv(output / "category_metrics.csv")
    save_json(output / "run_manifest.json", {"config": cfg, "panels": len(panels),
                                               "origins": origins, "methods": selected_methods})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m5.json")
    parser.add_argument("--output", help="Override configured output directory")
    parser.add_argument("--panel-limit", type=int)
    parser.add_argument("--origin-limit", type=int)
    parser.add_argument("--methods", nargs="+", help="Names from the configuration")
    args = parser.parse_args()
    cfg = load_json(args.config)
    print(run(cfg, Path(args.output or cfg["output"]), args.panel_limit,
              args.origin_limit, args.methods))


if __name__ == "__main__":
    main()
