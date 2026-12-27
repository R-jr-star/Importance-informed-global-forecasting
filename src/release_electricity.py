"""Fixed-configuration Electricity experiments, without a parameter search.

The defaults are the final settings recorded for the paper's five seeds.
Predictions and checkpoints are written locally, not included in the release.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .common import environment, load_json, save_json, save_npz, seed_everything
from .data.electricity import ElectricityData
from .electricity_weights import target_risk
from .metrics import aggregate, evaluate
from .models.deepar import DeepAR, Windows, predict
from .training import train
from .weights import scale_sampler


def training_stats(data, cutoff):
    """Compute pre-cutoff active-history scale, importance and feature."""
    histories = [np.asarray(data.values[data.start[i]:cutoff, i], dtype=np.float64)
                 for i in range(data.values.shape[1])]
    if any(len(history) == 0 for history in histories):
        raise ValueError("Every series must start before the statistics cutoff")
    means = np.array([np.nanmean(history) for history in histories])
    if not np.isfinite(means).all() or (means <= 0).any():
        raise ValueError("Every retained series needs a positive training mean")
    scores = np.array([np.nanquantile(history, .95) for history in histories])
    scales = (1 + means).astype(np.float32)
    logged = np.log1p(scores)
    features = ((logged - logged.mean()) / max(logged.std(), 1e-12)).astype(np.float32)
    return scales, scores, features


@torch.no_grad()
def deterministic_mean_forecast(model, data, origin, scales, features, cfg, device):
    """Recursive conditional-mean pilot forecast in the original data scale."""
    model.eval()
    context, horizon = cfg["context"], cfg["horizon"]
    indices = np.arange(data.values.shape[1])
    history = np.asarray(data.values[origin-context:origin], np.float32).T
    if history.shape != (len(indices), context) or not np.isfinite(history).all():
        raise ValueError(f"Incomplete pilot context at origin {origin}")
    ids = torch.as_tensor(indices, device=device)
    feat = torch.as_tensor(features, device=device)
    scale = torch.as_tensor(scales, device=device)
    lag = np.concatenate([np.zeros((len(indices), 1), np.float32), history[:, :-1]], axis=1)
    positions = np.arange(origin-context, origin)[None, :]
    cov = torch.as_tensor(data.covariates(positions, indices[:, None]), device=device)
    _, _, state = model(torch.as_tensor(lag, device=device) / scale[:, None], cov, ids, feat)
    previous = torch.as_tensor(history[:, -1].copy(), device=device) / scale
    output = np.empty((len(indices), horizon), float)
    for step in range(horizon):
        positions = np.full((len(indices), 1), origin + step)
        cov = torch.as_tensor(data.covariates(positions, indices[:, None]), device=device)
        mu, _, state = model(previous[:, None], cov, ids, feat, state)
        previous = mu[:, 0]
        output[:, step] = (previous * scale).cpu().numpy()
    return output


def estimate_variance(model, data, scales, features, cfg, device):
    """Compute the shrinkage-adjusted mean squared standardized pilot error."""
    origins = list(range(data.bounds["weight"], data.bounds["tune"], cfg["horizon"]))
    if not origins:
        raise ValueError("The pilot-error period contains no origins")
    squared = []
    for origin in origins:
        prediction = deterministic_mean_forecast(model, data, origin, scales, features, cfg, device)
        target = np.asarray(data.values[origin:origin+cfg["horizon"]], float).T
        squared.append(((target - prediction) / scales[:, None]) ** 2)
    errors = np.asarray(squared)
    raw = errors.mean(axis=(0, 2))
    midpoint = len(errors) // 2
    first, second = errors[:midpoint].mean(axis=(0, 2)), errors[midpoint:].mean(axis=(0, 2))
    positive = raw[raw > 0]
    if not len(positive) or not np.isfinite(raw).all():
        raise ValueError("Invalid pilot residual variances")
    center = float(np.median(positive))
    observations = errors.shape[0] * errors.shape[2]
    pseudo = float(cfg["variance"]["shrinkage_pseudocount"])
    shrink = pseudo / (pseudo + observations)
    shrunk = np.maximum((1 - shrink) * raw + shrink * center,
                        float(cfg["variance"]["floor_fraction"]) * center)
    reliability = float(spearmanr(np.log(first), np.log(second)).statistic)
    return {"origins": origins, "raw": raw, "shrunk": shrunk, "center": center,
            "first_half": first, "second_half": second, "split_half_spearman": reliability,
            "observations_per_series": observations, "shrinkage_fraction": shrink}


def evaluate_range(model, data, start, end, cutoff, cfg, device, scales, scores, features,
                   output=None, naive_lag=None):
    """Evaluate fixed model over rolling, nonoverlapping forecast origins."""
    horizon = cfg["horizon"]
    origins = list(range(start, end-horizon+1, horizon))
    if cfg.get("evaluation_origin_limit"):
        origins = origins[:cfg["evaluation_origin_limit"]]
    elif cfg.get("evaluation_origin_count") and len(origins) > cfg["evaluation_origin_count"]:
        positions = np.linspace(0, len(origins)-1, int(cfg["evaluation_origin_count"]), dtype=int)
        origins = [origins[index] for index in positions]
    histories = [np.asarray(data.values[data.start[i]:cutoff, i], float)
                 for i in range(data.values.shape[1])]
    evaluation_means = np.array([np.nanmean(history) for history in histories])
    rows = []
    for origin in origins:
        row_file = None if output is None else Path(output) / f"origin_{origin}.json"
        if row_file is not None and row_file.exists():
            rows.append(load_json(row_file))
            continue
        y = np.asarray(data.values[origin:origin+horizon], float).T
        if naive_lag is not None:
            if origin-naive_lag < 0:
                raise ValueError("Naive forecast precedes available history")
            prediction = np.asarray(data.values[origin-naive_lag:origin-naive_lag+horizon], float).T
            samples = None
        else:
            samples = predict(model, data, origin, scales, features, cfg["context"], horizon,
                              cfg["draws"], device, seed=cfg["seed"]+100000+origin,
                              series_batch=cfg.get("predict_batch", 32))
            prediction = np.median(samples, axis=0)
        row = evaluate(y, prediction, histories, scores, samples, season=168,
                       history_scales=evaluation_means)
        row.pop("FRP")
        row["origin"] = origin
        row["benchmark_week"] = origin < data.bounds["benchmark_end"]
        rows.append(row)
        if row_file is not None:
            arrays = {"target": y, "prediction": prediction, "scores_reference": scores,
                      "origin_time": data.times[origin]}
            if samples is not None and cfg.get("save_forecast_samples", True):
                arrays["samples"] = samples
            save_npz(Path(output) / f"origin_{origin}.npz", **arrays)
            save_json(row_file, row)
    if not rows:
        raise ValueError("No complete forecast origins in requested range")
    return rows


def run(config, method="economic_only", seed=None, device_name=None, epochs=None):
    """Train and evaluate one method using fixed exponents and stopping epoch."""
    cfg = dict(config)
    cfg["seed"] = int(seed if seed is not None else cfg.get("seed", 11))
    if method not in cfg["methods"]:
        raise ValueError(f"Unknown method: {method}")
    chosen = cfg["methods"][method]
    naive_lag = chosen.get("naive_lag")
    epoch = epochs if epochs is not None else chosen.get("epochs", {}).get(str(cfg["seed"]))
    if naive_lag is None and (epoch is None or int(epoch) <= 0):
        raise ValueError("No recorded epoch for this seed; pass a positive --epochs")
    selection = None
    if naive_lag is None:
        selection = {key: float(chosen[key]) for key in ("alpha", "beta", "gamma")}
        selection.update(l2=float(cfg["l2"]), best_epoch=int(epoch))
    device = torch.device(device_name or cfg.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")
    torch.set_num_threads(cfg.get("threads", 1))
    seed_everything(cfg["seed"])
    data = ElectricityData(cfg["data"])
    if not cfg.get("debug_only", False) and (data.manifest.get("preprocessing_version") != "deepar_yu_hourly_v1" or data.manifest.get("debug_only") or data.manifest.get("debug_series_limit") is not None):
        raise ValueError("Use complete, prepared Electricity data or mark an explicit debug run")
    root = Path(cfg["output"]) / f"{method}_seed_{cfg['seed']}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "summary.json").exists():
        raise FileExistsError(f"Run already exists: {root}; choose another output directory")
    run_config = {**cfg, "method": method, "device_used": str(device),
                  "fixed_epochs_used": None if selection is None else selection["best_epoch"]}
    if (root / "config.json").exists() and load_json(root / "config.json") != run_config:
        raise ValueError(f"Partial run configuration differs: {root}")
    save_json(root / "config.json", run_config)
    save_json(root / "environment.json", environment())

    if naive_lag is not None:
        cutoff = data.bounds["test"]
        scales, scores, features = training_stats(data, cutoff)
        rows = evaluate_range(None, data, cutoff, data.bounds["end"], cutoff, cfg, device,
                              scales, scores, features, root / "forecasts", int(naive_lag))
        metrics = aggregate([{k: v for k, v in row.items() if k not in ("origin", "benchmark_week")}
                             for row in rows])
        save_json(root / "summary.json", {"method": method, "seed": cfg["seed"],
            "debug_only": cfg.get("debug_only", False), "selection": None,
            "all": metrics, "per_origin": rows})
        print(f"Finished {root}", flush=True)
        return root

    def model_for(name):
        seed_everything(cfg["seed"])
        return DeepAR(data.values.shape[1], cfg["hidden"], cfg["layers"], cfg["embedding"],
                      cfg.get("dropout", 0.), name == "feature_only").to(device)

    variance = None
    if selection["gamma"] != 0:
        cutoff = data.bounds["weight"]
        pilot_scales, _, pilot_features = training_stats(data, cutoff)
        windows = Windows(data, cutoff, cfg["context"], cfg["horizon"], cfg.get("stride", 24))
        q = scale_sampler(windows.counts, pilot_scales)
        pilot = model_for("original")
        train(pilot, windows, q, np.ones(len(q)), pilot_scales, pilot_features,
              cfg, root / "pilot" / "training", device, fixed_epochs=cfg.get("pilot_epochs", 5))
        record = estimate_variance(pilot, data, pilot_scales, pilot_features, cfg, device)
        variance = np.asarray(record["shrunk"], float)
        save_json(root / "variance_estimate.json", record)
        del pilot

    cutoff = data.bounds["test"]
    scales, scores, features = training_stats(data, cutoff)
    windows = Windows(data, cutoff, cfg["context"], cfg["horizon"], cfg.get("stride", 24))
    q = scale_sampler(windows.counts, scales)
    risk = target_risk(method, windows.counts, scores, q, variance,
                       selection["alpha"], selection["beta"], selection["gamma"])
    model = model_for(method)
    train(model, windows, q, risk / q, scales, features, cfg, root / "final", device,
          fixed_epochs=selection["best_epoch"])
    save_json(root / "training_manifest.json", {"cutoff_exclusive": str(data.times[cutoff]),
        "series_ids": data.manifest["series_ids"], "counts": windows.counts, "scales": scales,
        "q": q, "risk": risk, "batch_multiplier": risk / q, "reference_scores": scores,
        "selected_exponents": {k: selection[k] for k in ("alpha", "beta", "gamma")},
        "selected_epoch": selection["best_epoch"]})
    rows = evaluate_range(model, data, cutoff, data.bounds["end"], cutoff, cfg, device,
                          scales, scores, features, root / "forecasts")
    metrics = aggregate([{k: v for k, v in row.items() if k not in ("origin", "benchmark_week")}
                         for row in rows])
    save_json(root / "summary.json", {"method": method, "seed": cfg["seed"],
        "debug_only": cfg.get("debug_only", False), "selection": selection,
        "all": metrics, "per_origin": rows})
    print(f"Finished {root}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/electricity.json")
    parser.add_argument("--method", default="economic_only")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", type=int, help="fixed epoch override for a new seed")
    args = parser.parse_args()
    run(load_json(args.config), args.method, args.seed, args.device, args.epochs)


if __name__ == "__main__":
    main()
