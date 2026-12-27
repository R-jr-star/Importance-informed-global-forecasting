"""Summarize the isolated local-versus-original-pooling supplement."""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from .common import load_json, save_json
from .data.m5_daily_price_tier import M5PriceTierDailyData


def exact_sign_flip(values):
    """Two-sided exact randomization p-value for a mean paired difference."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    observed = abs(values.mean())
    exceed = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        exceed += abs(np.mean(values * np.asarray(signs))) >= observed - 1e-15
    return exceed / (2 ** len(values))


def length_group(length):
    if length <= 26:
        return "Short (20-26)"
    if length <= 38:
        return "Medium (27-38)"
    return "Long (39-49)"


def extract_rows(root, data):
    """Convert raw forecast arrays into one row per panel/seed/series."""
    rows = []
    for path in sorted((root / "raw").glob("panel_*_seed_*.npz")):
        with np.load(path) as values:
            panel = int(values["panel"][0])
            seed = int(values["seed"][0])
            indices = values["indices"].astype(int)
            lengths = values["history_lengths"].astype(int)
            counts = values["training_window_counts"].astype(int)
            factor = values["theoretical_factor"].astype(float)
            targets = values["targets"].astype(float)
            scales = values["history_scales"].astype(float)
            local = values["prediction_local"].astype(float)
            pooled = values["prediction_original"].astype(float)
        # Arrays are [origin, series, horizon]; each origin uses its own
        # leakage-safe history scale, matching the SMSE definition.
        local_loss = np.mean(((targets-local)/scales[:, :, None])**2, axis=(0, 2))
        pooled_loss = np.mean(((targets-pooled)/scales[:, :, None])**2, axis=(0, 2))
        for position, index in enumerate(indices):
            metadata = data.metadata.iloc[index]
            denominator = local_loss[position]
            gain = ((denominator-pooled_loss[position])/denominator
                    if denominator > 0 else np.nan)
            rows.append({
                "panel": panel,
                "seed": seed,
                "series_position": position,
                "series_id": metadata.id,
                "store_id": metadata.store_id,
                "state_id": metadata.state_id,
                "cat_id": metadata.cat_id,
                "dept_id": metadata.dept_id,
                "price_tier": int(metadata.price_tier),
                "history_length": int(lengths[position]),
                "training_windows": int(counts[position]),
                "length_group": length_group(int(lengths[position])),
                "theoretical_factor": factor[position],
                "local_SMSE": local_loss[position],
                "pooled_SMSE": pooled_loss[position],
                "pooled_minus_local_SMSE": pooled_loss[position]-denominator,
                "pooling_gain": gain,
                "pooled_wins": int(pooled_loss[position] < denominator),
            })
    if not rows:
        raise FileNotFoundError(f"No raw supplementary results under {root}")
    return pd.DataFrame(rows)


def grouped_summary(frame, columns):
    """Produce transparent descriptive summaries without treating seeds as IID."""
    return (frame.groupby(columns, observed=True)
            .agg(series_assignment_rows=("series_id", "size"),
                 local_SMSE=("local_SMSE", "mean"),
                 pooled_SMSE=("pooled_SMSE", "mean"),
                 mean_pooling_gain=("pooling_gain", "mean"),
                 median_pooling_gain=("pooling_gain", "median"),
                 pooled_win_rate=("pooled_wins", "mean"))
            .reset_index())


def store_inference(frame):
    """Average repeated assignments first and infer only across ten stores."""
    store_overall = (frame.groupby("store_id")
                     .agg(local_SMSE=("local_SMSE", "mean"),
                          pooled_SMSE=("pooled_SMSE", "mean"))
                     .reset_index())
    store_overall["pooled_minus_local_SMSE"] = (
        store_overall.pooled_SMSE-store_overall.local_SMSE)

    grouped = (frame.groupby(["store_id", "length_group"], observed=True)
               .pooling_gain.mean().unstack())
    short_long = grouped["Short (20-26)"]-grouped["Long (39-49)"]
    tests = pd.DataFrame([
        {
            "comparison": "Original pooled AR minus Local AR SMSE",
            "effect_definition": "negative favors pooling",
            "mean_store_effect": store_overall.pooled_minus_local_SMSE.mean(),
            "stores": len(store_overall),
            "exact_sign_flip_p": exact_sign_flip(
                store_overall.pooled_minus_local_SMSE.to_numpy()),
        },
        {
            "comparison": "Short-history gain minus long-history gain",
            "effect_definition": "positive supports larger short-history benefit",
            "mean_store_effect": short_long.mean(),
            "stores": int(short_long.notna().sum()),
            "exact_sign_flip_p": exact_sign_flip(short_long.to_numpy()),
        },
    ])
    return store_overall, grouped.reset_index(), tests


def clustered_curve(frame, value):
    """Mean and t interval across store-level means for each exact length."""
    store = (frame.groupby(["store_id", "history_length"])[value]
             .mean().reset_index())
    rows = []
    for length, group in store.groupby("history_length"):
        values = group[value].to_numpy(float)
        mean = values.mean()
        half = (t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
                if len(values) > 1 else np.nan)
        rows.append({"history_length": length, "mean": mean,
                     "lower": mean-half, "upper": mean+half,
                     "stores": len(values)})
    return pd.DataFrame(rows).sort_values("history_length")


def plot_results(frame, output):
    local = clustered_curve(frame, "local_SMSE")
    pooled = clustered_curve(frame, "pooled_SMSE")
    gain = clustered_curve(frame, "pooling_gain")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for curve, label, color in ((local, "Local AR", "#757575"),
                                (pooled, "Original pooled AR", "#1565c0")):
        axes[0].plot(curve.history_length, curve["mean"], marker="o",
                     label=label, color=color)
        axes[0].fill_between(curve.history_length, curve.lower, curve.upper,
                             color=color, alpha=.15)
    axes[0].set(xlabel="Available history (days)", ylabel="Out-of-sample SMSE",
                title="Forecast error by controlled history length")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].plot(gain.history_length, gain["mean"], marker="o", color="#c62828")
    axes[1].fill_between(gain.history_length, gain.lower, gain.upper,
                         color="#c62828", alpha=.15)
    axes[1].set(xlabel="Available history (days)", ylabel="Pooling gain",
                title="Relative benefit of original pooling")
    fig.suptitle("M5 supplementary local-versus-global experiment\n"
                 "Bands are 95% t intervals across ten store-level means")
    fig.tight_layout()
    fig.savefig(output / "local_vs_pooled_by_history.png", dpi=180)
    plt.close(fig)


def report(config_path, result_root):
    config = load_json(config_path)
    root = Path(result_root)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    data = M5PriceTierDailyData(config["data"])
    frame = extract_rows(root, data)
    frame.to_csv(output / "series_assignment_results.csv", index=False)
    grouped_summary(frame, ["history_length"]).to_csv(
        output / "results_by_exact_length.csv", index=False)
    grouped_summary(frame, ["length_group"]).to_csv(
        output / "results_by_length_group.csv", index=False)
    grouped_summary(frame.assign(scope="Overall"), ["scope"]).to_csv(
        output / "overall_results.csv", index=False)
    panel_seed = grouped_summary(frame, ["panel", "seed"])
    panel_seed.to_csv(output / "panel_seed_results.csv", index=False)
    store, store_group, tests = store_inference(frame)
    store.to_csv(output / "store_results.csv", index=False)
    store_group.to_csv(output / "store_length_group_gains.csv", index=False)
    tests.to_csv(output / "store_level_tests.csv", index=False)

    rho, _ = spearmanr(frame.history_length, frame.pooling_gain)
    plot_results(frame, output)
    save_json(output / "report_manifest.json", {
        "interpretation": "empirical illustration; not a bound verification",
        "primary_metric": "out-of-sample SMSE",
        "rows": len(frame),
        "panels": int(frame.panel.nunique()),
        "stores": int(frame.store_id.nunique()),
        "assignment_seeds": sorted(frame.seed.unique().tolist()),
        "descriptive_spearman_history_vs_gain": float(rho),
        "inference": "five assignments averaged within ten stores",
        "tables": sorted(path.name for path in output.glob("*.csv")),
        "figure": "local_vs_pooled_by_history.png",
    })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    print(report(args.config, args.results))


if __name__ == "__main__":
    main()
