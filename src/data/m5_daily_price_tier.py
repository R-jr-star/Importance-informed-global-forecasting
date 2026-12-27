"""M5 daily panels: store-category panels with department-price-tier series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..common import load_json, save_json
from ..weights import MARGINS, MARGIN_SOURCE
from .m5_daily_department import (
    HORIZON, IMPORTANCE_LOOKBACK, MAX_HISTORY, ORIGIN_STRIDE, SOURCE_DAYS,
    rolling_origins,
)

SCHEMA = "m5-price-tier-daily-v1"
PRICE_TIERS = 3


def _price_tiers(sales: pd.DataFrame, prices: np.ndarray) -> np.ndarray:
    """Assign equal-count price thirds within each store-department universe."""
    tiers = np.full(len(sales), -1, dtype=int)
    frame = sales[["store_id", "dept_id", "item_id"]].copy()
    frame["row"] = np.arange(len(frame))
    frame["price"] = prices
    for _, group in frame[np.isfinite(frame.price)].groupby(["store_id", "dept_id"]):
        # Item ID breaks price ties deterministically; rank/qcut keeps tier
        # sizes balanced even when many products share a catalogue price.
        ordered = group.sort_values(["price", "item_id"], kind="mergesort")
        labels = pd.qcut(np.arange(len(ordered)), PRICE_TIERS,
                         labels=np.arange(1, PRICE_TIERS + 1)).astype(int)
        tiers[ordered.row.to_numpy()] = np.asarray(labels, int)
    return tiers


def prepare(raw_dir, output, seed=20261112):
    """Aggregate items after freezing price tiers before the first test target."""
    raw_dir, output = Path(raw_dir), Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Prepared data already exist: {output}")
    header = pd.read_csv(raw_dir / "sales_train_validation.csv", nrows=0).columns
    all_days = [column for column in header if column.startswith("d_")]
    if len(all_days) < SOURCE_DAYS:
        raise ValueError(f"Need at least {SOURCE_DAYS} M5 sales days")
    days = all_days[-SOURCE_DAYS:]
    validation, test = rolling_origins(len(days))
    info = ["item_id", "cat_id", "dept_id", "store_id", "state_id"]
    sales = pd.read_csv(raw_dir / "sales_train_validation.csv", usecols=info + days,
                        dtype={column: np.float32 for column in days})
    item_sales = sales[days].to_numpy(np.float32)
    if not np.isfinite(item_sales).all() or (item_sales < 0).any():
        raise ValueError("M5 sales must be complete, finite and nonnegative")

    calendar_all = pd.read_csv(raw_dir / "calendar.csv")
    calendar = calendar_all.set_index("d").loc[days].reset_index()
    calendar["date"] = pd.to_datetime(calendar.date)
    weeks = calendar.wm_yr_wk.astype(int).to_numpy()
    unique_weeks = np.unique(weeks)
    week_to_col = {week: column for column, week in enumerate(unique_weeks)}
    item_key_to_row = {(store, item): row for row, (store, item) in
                       enumerate(zip(sales.store_id, sales.item_id))}
    price_matrix = np.full((len(sales), len(unique_weeks)), np.nan, dtype=np.float32)
    for chunk in pd.read_csv(raw_dir / "sell_prices.csv", chunksize=250000):
        part = chunk[chunk.wm_yr_wk.isin(unique_weeks)]
        if part.empty:
            continue
        rows = np.array([item_key_to_row.get((store, item), -1)
                         for store, item in zip(part.store_id, part.item_id)])
        keep = rows >= 0
        columns = part.loc[keep, "wm_yr_wk"].astype(int).map(week_to_col).to_numpy()
        price_matrix[rows[keep], columns] = part.loc[keep, "sell_price"].to_numpy(np.float32)

    # Tier membership uses prices available before the first test origin only.
    development_weeks = np.unique(weeks[:test[0]])
    development_columns = [week_to_col[int(week)] for week in development_weeks]
    with np.errstate(all="ignore"):
        development_price = np.nanmedian(price_matrix[:, development_columns], axis=1)
    tiers = _price_tiers(sales, development_price)
    eligible = tiers > 0
    excluded = int((~eligible).sum())
    sales = sales.loc[eligible].reset_index(drop=True)
    item_sales = item_sales[eligible]
    price_matrix = price_matrix[eligible]
    tiers = tiers[eligible]

    metadata = sales[["store_id", "state_id", "cat_id", "dept_id"]].copy()
    metadata["price_tier"] = tiers
    metadata = metadata.drop_duplicates().sort_values(
        ["store_id", "cat_id", "dept_id", "price_tier"]
    ).reset_index(drop=True)
    metadata["id"] = (metadata.dept_id + "_P" + metadata.price_tier.astype(str)
                      + "_" + metadata.store_id)
    key_to_col = {(row.store_id, row.dept_id, int(row.price_tier)): column
                  for column, row in metadata.iterrows()}
    codes = np.array([key_to_col[(store, dept, int(tier))]
                      for store, dept, tier in zip(sales.store_id, sales.dept_id, tiers)])
    values = np.zeros((len(metadata), len(days)), dtype=np.float64)
    np.add.at(values, codes, item_sales)

    margins = sales.cat_id.map(MARGINS).to_numpy(float)
    gross_profit = np.zeros_like(values)
    for time, week in enumerate(weeks):
        price = price_matrix[:, week_to_col[int(week)]]
        positive = item_sales[:, time] > 0
        if np.isnan(price[positive]).any() or (price[positive] <= 0).any():
            raise ValueError(f"Missing/invalid price for positive sales on {days[time]}")
        contribution = item_sales[:, time] * np.nan_to_num(price) * margins
        np.add.at(gross_profit[:, time], codes, contribution)

    weekday = calendar.date.dt.dayofweek.to_numpy()
    weekday_dummy = np.eye(7, dtype=float)[weekday, :6]
    event = (calendar.event_name_1.notna() | calendar.event_name_2.notna()).to_numpy(float)
    covariates = np.column_stack([weekday_dummy, event])

    panels = []
    panel_id = 0
    rng = np.random.default_rng(seed)
    for store in sorted(metadata.store_id.unique()):
        for category in ("FOODS", "HOBBIES", "HOUSEHOLD"):
            indices = metadata.index[(metadata.store_id == store)
                                     & (metadata.cat_id == category)].tolist()
            expected = 9 if category == "FOODS" else 6
            if len(indices) != expected:
                raise ValueError(f"Expected {expected} series for {store}/{category}, got {len(indices)}")
            base = np.rint(np.linspace(20, 49, expected)).astype(int)
            panels.append({
                "panel": panel_id, "store_id": store, "cat_id": category,
                "indices": indices, "history_lengths": rng.permutation(base).tolist(),
            })
            panel_id += 1

    item_counts = np.bincount(codes, minlength=len(metadata))
    metadata["item_count"] = item_counts
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "values.npy", values.T)
    np.save(output / "gross_profit.npy", gross_profit.T)
    np.save(output / "calendar_features.npy", covariates)
    calendar.assign(date=calendar.date.dt.strftime("%Y-%m-%d"),
                    event=event.astype(int)).to_csv(output / "calendar.csv", index=False)
    metadata.to_csv(output / "series.csv", index=False)
    save_json(output / "manifest.json", {
        "schema": SCHEMA, "frequency": "daily", "seed": seed,
        "source": str(raw_dir.resolve()), "series": len(metadata), "days": days,
        "dates": calendar.date.dt.strftime("%Y-%m-%d").tolist(), "panels": panels,
        "validation_origins": validation, "test_origins": test,
        "horizon": HORIZON, "origin_stride": ORIGIN_STRIDE, "season": 7,
        "max_history": MAX_HISTORY, "importance_lookback": IMPORTANCE_LOOKBACK,
        "importance_definition": "historical sales-weighted average unit gross profit",
        "panel_definition": "store x category",
        "series_definition": "department x pretest within-store-department price tercile",
        "price_tier_development_end_exclusive": int(test[0]),
        "price_tiers": PRICE_TIERS, "excluded_items_without_pretest_price": excluded,
        "item_count_min": int(item_counts.min()), "item_count_max": int(item_counts.max()),
        "covariates": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                       "Saturday", "event"],
        "margins": MARGINS, "margin_source": MARGIN_SOURCE,
    })
    return output


class M5PriceTierDailyData:
    """Data interface shared with the strict limited-history runner."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = load_json(self.directory / "manifest.json")
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError("M5 price-tier daily data require the matching schema")
        self.values = np.load(self.directory / "values.npy", mmap_mode="r")
        self.gross_profit = np.load(self.directory / "gross_profit.npy", mmap_mode="r")
        self.cov = np.load(self.directory / "calendar_features.npy", mmap_mode="r")
        self.calendar = pd.read_csv(self.directory / "calendar.csv")
        self.metadata = pd.read_csv(self.directory / "series.csv")

    def scores(self, indices, origin, lookbacks=None):
        maximum = int(self.manifest["importance_lookback"])
        if lookbacks is None:
            lookbacks = np.full(len(indices), maximum, dtype=int)
        lookbacks = np.minimum(np.asarray(lookbacks, dtype=int), maximum)
        if lookbacks.shape != (len(indices),) or (lookbacks <= 0).any():
            raise ValueError("Importance needs one positive lookback per series")
        units, profit = [], []
        for index, lookback in zip(indices, lookbacks):
            start = origin - int(lookback)
            units.append(np.asarray(self.values[start:origin, index], float).sum())
            profit.append(np.asarray(self.gross_profit[start:origin, index], float).sum())
        units, profit = np.asarray(units), np.asarray(profit)
        if (units <= 0).any() or not np.isfinite(profit).all():
            raise ValueError(f"Cannot estimate price-tier importance at origin {origin}")
        scores = profit / units
        if (scores <= 0).any() or not np.isfinite(scores).all():
            raise ValueError(f"Invalid price-tier importance at origin {origin}")
        return scores

    def histories(self, panel, origin):
        return [np.array(self.values[origin-length:origin, index], dtype=float)
                for index, length in zip(panel["indices"], panel["history_lengths"])]
