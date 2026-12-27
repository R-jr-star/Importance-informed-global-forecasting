"""M5 daily department-store data: each store's seven departments form a panel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..common import load_json, save_json
from ..weights import MARGINS, MARGIN_SOURCE

SCHEMA = "m5-department-daily-v1"
HORIZON = 7
ORIGIN_STRIDE = 7
VALIDATION_ORIGINS = 12
TEST_ORIGINS = 26
MAX_HISTORY = 49
SOURCE_DAYS = 315
IMPORTANCE_LOOKBACK = 28


def rolling_origins(days, horizon=HORIZON, stride=ORIGIN_STRIDE):
    """Construct nonoverlapping seven-day windows, with validation before test."""
    if horizon != stride:
        raise ValueError("Daily department protocol requires stride == horizon")
    last_test = days-horizon
    test = list(range(last_test-stride*(TEST_ORIGINS-1), last_test+1, stride))
    last_validation = test[0]-horizon
    validation = list(range(last_validation-stride*(VALIDATION_ORIGINS-1),
                            last_validation+1, stride))
    if validation[0] < MAX_HISTORY:
        required = MAX_HISTORY+(VALIDATION_ORIGINS+TEST_ORIGINS)*horizon
        raise ValueError(f"Need at least {required} daily observations")
    return validation, test


def _department_metadata(sales):
    """Fix store and M5 department ordering independently of CSV row order."""
    meta = sales[["store_id", "state_id", "dept_id", "cat_id"]].drop_duplicates()
    if meta.groupby(["store_id", "dept_id"]).size().max() != 1:
        raise ValueError("A store-department must map to exactly one state/category")
    return meta.sort_values(["store_id", "cat_id", "dept_id"]).reset_index(drop=True)


def prepare(raw_dir, output, seed=20261112):
    """Aggregate the last 315 days; use pre-origin prices for importance scores."""
    raw_dir, output = Path(raw_dir), Path(output)
    if (output/"manifest.json").exists():
        raise FileExistsError(f"Prepared data already exist: {output}")
    header = pd.read_csv(raw_dir/"sales_train_validation.csv", nrows=0).columns
    all_days = [c for c in header if c.startswith("d_")]
    if len(all_days) < SOURCE_DAYS:
        raise ValueError(f"Need at least {SOURCE_DAYS} M5 sales days")
    days = all_days[-SOURCE_DAYS:]
    validation, test = rolling_origins(len(days))
    info = ["item_id", "cat_id", "dept_id", "store_id", "state_id"]
    sales = pd.read_csv(raw_dir/"sales_train_validation.csv", usecols=info+days,
                        dtype={c: np.float32 for c in days})
    item_sales = sales[days].to_numpy(np.float32)
    if not np.isfinite(item_sales).all() or (item_sales < 0).any():
        raise ValueError("M5 sales must be complete, finite and nonnegative")

    metadata = _department_metadata(sales)
    metadata["id"] = metadata.dept_id+"_"+metadata.store_id
    key_to_col = {(r.store_id, r.dept_id): i for i, r in metadata.iterrows()}
    codes = np.array([key_to_col[(s, d)] for s, d in zip(sales.store_id, sales.dept_id)])
    values = np.zeros((len(metadata), len(days)), dtype=np.float64)
    np.add.at(values, codes, item_sales)

    calendar_all = pd.read_csv(raw_dir/"calendar.csv")
    calendar = calendar_all.set_index("d").loc[days].reset_index()
    calendar["date"] = pd.to_datetime(calendar.date)
    if not (calendar.date.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Selected M5 dates must be consecutive")
    weekday = calendar.date.dt.dayofweek.to_numpy()
    weekday_dummy = np.eye(7, dtype=float)[weekday, :6]  # Sunday is reference.
    event = (calendar.event_name_1.notna() | calendar.event_name_2.notna()).to_numpy(float)
    cov = np.column_stack([weekday_dummy, event])

    # Read only price weeks in the selected period; align rows by item and store
    # to avoid expanding the full price table to daily frequency.
    weeks = calendar.wm_yr_wk.astype(int).to_numpy()
    unique_weeks = np.unique(weeks)
    week_to_col = {w: j for j, w in enumerate(unique_weeks)}
    item_key_to_row = {(s, i): j for j, (s, i) in
                       enumerate(zip(sales.store_id, sales.item_id))}
    price_matrix = np.full((len(sales), len(unique_weeks)), np.nan, dtype=np.float32)
    for chunk in pd.read_csv(raw_dir/"sell_prices.csv", chunksize=250000):
        part = chunk[chunk.wm_yr_wk.isin(unique_weeks)]
        if part.empty:
            continue
        rows = np.array([item_key_to_row.get((s, i), -1)
                         for s, i in zip(part.store_id, part.item_id)])
        keep = rows >= 0
        cols = part.loc[keep, "wm_yr_wk"].astype(int).map(week_to_col).to_numpy()
        price_matrix[rows[keep], cols] = part.loc[keep, "sell_price"].to_numpy(np.float32)

    margins = sales.cat_id.map(MARGINS).to_numpy(float)
    if not np.isfinite(margins).all():
        raise ValueError("Every M5 item needs a prespecified category margin")
    gross_profit = np.zeros_like(values)
    for t, week in enumerate(weeks):
        price = price_matrix[:, week_to_col[int(week)]]
        positive = item_sales[:, t] > 0
        if np.isnan(price[positive]).any() or (price[positive] <= 0).any():
            raise ValueError(f"Missing/invalid price for positive sales on {days[t]}")
        contribution = item_sales[:, t]*np.nan_to_num(price)*margins
        np.add.at(gross_profit[:, t], codes, contribution)

    rng = np.random.default_rng(seed)
    panels = []
    for panel_id, store in enumerate(sorted(metadata.store_id.unique())):
        indices = metadata.index[metadata.store_id == store].tolist()
        if len(indices) != 7:
            raise ValueError(f"Expected seven M5 departments for {store}, got {len(indices)}")
        panels.append({"panel": panel_id, "store_id": store, "indices": indices,
                       "history_lengths": rng.integers(30, 50, size=7).tolist()})

    output.mkdir(parents=True, exist_ok=True)
    np.save(output/"values.npy", values.T)
    np.save(output/"gross_profit.npy", gross_profit.T)
    np.save(output/"calendar_features.npy", cov)
    calendar.assign(date=calendar.date.dt.strftime("%Y-%m-%d"),
                    event=event.astype(int)).to_csv(output/"calendar.csv", index=False)
    metadata.to_csv(output/"series.csv", index=False)
    save_json(output/"manifest.json", {
        "schema": SCHEMA, "frequency": "daily", "seed": seed,
        "source": str(raw_dir.resolve()), "series": len(metadata), "days": days,
        "dates": calendar.date.dt.strftime("%Y-%m-%d").tolist(), "panels": panels,
        "validation_origins": validation, "test_origins": test,
        "horizon": HORIZON, "origin_stride": ORIGIN_STRIDE, "season": 7,
        "max_history": MAX_HISTORY, "importance_lookback": IMPORTANCE_LOOKBACK,
        "importance_definition": "historical sales-weighted average unit gross profit",
        "covariates": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                       "Saturday", "event"],
        "margins": MARGINS, "margin_source": MARGIN_SOURCE,
        "validation_targets_end_exclusive": validation[-1]+HORIZON,
        "test_targets_start": test[0],
    })
    return output


class M5DepartmentDailyData:
    """Daily department data interface shared with the pooled AR runner."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = load_json(self.directory/"manifest.json")
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError("M5 daily departments require m5-department-daily-v1 data")
        self.values = np.load(self.directory/"values.npy", mmap_mode="r")
        self.gross_profit = np.load(self.directory/"gross_profit.npy", mmap_mode="r")
        self.cov = np.load(self.directory/"calendar_features.npy", mmap_mode="r")
        self.calendar = pd.read_csv(self.directory/"calendar.csv")
        self.metadata = pd.read_csv(self.directory/"series.csv")

    def scores(self, indices, origin, lookbacks=None):
        """Return gross profit per unit over up to 28 pre-origin days.

        The score estimates the per-unit economic consequence without weighting
        the sales volume a second time.
        """
        maximum = int(self.manifest["importance_lookback"])
        if lookbacks is None:
            lookbacks = np.full(len(indices), maximum, dtype=int)
        lookbacks = np.minimum(np.asarray(lookbacks, dtype=int), maximum)
        if lookbacks.shape != (len(indices),) or (lookbacks <= 0).any():
            raise ValueError("Importance needs one positive lookback per series")
        units, profit = [], []
        for idx, lookback in zip(indices, lookbacks):
            start = origin-int(lookback)
            units.append(np.asarray(self.values[start:origin, idx], float).sum())
            profit.append(np.asarray(self.gross_profit[start:origin, idx], float).sum())
        units, profit = np.asarray(units), np.asarray(profit)
        if (units <= 0).any() or not np.isfinite(profit).all():
            raise ValueError(f"Cannot estimate historical unit gross profit at origin {origin}")
        scores = profit/units
        if (scores <= 0).any() or not np.isfinite(scores).all():
            raise ValueError(f"Invalid department importance at origin {origin}")
        return scores

    def histories(self, panel, origin):
        """Use each department's prespecified 30--49 most recent days."""
        return [np.array(self.values[origin-length:origin, idx], dtype=float)
                for idx, length in zip(panel["indices"], panel["history_lengths"])]
