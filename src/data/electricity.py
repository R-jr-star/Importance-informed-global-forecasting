from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import load_json, save_json

URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
SPLITS = {"start": "2014-01-01", "weight": "2014-08-01", "tune": "2014-08-15",
          "test": "2014-09-01", "benchmark_end": "2014-09-08", "end": "2014-09-08"}
# Each period is left-closed and right-open: initial training, weight estimation,
# hyperparameter selection, and a seven-day benchmark test.


def download(directory):
    """Download on request, reuse existing files, and extract only the target text file."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "LD2011_2014.txt"
    if raw.exists():
        return raw
    archive = directory / "electricity.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        os.replace(part, archive)
    with zipfile.ZipFile(archive) as z:
        candidates = [x for x in z.namelist() if Path(x).name == raw.name
                      and not x.startswith("__MACOSX")]
        if len(candidates) != 1:
            raise ValueError("Unexpected UCI archive members")
        part = raw.with_suffix(".part")
        with z.open(candidates[0]) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target)
        os.replace(part, raw)
    return raw


def prepare(raw_file, output, limit_series=None, splits=None):
    """Read UCI data in chunks and aggregate hourly; limit_series is for debugging."""
    raw_file, output = Path(raw_file), Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Prepared data already exist: {output}")
    splits = SPLITS if splits is None else splits
    # Old labels are interval endpoints: (t-15min,t]. Select and label hourly bins [h,h+1h).
    start, end = pd.Timestamp(splits["start"]), pd.Timestamp(splits["end"])
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    header = pd.read_csv(raw_file, sep=";", nrows=0).columns
    names = list(header[1:]) if limit_series is None else list(header[1:limit_series+1])
    total = np.zeros((len(hours), len(names)), np.float64)
    count = np.zeros_like(total, dtype=np.int16)
    quarter_rows = 0
    for chunk in pd.read_csv(raw_file, sep=";", decimal=",", usecols=[header[0]]+names,
                             chunksize=4096):
        timestamps = pd.to_datetime(chunk.iloc[:, 0]) - pd.Timedelta(minutes=15)
        # Yu et al. (2016) aggregate each block of four 15-minute readings by
        # summation. Shifting endpoint labels first makes 00:15 through 01:00
        # belong to the hour labelled 00:00.
        keep = (timestamps >= start) & (timestamps < end)
        if not keep.any():
            continue
        ts = timestamps[keep]
        positions = ((ts-start)/pd.Timedelta(hours=1)).astype(int).to_numpy()
        values = chunk.loc[keep, names].to_numpy(float)
        if (values[np.isfinite(values)] < 0).any():
            raise ValueError("Negative electricity measurements")
        valid = np.isfinite(values)
        np.add.at(total, positions, np.where(valid, values, 0.))
        np.add.at(count, positions, valid.astype(np.int16))
        quarter_rows += len(values)
    total[count != 4] = np.nan
    # Require four valid quarter-hour readings; retain missing values and true zero loads.
    if not quarter_rows:
        raise ValueError("No measurements in the requested dates")
    tune_cutoff = int((pd.Timestamp(splits["weight"])-start)/pd.Timedelta(hours=1))
    eligible = np.isfinite(np.nanmean(total[:tune_cutoff], axis=0)) & (np.nanmean(total[:tune_cutoff], axis=0)>0)
    if not eligible.any():
        raise ValueError("No positive-mean training series")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "values.npy", total[:, eligible].astype(np.float32))
    np.save(output / "times.npy", hours.to_numpy(dtype="datetime64[ns]"))
    save_json(output / "manifest.json", {
        "source": str(raw_file.resolve()), "splits": splits,
        "unit": "sum of four 15-minute kW readings",
        "aggregation": "sum four 15-min endpoint readings per left-labelled hour",
        "preprocessing_version": "deepar_yu_hourly_v1",
        "quarter_rows": quarter_rows, "series_ids": np.array(names)[eligible].tolist(),
        "excluded_zero_mean_series": np.array(names)[~eligible].tolist(),
        "missing_hour_cells": int(np.isnan(total[:, eligible]).sum()),
        "shape": list(total[:, eligible].shape), "debug_series_limit": limit_series,
    })
    return output


def _standardize(values, mean, std):
    """Standardize a known covariate while guarding against zero variance."""
    return (np.asarray(values, dtype=np.float32)-mean)/np.maximum(
        np.asarray(std, dtype=np.float32), 1e-12)


class ElectricityData:
    """Memory-map [time, series] data and convert date boundaries to indices."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.values = np.load(self.directory / "values.npy", mmap_mode="r")
        self.times = np.load(self.directory / "times.npy")
        self.manifest = load_json(self.directory / "manifest.json")
        self.bounds = {key: int(np.searchsorted(self.times, np.datetime64(value)))
                       for key, value in self.manifest["splits"].items()}
        time = pd.DatetimeIndex(self.times)
        self.hour = time.hour.to_numpy(dtype=np.float32)
        self.weekday = time.dayofweek.to_numpy(dtype=np.float32)
        finite_positive = np.isfinite(self.values) & (self.values > 0)
        if not finite_positive.any(axis=0).all():
            raise ValueError("Every retained series needs a positive observation")
        self.start = finite_positive.argmax(axis=0).astype(np.int64)
        cutoff = self.bounds["test"]
        self.calendar_mean = np.array([self.hour[:cutoff].mean(),
                                       self.weekday[:cutoff].mean()], np.float32)
        self.calendar_std = np.array([self.hour[:cutoff].std(),
                                      self.weekday[:cutoff].std()], np.float32)
        available = cutoff-self.start
        age_count = available.sum(dtype=np.float64)
        age_sum = np.sum(available*(available-1)/2, dtype=np.float64)
        age_square_sum = np.sum(
            available*(available-1)*(2*available-1)/6, dtype=np.float64)
        self.age_mean = np.float32(age_sum/age_count)
        self.age_std = np.float32(np.sqrt(age_square_sum/age_count-self.age_mean**2))

    def covariates(self, positions, ids):
        """Return standardized age, hour-of-day, and day-of-week features.

        All valid pre-test age values share one mean and standard deviation;
        calendar statistics use the common pre-test period. These deterministic
        transformations use no target after the test boundary.
        """
        positions, ids = np.broadcast_arrays(np.asarray(positions), np.asarray(ids))
        age = positions-self.start[ids]
        return np.stack([
            _standardize(age, self.age_mean, self.age_std),
            _standardize(self.hour[positions], self.calendar_mean[0], self.calendar_std[0]),
            _standardize(self.weekday[positions], self.calendar_mean[1], self.calendar_std[1]),
        ], axis=-1).astype(np.float32)


def synthetic(output, series=4, seed=123):
    """Explicitly debug-only data for testing on a laptop without downloading 249 MB."""
    # Synthetic data test the workflow only; they are not the Electricity experiment.
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    times = pd.date_range("2014-01-01", periods=24*28, freq="h")
    scale = np.arange(1, series+1)*2.
    values = (2+np.sin(np.arange(len(times))*2*np.pi/24))[:, None]*scale
    values += rng.normal(0, .15, values.shape)
    values[20:24, 0] = 0.  # Real zero observations must survive the loss and metrics.
    np.save(output / "values.npy", values.astype(np.float32))
    np.save(output / "times.npy", times.to_numpy())
    dates = {"start": "2014-01-01", "weight": "2014-01-15", "tune": "2014-01-18",
             "test": "2014-01-22", "benchmark_end": "2014-01-24", "end": "2014-01-29"}
    save_json(output / "manifest.json", {"splits": dates, "debug_only": True,
        "preprocessing_version": "deepar_yu_hourly_v1",
        "aggregation": "synthetic hourly data",
                                         "series_ids": [f"synthetic_{i}" for i in range(series)],
                                         "unit": "synthetic", "shape": list(values.shape)})
