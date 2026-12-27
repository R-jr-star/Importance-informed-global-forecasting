"""Synthetic end-to-end check for the released M5 workflow."""
from pathlib import Path

import numpy as np
import pytest

from src.common import load_json
from src import release_m5


class FakeM5:
    def __init__(self, _directory):
        rng = np.random.default_rng(24)
        self.values = 8 + rng.gamma(3, 1, (80, 3))
        self.cov = np.eye(7)[np.arange(80) % 7, :6]
        self.manifest = {
            "season": 7,
            "test_origins": [45],
            "panels": [{"panel": 0, "store_id": "STORE", "cat_id": "CAT",
                        "indices": [0, 1, 2], "history_lengths": [20, 24, 27]}],
        }

    def histories(self, panel, origin):
        return [self.values[origin-length:origin, idx].copy()
                for idx, length in zip(panel["indices"], panel["history_lengths"])]

    def scores(self, indices, origin, lookbacks=None):
        return np.asarray([1.0 + idx for idx in indices])


def test_release_main_methods_on_synthetic_data(tmp_path, monkeypatch):
    config = load_json(Path(__file__).resolve().parents[1] / "configs" / "m5.json")
    config.pop("history_length_design")
    monkeypatch.setattr(release_m5, "M5PriceTierDailyData", FakeM5)
    release_m5.run(config, tmp_path, panel_limit=1, origin_limit=1)
    for label in config["methods"]:
        path = tmp_path / "panels" / "panel_000" / label
        summary = load_json(path / "summary.json")
        assert np.isfinite(summary["metrics"]["SWMSE"])
        assert (path / "origin_45.npz").exists()
        if label != "seasonal_naive":
            assert summary["selection_per_origin"][0]["origin"] == 45
            assert "lag" in summary["selection_per_origin"][0]
            assert "l2" in summary["selection_per_origin"][0]
    assert (tmp_path / "overall_metrics.csv").exists()


def test_main_run_rejects_existing_output_without_overwriting(tmp_path, monkeypatch):
    config = load_json(Path(__file__).resolve().parents[1] / "configs" / "m5.json")
    config.pop("history_length_design")
    monkeypatch.setattr(release_m5, "M5PriceTierDailyData", FakeM5)
    output = tmp_path / "m5"
    release_m5.run(config, output, methods=["adaptive_risk"])
    summary_path = output / "overall_metrics.csv"
    original = summary_path.read_bytes()
    with pytest.raises(FileExistsError, match="not empty"):
        release_m5.run(config, output, methods=["original"])
    assert summary_path.read_bytes() == original
