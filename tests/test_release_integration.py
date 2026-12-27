"""Integration of the clean M5 run with its misspecification supplement."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import load_json
from src import release_m5, release_supplementary_m5_misspecification as supplement
from test_release_m5 import FakeM5


class SupplementFakeM5(FakeM5):
    def __init__(self, directory):
        super().__init__(directory)
        self.manifest["schema"] = "synthetic-test"
        self.metadata = pd.DataFrame({"id": ["a", "b", "c"]})
        self.calendar = pd.DataFrame({"date": pd.date_range("2015-01-01", periods=80)})


def test_clean_run_then_weight_sensitivity(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    main_cfg = load_json(root / "configs" / "m5.json")
    main_cfg.pop("history_length_design")
    monkeypatch.setattr(release_m5, "M5PriceTierDailyData", SupplementFakeM5)
    main_output = tmp_path / "main"
    release_m5.run(main_cfg, main_output, methods=["original", "adaptive_risk"])

    cfg = load_json(root / "configs" / "supplementary_m5_misspecification.json")
    cfg.pop("history_length_design")
    cfg.update(main_result_root=str(main_output), output=str(tmp_path / "sensitivity"),
               sigmas=[0.0, 0.1], seeds=[12, 13])
    monkeypatch.setattr(supplement, "M5PriceTierDailyData", SupplementFakeM5)
    result = supplement.run(cfg)
    table = pd.read_csv(result / "raw_results.csv")
    assert len(table) == 3
    zero = table.loc[table.sigma == 0.0].iloc[0]
    assert zero.SWMSE == zero.SWMSE_oracle
    assert zero.WMAE == zero.WMAE_oracle
    assert np.isfinite(table[["SWMSE", "sRMSE_w", "WMAE"]]).all().all()

    data = SupplementFakeM5(None)
    panel = data.manifest["panels"][0]
    origin = data.manifest["test_origins"][0]
    choice = supplement._main_choices(main_output, 0, "adaptive_risk")[origin]
    spec = supplement._method_spec("adaptive_risk", cfg)
    scores = data.scores(panel["indices"], origin, lookbacks=panel["history_lengths"])
    noise = np.random.default_rng(12).standard_normal(len(scores))
    perturbed = supplement.lognormal_perturbation(scores, 0.1, noise)
    clean_diag = supplement._forecast(data, panel, origin, scores, choice, spec, cfg)[4]
    perturbed_diag = supplement._forecast(data, panel, origin, perturbed, choice, spec, cfg)[4]
    clean = np.asarray(clean_diag["coefficients_standardized_design"])
    shifted = np.asarray(perturbed_diag["coefficients_standardized_design"])
    expected = np.linalg.norm(shifted - clean) / max(np.linalg.norm(clean), 1e-12)
    observed = table.loc[(table.sigma == 0.1) & (table.seed == 12),
                         "coefficient_relative_shift"].iloc[0]
    np.testing.assert_allclose(observed, expected)
