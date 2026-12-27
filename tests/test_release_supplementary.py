"""Small, data-free checks for the M5 supplementary experiment interfaces."""
import json

import numpy as np
import pytest

from src.release_supplementary_m5_misspecification import (
    _main_choices, _method_spec, lognormal_perturbation,
)
from src.release_supplementary_pooling import assigned_lengths


def test_misspecification_zero_and_positive_sigma():
    scores = np.array([1.0, 2.0, 4.0])
    noise = np.array([-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(lognormal_perturbation(scores, 0.0, noise), scores)
    np.testing.assert_allclose(
        lognormal_perturbation(scores, 0.5, noise), scores * np.exp(0.5 * noise)
    )
    with pytest.raises(ValueError):
        lognormal_perturbation(scores, -0.1, noise)


def test_pooling_history_assignment_is_balanced_and_repeatable():
    profiles = {"3": [20, 26, 32]}
    lengths = assigned_lengths(3, 20261112, 0, profiles)
    np.testing.assert_array_equal(lengths, assigned_lengths(3, 20261112, 0, profiles))
    assert sorted(lengths.tolist()) == profiles["3"]
    with pytest.raises(ValueError):
        assigned_lengths(3, 1, 0, {"3": [20, 20, 32]})


def test_main_choices_read_the_release_main_layout(tmp_path):
    directory = tmp_path / "panels" / "panel_000" / "adaptive_risk"
    directory.mkdir(parents=True)
    record = {"selection_per_origin": [{"origin": 133, "lag": 7, "l2": 0.01}]}
    (directory / "summary.json").write_text(json.dumps(record), encoding="utf-8")
    choices = _main_choices(tmp_path, 0, "adaptive_risk")
    assert choices[133]["lag"] == 7
    assert choices[133]["l2"] == 0.01
    spec = _method_spec("adaptive_risk", {
        "adaptive_parameters": {"alpha": 0.25, "beta": 1.0, "gamma": 1.0}
    })
    assert spec == {"model_method": "adaptive_risk", "alpha": 0.25,
                    "beta": 1.0, "gamma": 1.0}
