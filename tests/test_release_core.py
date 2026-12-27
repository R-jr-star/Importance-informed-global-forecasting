import numpy as np
import pytest

from src.metrics import evaluate
from src.weights import normalize, scale_sampler


def test_weight_normalization_and_invalid_total():
    np.testing.assert_allclose(normalize([1.0, 3.0]), [0.25, 0.75])
    with pytest.raises(ValueError):
        normalize([0.0, 0.0])


def test_sampler_normalization():
    q = scale_sampler(np.array([2, 4]), np.array([1.0, 2.0]))
    np.testing.assert_allclose(q, [0.2, 0.8])


def test_point_and_unweighted_interval_metrics():
    target = np.array([[1.0, 2.0], [4.0, 4.0]])
    prediction = np.array([[0.0, 2.0], [2.0, 4.0]])
    histories = [np.full(8, 2.0), np.full(8, 4.0)]
    samples = np.stack([target - 1.0, target + 1.0])
    result = evaluate(target, prediction, histories, [1.0, 3.0], samples=samples)
    assert result["SWMSE"] == pytest.approx(0.125)
    assert result["WMAE"] == pytest.approx(0.875)
    assert result["coverage_0.8"] == pytest.approx(1.0)
    assert result["width_0.8"] == pytest.approx(1.6)
