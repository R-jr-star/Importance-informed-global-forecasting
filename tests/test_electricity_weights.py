"""Test zero exponents independently of the optional PyTorch runtime."""
import itertools

import numpy as np
import pytest

from src.electricity_weights import target_risk


@pytest.mark.parametrize("alpha,beta,gamma", list(itertools.product((0.0, 0.5), repeat=3)))
def test_adaptive_accepts_zero_and_nonzero_exponents(alpha, beta, gamma):
    scores = np.array([1.0, 4.0, 9.0])
    counts = np.array([2.0, 4.0, 6.0])
    variance = np.array([1.0, 2.0, 8.0])
    q = np.array([0.1, 0.3, 0.6])
    score = scores ** alpha * counts ** beta * (np.median(variance) / variance) ** gamma
    expected = score / score.sum()
    risk = target_risk("adaptive", counts, scores, q, variance, alpha, beta, gamma)
    np.testing.assert_allclose(risk, expected)
    np.testing.assert_allclose(q * (risk / q), expected)


def test_adaptive_with_zero_gamma_does_not_need_pilot():
    risk = target_risk("adaptive", [2, 4, 6], [1, 4, 9],
                       [0.1, 0.3, 0.6], None, 0.5, 0.0, 0.0)
    np.testing.assert_allclose(risk, np.array([1.0, 2.0, 3.0]) / 6)


def test_all_zero_exponents_produce_equal_series_weights():
    risk = target_risk("adaptive", [2, 4, 6], [1, 4, 9],
                       [0.1, 0.3, 0.6], None, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(risk, np.full(3, 1 / 3))


def test_zero_economic_exponent_disables_economic_factor_even_at_zero_score():
    risk = target_risk("adaptive", [2, 4], [0, 9], [0.2, 0.8],
                       None, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(risk, [0.5, 0.5])


def test_nonzero_gamma_requires_pilot():
    with pytest.raises(ValueError, match="requires pilot"):
        target_risk("adaptive", [2, 4], [1, 9], [0.2, 0.8],
                    None, 0.5, 0.0, 0.5)
