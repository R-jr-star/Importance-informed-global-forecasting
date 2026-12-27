import numpy as np
import pytest

try:
    import torch  # noqa: F401
except (ImportError, OSError) as exc:
    pytest.skip(f"PyTorch is unavailable: {exc}", allow_module_level=True)

from src.common import load_json
from src.data.electricity import synthetic
from src.release_electricity import run, target_risk


def test_target_risk_corrects_sampling():
    q = np.array([0.1, 0.3, 0.6])
    scores = np.array([1.0, 4.0, 9.0])
    risk = target_risk("economic_only", np.ones(3), scores, q, None, .5, 0., 0.)
    np.testing.assert_allclose(risk, np.array([1., 2., 3.]) / 6)
    np.testing.assert_allclose(q * (risk / q), risk)
    window = target_risk("window_weighted", np.ones(3), scores, q, None, .5, 0., 0.)
    np.testing.assert_allclose(window, q * np.sqrt(scores) / np.sum(q * np.sqrt(scores)))


def test_synthetic_electricity_refit_and_pilot(tmp_path):
    data_path = tmp_path / "electricity"
    synthetic(data_path, series=4)
    cfg = load_json("configs/electricity.json")
    cfg.update(data=str(data_path), output=str(tmp_path / "output"), debug_only=True,
               seed=11, context=24, horizon=24, stride=24, hidden=4, layers=1,
               embedding=2, batch_size=4, epoch_samples=8, max_epochs=1,
               pilot_epochs=1, draws=4, predict_batch=4, evaluation_origin_limit=1,
               checkpoint_every=100, threads=1)
    for method in ("economic_only", "adaptive", "adaptive_inverse_variance", "original"):
        root = run(cfg, method, seed=11, device_name="cpu", epochs=1)
        summary = load_json(root / "summary.json")
        assert summary["selection"]["best_epoch"] == 1
        assert np.isfinite(summary["all"]["SWMSE"])
        assert (root / "final" / "last.pt").exists()
        assert len(list((root / "forecasts").glob("origin_*.npz"))) == 1
        if cfg["methods"][method]["gamma"] != 0:
            assert load_json(root / "variance_estimate.json")["observations_per_series"] == 72
        else:
            assert not (root / "variance_estimate.json").exists()
