import numpy as np
import pandas as pd
import pytest

from dihiggs_flow.evaluation.metrics import Binning, chi2_ndf, ensemble_histogram


def test_chi2_of_a_perfect_prediction_is_zero():
    observed = np.array([10.0, 20.0, 30.0])
    assert chi2_ndf(observed, observed / 2, np.zeros(3)) == (0.0, 2)


def test_chi2_skips_empty_bins_and_includes_prediction_spread():
    observed = np.array([0.0, 16.0, 16.0, 16.0])
    predicted = np.array([5.0, 12.0, 20.0, 16.0])
    value, ndf = chi2_ndf(observed, predicted, np.full(4, 3.0))
    assert ndf == 2
    # prediction scaled by 48/53 to the observed total
    scaled = predicted[1:] * 48 / 53
    expected = np.sum((observed[1:] - scaled) ** 2 / (observed[1:] + (3.0 * 48 / 53) ** 2)) / 2
    assert value == pytest.approx(expected)


def test_ensemble_histogram_normalisation():
    members = [pd.DataFrame({"x": np.full(n, 0.5)}) for n in (10, 30)]
    hist = ensemble_histogram(members, "x", Binning(1, 0.0, 1.0), normalisation=100)
    np.testing.assert_allclose(hist.mean, [100.0])
    np.testing.assert_allclose(hist.std, [0.0])
