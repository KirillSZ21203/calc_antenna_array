"""Численные показатели сравнения нормированных кривых."""

import numpy as np
import pytest

from antarray.ml.common.metrics import calculate_metrics, format_comparison


def test_metrics_known_difference():
    metrics = calculate_metrics([-2, -1, 0], [-4, -3, -2])
    assert metrics["mae_db"] == 2
    assert metrics["rmse_db"] == 2
    assert metrics["pearson"] == pytest.approx(1)


def test_constant_curve_has_undefined_correlation():
    metrics = calculate_metrics([0, 0, 0], [-2, -1, 0])
    assert np.isnan(metrics["pearson"])
    assert "не определена" in format_comparison(metrics, same_configuration=False)


@pytest.mark.parametrize("reference,predicted", [
    ([0, 1], [0]), ([0], [0]), ([[0, 1]], [[0, 1]]),
    ([0, np.nan], [0, 1]), ([0, 1], [0, np.inf]),
])
def test_invalid_curves_are_rejected(reference, predicted):
    with pytest.raises(ValueError):
        calculate_metrics(reference, predicted)
