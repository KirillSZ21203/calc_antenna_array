"""Численные показатели сравнения нормированных кривых."""

import numpy as np
import pytest

from antarray.ml.common.metrics import calculate_metrics, format_comparison


def test_metrics_known_difference():
    metrics = calculate_metrics([-2, -1, 0], [-4, -3, -2])
    assert metrics["mae_db"] == 2
    assert metrics["rmse_db"] == 2
    assert metrics["pearson"] == pytest.approx(1)
    assert metrics["max_abs_error_db"] == 2


def test_maximum_error_is_not_mean_error_and_reports_its_angle():
    metrics = calculate_metrics([0, -2, -3], [0, -2, -9], theta_deg=[-90, 0, 90])
    assert metrics["mae_db"] == 2
    assert metrics["max_abs_error_db"] == 6
    assert metrics["worst_angle_index"] == 2
    assert metrics["worst_theta_deg"] == 90
    text = format_comparison(metrics, same_configuration=True)
    assert "Макс. |Δ|=6.0000 дБ при theta=90°" in text


@pytest.mark.parametrize("theta", [[0], [0, np.nan, 90], [0, 90, 45]])
def test_worst_angle_requires_matching_valid_grid(theta):
    with pytest.raises(ValueError, match="Сетка theta"):
        calculate_metrics([0, -1, -2], [0, -1, -3], theta_deg=theta)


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
