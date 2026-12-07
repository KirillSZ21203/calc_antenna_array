import numpy as np
import pytest
from antarray.ml.round32.array2d_data import PHI, THETA
from antarray.ml.round32.array2d_train import cv_error_metrics


def test_cv_reports_full_map_and_restricted_cut_separately():
    expected = np.zeros((1, len(PHI), len(THETA)))
    actual = expected.copy()
    p = np.flatnonzero(PHI == 0)[0]
    actual[0, p, np.flatnonzero(THETA == 80)[0]] = 3
    actual[0, p, np.flatnonzero(THETA == 90)[0]] = 10
    scores = cv_error_metrics(expected, actual, phi_deg=0, theta_min=-80, theta_max=80)
    assert scores["section_max_db"] == 3
    assert scores["section_mae_db"] == pytest.approx(3 / 161)
    assert scores["map_max_db"] == 10
    assert scores["map_mae_db"] == pytest.approx(13 / (len(PHI) * len(THETA)))
