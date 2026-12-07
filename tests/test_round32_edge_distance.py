"""Проверки признака расстояния до границы круглой апертуры."""

from dataclasses import replace

import numpy as np
import pytest

from antarray.ml.round32.round32_data import build_environment_features, features_for_cut
from antarray.ml.round32.round32_experiment import Round32Settings, feature_columns, default_model_filename


def test_edge_distance_values_order_and_optional_feature():
    settings = Round32Settings(n_neighbors=2, phi_cuts_deg=(0.0, 45.0))
    xy = np.array([[0., 0.], [.03, .04], [.075, 0.]])
    X, counts = features_for_cut(xy, 45.0, settings)
    names = feature_columns(settings)
    assert X.shape == (3, len(names))
    np.testing.assert_allclose(X[:, names.index("edge_distance_m")], [.075, .025, 0.], atol=1e-12)
    legacy = replace(settings, include_edge_distance=False)
    old_X, old_counts = features_for_cut(xy, 45.0, legacy)
    np.testing.assert_allclose(np.delete(X, names.index("edge_distance_m"), axis=1), old_X)
    np.testing.assert_array_equal(counts, old_counts)
    assert "_edge_" in default_model_filename(settings)
    assert "_edge_" not in default_model_filename(legacy)


def test_outside_center_is_rejected():
    with pytest.raises(ValueError, match="вне круглой апертуры"):
        build_environment_features([[.076, 0.]])
