import numpy as np
import pandas as pd
import pytest

from antarray.ml.common.pattern_model import (
    analytical_pattern_db,
    apply_correction_db,
    correction_target_db,
    power_cosine_pattern,
)
from antarray.ml.single_element.prepare_data_for_train import _make_wide


def test_cosine_is_a_power_pattern():
    power = power_cosine_pattern(np.array([0.0, 60.0, 90.0]))
    db = analytical_pattern_db(np.array([0.0, 60.0, 90.0]))

    assert np.allclose(power, [1.0, 0.5, 0.0], atol=1e-12)
    assert np.isclose(db[1], 10.0 * np.log10(0.5))
    assert np.isclose(db[2], -40.0)


def test_target_and_inference_use_the_same_db_equation():
    theta = np.array([-60.0, 0.0, 60.0])
    fwm = np.array([-4.0, 3.0, -5.0])
    base = analytical_pattern_db(theta)
    correction = correction_target_db(fwm, theta)

    assert np.allclose(apply_correction_db(base, correction), fwm - fwm.max())


def test_output_is_not_clipped_after_correction():
    result = apply_correction_db(np.array([0.0, -40.0]), np.array([0.0, -15.0]))
    assert np.allclose(result, [0.0, -55.0])


def test_split_keeps_all_phi_cuts_of_position_together_and_uses_real_common_angles():
    rows = []
    positions = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (15.0, 0.0), (20.0, 0.0)]
    for position_number, (dx, dy) in enumerate(positions):
        for phi in (0.0, 45.0, 90.0):
            theta_values = [-5.0, 0.0, 5.0] if position_number == 0 else [-5.0, -2.5, 0.0, 2.5, 5.0]
            for theta in theta_values:
                rows.append(
                    {
                        "delta_x": dx,
                        "delta_y": dy,
                        "phi_cut": phi,
                        "theta_deg": theta,
                        "correction_dB": 0.01 * dx + 0.001 * theta,
                        "x_norm": dx / 75.0,
                        "y_norm": dy / 75.0,
                        "sin_phi_cut": np.sin(np.deg2rad(phi)),
                        "cos_phi_cut": np.cos(np.deg2rad(phi)),
                        "source_file": f"{dx}_{dy}_{phi}.txt",
                    }
                )
    prepared = _make_wide(
        pd.DataFrame(rows),
        curve_cols=["delta_x", "delta_y", "phi_cut"],
        split_cols=["delta_x", "delta_y"],
        feature_cols=["x_norm", "y_norm", "sin_phi_cut", "cos_phi_cut"],
        test_size=0.4,
        random_state=42,
    )

    assert set(prepared.train_group_ids).isdisjoint(prepared.test_group_ids)
    assert np.array_equal(prepared.theta_grid, [-5.0, 0.0, 5.0])
    assert not np.isnan(prepared.y_all).any()


def test_power_pattern_rejects_back_hemisphere():
    with pytest.raises(ValueError):
        power_cosine_pattern([91.0])
