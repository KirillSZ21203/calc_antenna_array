import numpy as np

from antarray.ml.single_element.check_correction_round import (
    build_feature_row,
    calculate_corrected_db,
    find_reference_path,
    load_round_model,
    predict_correction_curve,
)


def test_build_feature_row_uses_round_aperture_geometry():
    row = build_feature_row(delta_x_mm=15.0, delta_y_mm=20.0, phi_cut_deg=45.0, aperture_diameter_mm=150.0)

    assert set(row.keys()) == {"x_norm", "y_norm", "sin_phi_cut", "cos_phi_cut"}
    assert np.isclose(row["x_norm"], 15.0 / 75.0)
    assert np.isclose(row["y_norm"], 20.0 / 75.0)
    assert np.isclose(row["sin_phi_cut"], np.sin(np.deg2rad(45.0)))
    assert np.isclose(row["cos_phi_cut"], np.cos(np.deg2rad(45.0)))


def test_find_fractional_reference_without_rounding(tmp_path):
    reference = tmp_path / '-12.6_33.4_000.txt'
    reference.touch()
    assert find_reference_path(-12.6, 33.4, 0, tmp_path) == reference
    assert find_reference_path(-12.61, 33.4, 0, tmp_path) is None
    assert find_reference_path(-12.6, 33.4, 45, tmp_path) is None


def test_predict_correction_curve_returns_expected_shape():
    theta, correction = predict_correction_curve(
        delta_x_mm=10.0,
        delta_y_mm=0.0,
        phi_cut_deg=0.0,
        aperture_diameter_mm=150.0,
    )

    assert theta.shape == load_round_model().train_theta.shape
    assert correction.shape == theta.shape
    assert np.isclose(theta[0], -90.0)
    assert np.isclose(theta[-1], 90.0)
    assert np.isfinite(correction).all()


def test_arbitrary_position_does_not_require_reference_file(tmp_path, monkeypatch):
    # Пустая папка эталонов: тест не зависит от новых FWM-файлов проекта.
    monkeypatch.setattr(
        "antarray.ml.single_element.check_correction_round.find_reference_path",
        lambda x, y, phi: find_reference_path(x, y, phi, reference_dir=tmp_path),
    )
    assert find_reference_path(9.5, 1.5, 0.0, reference_dir=tmp_path) is None

    prediction = calculate_corrected_db(9.5, 1.5, 0.0, theta_step_deg=1.0)

    assert prediction.theta_deg.shape == (181,)
    assert prediction.corrected_db.shape == (181,)
    assert np.isfinite(prediction.corrected_db).all()
    assert np.isclose(prediction.corrected_db.max(), 0.0)


def test_round_prediction_accepts_position_outside_training_coordinates():
    model = load_round_model()
    positions = np.asarray(model.domain["training_positions_mm"])
    # x больше всех обучающих x: точка заведомо вне прежней выпуклой оболочки.
    x_mm = float(positions[:, 0].max() + 1.0)
    theta = np.linspace(-90.0, 90.0, 181)

    prediction = model.predict_pattern(theta, delta_x_mm=x_mm, delta_y_mm=0.0, phi_cut_deg=0.0)

    assert prediction.corrected_db.shape == theta.shape
    assert np.isfinite(prediction.corrected_db).all()
    assert np.isfinite(prediction.correction_std_db).all()
    assert np.isclose(prediction.corrected_db.max(), 0.0)
