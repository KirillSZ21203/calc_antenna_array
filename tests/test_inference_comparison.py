"""Независимый выбор FWM и GPR на одном графике."""
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from antarray.ml.single_element import check_correction as rect
from antarray.ml.single_element import check_correction_round as round_model


@pytest.mark.parametrize("module", [rect, round_model])
@pytest.mark.parametrize("mode", ["same", "different", "missing", "implicit_missing"])
def test_comparison_selects_independent_reference(module, mode, monkeypatch, capsys, tmp_path):
    theta = np.array([-90., 0., 90.])
    reference_db = np.array([-12., 0., -14.])
    prediction = SimpleNamespace(
        theta_deg=theta, analytical_db=np.array([-40., 0., -40.]),
        corrected_db=np.array([-10., 0., -11.]), correction_std_db=np.ones(3),
    )
    calls = []
    def predict(theta, **coordinates):
        calls.append(coordinates)
        return prediction
    corrector = SimpleNamespace(domain={"x1_range_mm": [9, 91]}, predict_pattern=predict)
    reference_path = tmp_path / "reference.txt"
    searched = []
    def find(*coordinates):
        searched.append(coordinates)
        return None if mode in ("missing", "implicit_missing") else reference_path
    monkeypatch.setattr(module, "find_reference_path", find)
    monkeypatch.setattr(module, "load_reference_pattern", lambda *args: (theta, reference_db))
    fwm_x = 30. if mode == "different" else 20.
    if module is rect:
        monkeypatch.setattr(module, "run_inference", lambda *args, **kwargs: (corrector, predict(theta, x1_mm=args[0])))
        argv = ["inference", "--x", "20", "--no-show"]
        if mode != "implicit_missing":
            argv += ["--fwm-x", str(fwm_x)]
        expected_reference = (fwm_x,)
        expected_prediction = {"x1_mm": 20.}
    else:
        monkeypatch.setattr(module, "load_round_model", lambda *args: corrector)
        monkeypatch.setattr(module, "calculate_corrected_db", lambda x, y, phi, *args, **kwargs: predict(
            theta, delta_x_mm=x, delta_y_mm=y, phi_cut_deg=phi))
        argv = ["inference", "--dx", "20", "--dy", "10", "--phi", "45", "--no-show"]
        if mode != "implicit_missing":
            argv += ["--fwm-dx", str(fwm_x)]
        expected_reference = (fwm_x, 10., 45.)
        expected_prediction = {"delta_x_mm": 20., "delta_y_mm": 10., "phi_cut_deg": 45.}
    monkeypatch.setattr(sys, "argv", argv)
    try:
        if mode == "missing":
            with pytest.raises(SystemExit, match="2"):
                module.main()
            assert "не найден" in capsys.readouterr().err
        else:
            module.main()
            lines = plt.gca().lines
            assert len(lines) == (2 if mode == "implicit_missing" else 3)
            if mode != "implicit_missing":
                np.testing.assert_array_equal(lines[0].get_ydata(), reference_db)
                assert "FWM:" in lines[0].get_label()
                assert str(int(fwm_x)) in lines[0].get_label()
            np.testing.assert_array_equal(lines[-1].get_ydata(), prediction.corrected_db)
            assert "GPR:" in lines[-1].get_label()
            output = capsys.readouterr().out
            assert ("MAE=" in output) == (mode in ("same", "different"))
            if mode in ("same", "different"):
                expected_label = (
                    "Ошибка прогноза относительно FWM" if mode == "same"
                    else "Расхождение выбранных кривых; конфигурации различаются"
                )
                assert expected_label in output
                assert expected_label in plt.gca().texts[0].get_text()
                assert "MAE=1.6667" in output
        assert searched == [expected_reference]
        assert all(call == expected_prediction for call in calls)
    finally:
        plt.close("all")
