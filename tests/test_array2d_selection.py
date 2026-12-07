import sys
import numpy as np
import pytest
from types import SimpleNamespace
from antarray.ml.round32 import array2d_inference as inference


@pytest.mark.parametrize("arguments,expected_seed,expected_phi", [
    (["--seed", "seed13", "--phi", "10"], "seed13", 10),
    (["--seed", "seed13", "--phi", "10", "--worst"], "seed12", 20),
])
def test_selection_and_global_worst(monkeypatch, capsys, arguments, expected_seed, expected_phi):
    phi, theta = inference.PHI, inference.THETA
    reference = np.zeros((2, len(phi), len(theta)))
    reference[0, int(np.flatnonzero(phi == 20)[0]), int(np.flatnonzero(theta == 30)[0])] = -9
    reference[1, int(np.flatnonzero(phi == 10)[0]), int(np.flatnonzero(theta == 90)[0])] = -30
    reference[0, phi == 20, np.flatnonzero(theta == 30)[0]] = -23
    reference[1, phi == 10, np.flatnonzero(theta == 40)[0]] = -24
    fake = {"kind": "round32_total2d", "phi_deg": phi, "theta_deg": theta,
            "train_ids": ("seed01",),
            "pipeline": SimpleNamespace(predict=lambda X: np.zeros((len(X), len(phi) * len(theta))))}
    data = {"ids": ("seed12", "seed13"), "X": np.zeros((2, 64)),
            "baseline": np.zeros_like(reference), "reference": reference}
    monkeypatch.setattr(inference, "HOLDOUT_IDS", data["ids"])
    monkeypatch.setattr(inference, "INFERENCE_WORST", False)
    monkeypatch.setattr(inference.joblib, "load", lambda path: fake)
    monkeypatch.setattr(inference, "prepare_dataset", lambda **kwargs: data)
    monkeypatch.setattr(sys, "argv", ["infer", "--no-show", "--theta-0", "0", "--phi-0", "0", "--min-fwm-db", "-23", *arguments])
    inference.main()
    output = capsys.readouterr().out
    assert "Общий максимум: seed12, phi=20°, theta=30°" in output
    assert f"график: {expected_seed}, phi={expected_phi}°" in output
    section_max = 23 if "--worst" in arguments else 0
    assert f"Макс. |Δ|={section_max:.4f} дБ" in output
