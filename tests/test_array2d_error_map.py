import sys
from types import SimpleNamespace
import numpy as np
from antarray.ml.round32 import array2d_error_map as module


def test_max_respects_bounds_and_reference_threshold_but_map_shows_absolute_error():
    import matplotlib.pyplot as plt
    delta = np.zeros((len(module.PHI), len(module.THETA)))
    p = np.flatnonzero(module.PHI == 45)[0]
    edge = np.flatnonzero(module.THETA == 80)[0]
    outside = np.flatnonzero(module.THETA == 90)[0]
    delta[p, edge] = -4
    delta[p, outside] = 30
    delta[p, edge - 1] = -12
    reference = np.zeros_like(delta)
    reference[p, edge] = -25
    reference[p, edge - 1] = -26
    indices = np.flatnonzero((module.THETA >= -80) & (module.THETA <= 80))
    assert module.find_max_error(delta, indices, reference, -25) == (p, edge)
    assert module.find_max_error(delta, indices, reference, -26) == (p, edge - 1)
    assert module.find_max_error(delta, indices, reference, 1) is None
    fig = module.plot_error_map(delta, "seed12", 45, -80, 80, reference=reference, min_fwm_db=-25)
    image = fig.axes[0].collections[0]
    assert image.get_clim() == (0, 12)
    assert np.min(image.get_array()) == 0
    np.testing.assert_allclose(fig.axes[0].lines[1].get_xdata(), [45])
    np.testing.assert_allclose(fig.axes[0].lines[1].get_ydata(), [80])
    plt.close(fig)


def test_worst_overrides_seed_and_phi(monkeypatch, capsys):
    shape = (2, len(module.PHI), len(module.THETA))
    reference = np.zeros(shape)
    p = np.flatnonzero(module.PHI == 45)[0]
    t = np.flatnonzero(module.THETA == 50)[0]
    reference[0, p, t] = -7
    reference[1, p, t] = -40
    artifact = {"kind": "round32_total2d", "phi_deg": module.PHI, "theta_deg": module.THETA,
                "train_ids": ["seed01"], "pipeline": SimpleNamespace(predict=lambda X: np.zeros((2, len(module.PHI)*len(module.THETA))))}
    monkeypatch.setattr(module, "HOLDOUT_IDS", ("seed12", "seed13"))
    monkeypatch.setattr(module.joblib, "load", lambda _: artifact)
    monkeypatch.setattr(module, "prepare_dataset", lambda **kwargs: {"ids": ("seed12", "seed13"), "X": np.zeros((2,64)), "baseline": np.zeros(shape), "reference": reference})
    monkeypatch.setattr(sys, "argv", ["error_map", "--seed", "seed13", "--phi", "0", "--worst", "--no-show"])
    module.main()
    assert "seed12: max |Δ|=7.000000 дБ; phi=45°, theta=50°" in capsys.readouterr().out
