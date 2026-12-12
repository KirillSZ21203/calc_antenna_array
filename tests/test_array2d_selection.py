import sys
from types import SimpleNamespace
import numpy as np
import pytest
from antarray.ml.round32 import array2d_inference as inference
from antarray.ml.round32.round32_experiment import default_settings
from dataclasses import asdict


@pytest.mark.parametrize("kind", ["partial", "total"])
def test_prediction_without_reference_uses_only_tsv(monkeypatch, tmp_path, kind, capsys):
    model_path = tmp_path / "model.joblib"
    model_path.touch()
    tsv = tmp_path / "new.tsv"
    rng = np.random.default_rng(42)
    geo = SimpleNamespace(xy_m=rng.uniform(-.04,.04,(32,2)))
    monkeypatch.setattr(inference, "load_array_geometry", lambda *args: geo)
    def unavailable(*args, **kwargs):
        pytest.fail("Запрошен эталон при автономном прогнозе")
    for name in ("read_port_gain", "find_files", "read_fwm_map", "selected_configurations"):
        monkeypatch.setattr(inference, name, unavailable)
    width = len(inference.PHI)*len(inference.THETA)
    artifact = dict(kind=inference.MODEL_KIND, cuts=inference.PHI, theta=inference.THETA,
                    settings=asdict(default_settings()), pipeline=SimpleNamespace(predict=lambda X: np.ones((len(X),width))))
    monkeypatch.setattr(inference.joblib, "load", lambda _: artifact)
    monkeypatch.setattr(sys,"argv",["infer","--model",str(model_path),"--tsv",str(tsv),"--kind",kind,"--no-worst","--no-show"])
    inference.main()
    assert "new" in capsys.readouterr().out


def test_report_compares_same_fwm_mask_and_keeps_all_angles_for_mae(capsys):
    p = int(np.flatnonzero(inference.PHI == 0)[0])
    ref = np.zeros((len(inference.PHI), len(inference.THETA)))
    ref[p, 89] = -24
    ref[p, 90] = -23
    for label, amount in (("Аналитика", 6), ("GPR", 3)):
        curve = ref.copy()
        curve[p, 89] += 20
        curve[p, 90] += amount
        indices, errors = inference.masked_errors(ref, curve, -1, 1, -23)
        assert inference.report_comparison(ref, curve, indices, errors, p, label) == 90
        out = capsys.readouterr().out
        assert f"{label}, двумерная ДН: max |Δ|={amount:.4f} дБ" in out
        assert f"MAE={(20 + amount) / 3:.4f} дБ" in out
