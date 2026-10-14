from dataclasses import replace
import sys

import joblib
import numpy as np
import pytest
from scipy.constants import c

from antarray.ml.common.pattern_model import analytical_pattern_db
from antarray.ml.round32.round32_data import (
    build_environment_features, discover_configurations, load_array_geometry,
    parse_round32_name, prepare_data_round32,
)
from antarray.ml.round32.round32_experiment import Round32Settings, feature_columns
from antarray.ml.round32.round32_inference import Round32PatternCorrector, resolve_fwm_reference
from antarray.ml.round32 import round32_training


def _write_configuration(root, seed, *, phi_cuts=(0.0,)):
    tsv_root = root / "tsv"
    export_root = root / "exports"
    tsv_root.mkdir(exist_ok=True)
    export_root.mkdir(exist_ok=True)
    prefix = f"round32_D150_seed{seed:02d}"
    tsv = tsv_root / f"{prefix}_2026-09-18_10.00.00.tsv"
    export = export_root / f"{prefix}_2026-09-22_12.00.00"
    export.mkdir(exist_ok=True)
    xy = np.random.default_rng(seed).uniform(-0.04, 0.04, size=(32, 2))
    table = np.zeros((32, 9))
    table[:, 0] = np.arange(1, 33)
    table[:, 1:3] = xy
    table[:, 4] = 1
    np.savetxt(tsv, table, header="unit: meters\ndesign frequency: 10000000000 Hz")
    theta = np.arange(-90.0, 91.0)
    base = analytical_pattern_db(theta)
    for phi in phi_cuts:
        for element in range(1, 33):
            gain = base + seed + element * 0.01 * np.sin(np.deg2rad(theta))
            data = np.column_stack([theta, np.full(len(theta), phi), gain])
            np.savetxt(export / f"{prefix}_port{element:02d}_phi{phi:03.0f}.txt", data, header="Theta Phi Gain\n---")
    return tsv, export


@pytest.fixture
def data_case(tmp_path):
    for seed in (1, 2, 3):
        _write_configuration(tmp_path, seed)
    settings = Round32Settings(holdout_ids=("seed03",))
    return tmp_path, settings


def test_parser_pairs_seed_despite_different_timestamps(data_case):
    root, settings = data_case
    configurations = discover_configurations(root / "tsv", root / "exports", settings)
    assert [item.config_id for item in configurations] == ["seed01", "seed02", "seed03"]


def test_reference_directory_selects_its_own_array(data_case):
    root, _ = data_case
    prediction_tsv = next((root / "tsv").glob("*seed01*"))
    directory = next((root / "exports").glob("*seed03*"))
    txt, tsv = resolve_fwm_reference(directory, prediction_tsv, element=19)
    assert txt.name == "round32_D150_seed03_port19_phi000.txt"
    assert parse_round32_name(tsv.name)["config_id"] == "seed03"
    assert txt.is_file()
    with pytest.raises(ValueError, match="одну конфигурацию"):
        resolve_fwm_reference(directory, prediction_tsv, fwm_tsv=prediction_tsv)
    with pytest.raises(FileNotFoundError, match="эталон FWM отсутствует"):
        resolve_fwm_reference(directory, prediction_tsv, phi=45)


def test_reference_tsv_ambiguity_requires_explicit_choice(data_case):
    root, _ = data_case
    prediction_tsv = next((root / "tsv").glob("*seed01*"))
    reference_tsv = next((root / "tsv").glob("*seed03*"))
    duplicate = reference_tsv.with_name("round32_D150_seed03_2026-10-12_10.00.00.tsv")
    duplicate.write_bytes(reference_tsv.read_bytes())
    directory = next((root / "exports").glob("*seed03*"))
    with pytest.raises(ValueError, match="найдено TSV: 2"):
        resolve_fwm_reference(directory, prediction_tsv)
    _, selected = resolve_fwm_reference(directory, prediction_tsv, fwm_tsv=reference_tsv)
    assert selected == reference_tsv
    assert parse_round32_name("round32_D150_seed08_port26_phi045.txt", farfield=True)["element_id"] == 26


def test_duplicate_seed_is_ambiguous(data_case):
    root, settings = data_case
    source = next((root / "tsv").glob("*seed01*"))
    source.with_name(source.name.replace("10.00.00", "11.00.00")).write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Неоднозначная"):
        discover_configurations(root / "tsv", root / "exports", settings)


def test_missing_tsv_and_missing_holdout_are_errors(data_case):
    root, settings = data_case
    with pytest.raises(ValueError, match="holdout"):
        discover_configurations(root / "tsv", root / "exports", replace(settings, holdout_ids=("seed09",)))
    next((root / "tsv").glob("*seed02*")).unlink()
    with pytest.raises(ValueError, match="соответствия"):
        discover_configurations(root / "tsv", root / "exports", settings)


def test_neighbor_distances_directions_radius_and_zero_padding():
    settings = Round32Settings(n_neighbors=3)
    xy = np.array([[0, 0], [0.02, 0], [0, 0.03], [-0.065, 0]])
    X, counts = build_environment_features(xy, settings)
    assert settings.neighbor_radius_m == 2 * c / 10e9
    assert counts[0] == 2
    np.testing.assert_allclose(X[0], [0, 0, 50, 0, 1 / 0.03, 90, 0, 0])
    permutation = np.array([2, 0, 3, 1])
    reordered, _ = build_environment_features(xy[permutation], settings)
    np.testing.assert_allclose(reordered[np.argsort(permutation)], X)


def test_nearest_neighbors_truncate_and_reject_coincident_centers():
    X, _ = build_environment_features([[0, 0], [0.03, 0], [0.01, 0]], Round32Settings(n_neighbors=1))
    np.testing.assert_allclose(X[0], [0, 0, 100, 0])
    with pytest.raises(ValueError, match="совпадающие"):
        build_environment_features([[0, 0], [0, 0]])


def test_geometry_joins_by_element_number_and_validates_units(data_case):
    root, settings = data_case
    path = next((root / "tsv").glob("*seed01*"))
    geometry = load_array_geometry(path, settings)
    # Сохраняем заголовки, переставляем только строки геометрии.
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2] + lines[2:][::-1]) + "\n")
    shuffled = load_array_geometry(path, settings)
    np.testing.assert_array_equal(shuffled.xy_m, geometry.xy_m)
    assert shuffled.geometry_sha256 == geometry.geometry_sha256
    path.write_text(path.read_text().replace("unit: meters", "unit: millimeters"))
    with pytest.raises(ValueError, match="метры"):
        load_array_geometry(path, settings)


def test_preparation_uses_only_selected_cuts_and_whole_array_holdout(data_case):
    root, settings = data_case
    # Невыбранное сечение повреждено: оно не читается и не попадает в признаки.
    folder = next((root / "exports").glob("*seed01*"))
    (folder / "round32_D150_seed01_port01_phi045.txt").write_text("invalid data")
    prepared, summary = prepare_data_round32(root / "tsv", root / "exports", settings=settings)
    assert prepared.X_train.shape == (64, 32)
    assert prepared.y_test.shape == (32, 181)
    assert set(prepared.test_group_ids) == {"seed03"}
    assert set(prepared.train_group_ids) == {"seed01", "seed02"}
    assert all(curve[2] == 0 for curve in prepared.all_curve_ids)
    np.testing.assert_allclose(np.max(prepared.y_all + analytical_pattern_db(prepared.theta_grid), axis=1), 0)
    assert len(prepared.source_sha256) == 66
    assert len(prepared.external_reference_sha256) == 33
    assert summary["n_configurations"] == 3


def test_missing_port_and_missing_real_angle_are_errors(data_case):
    root, settings = data_case
    path = next((root / "exports").glob("*seed01*/*port01*"))
    original = path.read_bytes()
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="Неполная реальная сетка"):
        prepare_data_round32(root / "tsv", root / "exports", settings=settings)
    path.write_bytes(original)
    path.unlink()
    with pytest.raises(ValueError, match="Неполный набор"):
        prepare_data_round32(root / "tsv", root / "exports", settings=settings)


def test_duplicate_geometries_cannot_cross_holdout(data_case):
    root, settings = data_case
    source = next((root / "tsv").glob("*seed01*"))
    target = next((root / "tsv").glob("*seed03*"))
    target.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Одна геометрия"):
        prepare_data_round32(root / "tsv", root / "exports", settings=settings)


class FakePipeline:
    """Предсказание без обучения: используется только для проверки управления."""
    def set_params(self, **kwargs):
        self.kernel = kwargs["gpr__kernel"]
        return self

    def fit(self, X, y):
        self.named_steps = {"gpr": type("FakeGPR", (), {"kernel_": self.kernel})()}
        return self

    def predict(self, X, return_std=False):
        values = np.zeros((len(X), 181))
        return (values, np.ones_like(values)) if return_std else values


def test_training_control_flow_never_fits_holdout(data_case, monkeypatch):
    root, settings = data_case
    prepared, summary = prepare_data_round32(root / "tsv", root / "exports", settings=settings)
    fit_inputs = []

    class Recorder(FakePipeline):
        def fit(self, X, y):
            fit_inputs.append(X.copy())
            return super().fit(X, y)

    monkeypatch.setattr(round32_training, "_build_estimator", lambda *args: Recorder())
    monkeypatch.setattr(round32_training, "clone", lambda estimator: Recorder())
    artifact = round32_training.train_round32_artifact(prepared, summary, settings=settings, progress=False)
    assert artifact["training_info"]["n_fits"] == 5  # 2 ядра × 2 fold + финальный fit.
    assert len(fit_inputs) == 5
    for X in fit_inputs:
        assert set(map(tuple, X)).issubset(set(map(tuple, prepared.X_train)))
        assert set(map(tuple, X)).isdisjoint(set(map(tuple, prepared.X_test)))
    assert len(fit_inputs[-1]) == 64


def test_inference_reuses_features_and_requires_no_fwm(data_case, tmp_path):
    root, settings = data_case
    artifact = {
        "geometry": "round32", "artifact_version": 1, "pipeline": FakePipeline(),
        "feature_cols": feature_columns(settings), "theta_grid": settings.theta_grid,
        "experiment_settings": vars(settings),
        "target_definition": {"version": "normalized-power-cos-v2", "analytical_floor_db": -40.0},
    }
    model = tmp_path / "fake.joblib"
    joblib.dump(artifact, model)
    corrector = Round32PatternCorrector(model)
    tsv = next((root / "tsv").glob("*seed03*"))
    prediction = corrector.predict_from_tsv(tsv)[26]
    np.testing.assert_allclose(prediction.corrected_db, analytical_pattern_db(settings.theta_grid))
    with pytest.raises(ValueError, match="не выбрано"):
        corrector.predict_from_tsv(tsv, phi_cut_deg=45.0)


def test_check_data_cli_cannot_call_training(data_case, monkeypatch):
    from antarray.ml import pipeline_launch_and_save_model as cli

    root, _ = data_case
    monkeypatch.setattr(round32_training, "train_round32_artifact", lambda *a, **k: pytest.fail("Обучение запрещено"))
    monkeypatch.setattr("antarray.ml.round32.round32_experiment.default_settings", lambda: Round32Settings(holdout_ids=("seed03",)))
    monkeypatch.setattr(sys, "argv", ["train", "round32", "--check-data", "--tsv-dir", str(root / "tsv"), "--farfield-root", str(root / "exports")])
    cli.main()


def test_multiple_cuts_have_distinct_features_and_shared_array_groups(tmp_path):
    for seed in (1, 2, 3):
        _write_configuration(tmp_path, seed, phi_cuts=(0.0, 45.0))
    settings = Round32Settings(holdout_ids=("seed03",), phi_cuts_deg=(0.0, 45.0))
    prepared, _ = prepare_data_round32(tmp_path / "tsv", tmp_path / "exports", settings=settings)
    assert prepared.X_train.shape == (128, 34)
    assert prepared.X_test.shape == (64, 34)
    assert set(prepared.test_group_ids) == {"seed03"}
    np.testing.assert_allclose(prepared.X_all[0, -2:], [0, 1])
    np.testing.assert_allclose(prepared.X_all[32, -2:], [np.sqrt(0.5), np.sqrt(0.5)])


def test_changed_phi_inside_selected_txt_is_rejected(data_case):
    root, settings = data_case
    path = next((root / "exports").glob("*seed01*/*port01*"))
    table = np.loadtxt(path, skiprows=2)
    table[:, 1] = 45
    np.savetxt(path, table, header="Theta Phi Gain\n---")
    with pytest.raises(ValueError, match="Сечение внутри TXT"):
        prepare_data_round32(root / "tsv", root / "exports", settings=settings)


@pytest.mark.parametrize("reference_seed,reference_element", [(1, 1), (3, 1), (1, 2)])
def test_round32_comparison_reports_metrics(data_case, monkeypatch, capsys, reference_seed, reference_element):
    from antarray.ml.round32 import round32_inference as inference
    from types import SimpleNamespace
    import matplotlib.pyplot as plt

    root, settings = data_case
    tsv = next((root / "tsv").glob("*seed01*"))
    fwm_tsv = next((root / "tsv").glob(f"*seed{reference_seed:02d}*"))
    fwm = next((root / "exports").glob(f"*seed{reference_seed:02d}*/*port{reference_element:02d}*"))
    prediction = SimpleNamespace(
        theta_deg=settings.theta_grid, analytical_db=analytical_pattern_db(settings.theta_grid),
        corrected_db=analytical_pattern_db(settings.theta_grid),
    )
    fake = SimpleNamespace(settings=settings, predict_from_tsv=lambda *a, **kw: {1: prediction})
    monkeypatch.setattr(inference, "Round32PatternCorrector", lambda *a: fake)
    fake.theta_grid = settings.theta_grid
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(inference, "DEFAULT_FWM_PHI", None)
    monkeypatch.setattr(sys, "argv", [
        "infer", "--model", "fake.joblib", "--tsv", str(tsv), "--element", "1",
        "--fwm-txt", str(fwm), "--fwm-tsv", str(fwm_tsv), "--fwm-element", str(reference_element),
    ])
    try:
        inference.main()
        output = capsys.readouterr().out
        label = (
            "Ошибка прогноза относительно FWM" if (reference_seed, reference_element) == (1, 1)
            else "Расхождение выбранных кривых; конфигурации различаются"
        )
        assert label in output
        assert "MAE=" in output and "RMSE=" in output and "r=" in output
        assert label in plt.gca().texts[0].get_text()
    finally:
        plt.close("all")


def test_fwm_from_another_array_requires_its_own_tsv(data_case, monkeypatch):
    from antarray.ml.round32 import round32_inference as inference
    from types import SimpleNamespace
    import matplotlib.pyplot as plt

    root, settings = data_case
    tsv = next((root / "tsv").glob("*seed01*"))
    fwm = next((root / "exports").glob("*seed03*/*port01*"))
    prediction = SimpleNamespace(
        theta_deg=settings.theta_grid, analytical_db=analytical_pattern_db(settings.theta_grid),
        corrected_db=analytical_pattern_db(settings.theta_grid),
    )
    fake = SimpleNamespace(settings=settings, predict_from_tsv=lambda *a, **kw: {1: prediction})
    monkeypatch.setattr(inference, "Round32PatternCorrector", lambda *a: fake)
    for name in ("DEFAULT_FWM_TSV", "DEFAULT_FWM_ELEMENT", "DEFAULT_FWM_PHI"):
        monkeypatch.setattr(inference, name, None)
    # Без настоящего графического окна и без обученной модели.
    axes = SimpleNamespace(plot=lambda *a, **kw: None)
    monkeypatch.setattr(plt, "subplots", lambda: (None, axes))
    monkeypatch.setattr(sys, "argv", ["infer", "--model", "fake.joblib", "--tsv", str(tsv), "--element", "1", "--fwm-txt", str(fwm)])
    with pytest.raises(ValueError, match="соответствующий TSV"):
        inference.main()
