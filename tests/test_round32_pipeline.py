from dataclasses import replace
from pathlib import Path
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
from antarray.ml.round32.round32_experiment import (
    Round32Settings, TRAIN_PHI_CUTS_DEG, default_model_filename, default_settings,
    feature_columns, settings_for_cut,
)
from antarray.ml.round32.round32_inference import Round32PatternCorrector, resolve_fwm_reference, resolve_model_path
from antarray.ml.round32 import round32_training
from antarray.ml.round32 import round32_worst_cases


def test_sincos_neighbor_features_wrap_padding_and_columns():
    xy = np.array([[0., 0.], [0.03, 0.],
                   [-0.04, 0.04 * np.tan(np.deg2rad(1))],
                   [-0.04, -0.04 * np.tan(np.deg2rad(1))]])
    settings = Round32Settings(n_neighbors=4, neighbor_angle_encoding="sincos")
    X, counts = build_environment_features(xy, settings)
    assert X.shape == (4, 15)
    assert len(feature_columns(settings)) == 15
    assert counts[0] == 3
    np.testing.assert_allclose(X[0, 2:5], [1 / .03, 0, 1], atol=1e-12)
    np.testing.assert_allclose(X[0, -4:-1], [0, 0, 0])
    assert np.linalg.norm(X[0, 6:8] - X[0, 9:11]) < .04
    assert feature_columns(settings)[2:5] == ["inverse_r_1_m_inv", "neighbor_sin_phi_1", "neighbor_cos_phi_1"]
    with pytest.raises(ValueError, match="degrees или sincos"):
        replace(settings, neighbor_angle_encoding="invalid")


def test_sincos_data_and_legacy_model_compatibility(data_case, tmp_path):
    root, legacy_settings = data_case
    legacy_settings = replace(legacy_settings, neighbor_angle_encoding="degrees", include_edge_distance=False)
    new_settings = replace(legacy_settings, neighbor_angle_encoding="sincos")
    prepared, _ = prepare_data_round32(root / "tsv", root / "exports", settings=new_settings)
    assert prepared.X_train.shape == (64, 47)
    assert prepared.feature_cols == feature_columns(new_settings)
    assert "sincos" in default_model_filename(new_settings)
    artifact = {
        "geometry": "round32", "artifact_version": 1, "pipeline": FakePipeline(),
        "feature_cols": feature_columns(legacy_settings), "theta_grid": legacy_settings.theta_grid,
        "experiment_settings": {k: v for k, v in vars(legacy_settings).items() if k not in ("neighbor_angle_encoding", "include_edge_distance")},
        "target_definition": {"version": "normalized-power-cos-v2", "analytical_floor_db": -40.0},
    }
    path = tmp_path / "old.joblib"
    joblib.dump(artifact, path)
    model = Round32PatternCorrector(path)
    assert model.settings.neighbor_angle_encoding == "degrees"
    prediction = model.predict_from_tsv(next((root / "tsv").glob("*seed03*")))
    assert len(prediction) == 32
    artifact["experiment_settings"] = vars(new_settings)
    artifact["feature_cols"] = feature_columns(new_settings)
    joblib.dump(artifact, path)
    new_model = Round32PatternCorrector(path)
    assert new_model.settings.neighbor_angle_encoding == "sincos"
    assert len(new_model.predict_from_tsv(next((root / "tsv").glob("*seed03*")))) == 32


@pytest.fixture(autouse=True)
def forbid_real_round32_training(monkeypatch):
    """Эти тесты используют подмены; ошибка подмены не должна запускать GPR.fit."""
    from sklearn.gaussian_process import GaussianProcessRegressor

    def forbidden_fit(*args, **kwargs):
        pytest.fail("Настоящий GPR.fit запрещён в тестах управления round32")

    monkeypatch.setattr(GaussianProcessRegressor, "fit", forbidden_fit)


@pytest.fixture(autouse=True)
def forward_cli_test_doubles(monkeypatch):
    """Подмены работают и при импортах функций в начале CLI-модуля."""
    from antarray.ml import pipeline_launch_and_save_model as cli
    from antarray.ml.round32 import round32_data

    monkeypatch.setattr(cli, "prepare_data_round32", lambda *a, **kw: round32_data.prepare_data_round32(*a, **kw))
    monkeypatch.setattr(cli, "train_round32_artifact", lambda *a, **kw: round32_training.train_round32_artifact(*a, **kw))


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
            gain = base + seed + element * 0.01 * (1 + phi / 90) * np.sin(np.deg2rad(theta))
            data = np.column_stack([theta, np.full(len(theta), phi), gain])
            np.savetxt(export / f"{prefix}_port{element:02d}_phi{phi:03.0f}.txt", data, header="Theta Phi Gain\n---")
    return tsv, export


@pytest.mark.parametrize("phi", [0.0, 45.0, 90.0])
def test_worst_case_scans_all_elements_and_uses_own_fwm(tmp_path, phi):
    from antarray.ml.common.data import PatternPrediction
    from antarray.ml.common.pattern_model import normalize_db
    from antarray.ml.round32.round32_data import load_farfield_curve
    import matplotlib.pyplot as plt

    for seed in (1, 2):
        _write_configuration(tmp_path, seed, phi_cuts=(phi,))
    settings = Round32Settings(holdout_ids=("seed01", "seed02"), phi_cuts_deg=(phi,))
    configurations = round32_worst_cases.selected_configurations(
        tmp_path / "tsv", tmp_path / "exports", settings.holdout_ids, settings,
    )
    calls = []

    class Corrector:
        theta_grid = settings.theta_grid

        def predict_from_tsv(self, path, *, phi_cut_deg):
            calls.append(path)
            config_id = parse_round32_name(path.name)["config_id"]
            folder = next((tmp_path / "exports").glob(f"*{config_id}_*"))
            predictions = {}
            for element in range(1, 33):
                filename = folder / f"round32_D150_{config_id}_port{element:02d}_phi{phi:03.0f}.txt"
                gain, _ = load_farfield_curve(filename, phi, self.theta_grid)
                reference = normalize_db(gain)
                corrected = reference.copy()
                if config_id == "seed01" and element == 2:
                    corrected[20] -= 2.0  # theta=-70, граница входит в диапазон
                if config_id == "seed02" and element == 32:
                    corrected[160] -= 3.0  # theta=+70, граница входит в диапазон
                    corrected[-1] -= 7.0  # theta=+90, вне диапазона
                base = analytical_pattern_db(self.theta_grid)
                predictions[element] = PatternPrediction(
                    theta_deg=self.theta_grid, analytical_db=base,
                    correction_db=corrected - base, corrected_db=corrected,
                    correction_std_db=np.zeros_like(base),
                )
            return predictions

    corrector = Corrector()
    corrector.settings = settings
    worst, summary = round32_worst_cases.find_worst_case(corrector, configurations, phi)
    assert len(calls) == 2  # Один пакетный predict на решётку, а не на каждый элемент.
    assert summary["n_curves"] == 64
    assert summary["mae_db"] == pytest.approx(5 / (64 * 141))
    assert (worst.config_id, worst.element_id) == ("seed02", 32)
    assert worst.metrics["max_abs_error_db"] == pytest.approx(3)
    assert worst.metrics["worst_theta_deg"] == 70
    assert worst.metrics["worst_angle_index"] == 160
    assert "seed02_port32" in worst.fwm_path.name
    fig = round32_worst_cases.plot_worst_case(worst, settings)
    assert len(fig.axes[0].lines) == 4
    assert fig.axes[0].get_xlim() == pytest.approx((-70, 70))
    np.testing.assert_allclose(fig.axes[0].lines[-1].get_ydata(),
                               [worst.reference_db[160], worst.prediction.corrected_db[160]])
    plt.close(fig)


def test_worst_case_selected_registry_does_not_require_other_exports(tmp_path):
    _write_configuration(tmp_path, 1)
    tsv, export = _write_configuration(tmp_path, 2)
    tsv.unlink()  # Посторонний seed02 не должен мешать проверке seed01.
    settings = Round32Settings(holdout_ids=("seed01",))
    found = round32_worst_cases.selected_configurations(tmp_path / "tsv", tmp_path / "exports", ["seed01"], settings)
    assert [item.config_id for item in found] == ["seed01"]
    with pytest.raises(ValueError, match="отсутствуют"):
        round32_worst_cases.selected_configurations(tmp_path / "tsv", tmp_path / "exports", ["seed02"], settings)


def test_worst_case_missing_port_fails_instead_of_skipping(data_case):
    from types import SimpleNamespace
    root, settings = data_case
    config = round32_worst_cases.selected_configurations(root / "tsv", root / "exports", ["seed03"], settings)[0]
    (config.farfield_dir / "round32_D150_seed03_port01_phi000.txt").unlink()
    corrector = SimpleNamespace(settings=settings, theta_grid=settings.theta_grid, predict_from_tsv=lambda *a, **kw: {})
    with pytest.raises(FileNotFoundError):
        round32_worst_cases.find_worst_case(corrector, [config], 0)


@pytest.fixture
def data_case(tmp_path):
    for seed in (1, 2, 3):
        _write_configuration(tmp_path, seed)
    settings = Round32Settings(holdout_ids=("seed03",), phi_cuts_deg=(0.0,))
    return tmp_path, settings


def test_parser_pairs_seed_despite_different_timestamps(data_case):
    root, settings = data_case
    configurations = discover_configurations(root / "tsv", root / "exports", settings)
    assert [item.config_id for item in configurations] == ["seed01", "seed02", "seed03"]


def test_explicit_train_and_holdout_ignore_unselected_files(data_case):
    root, settings = data_case
    settings = replace(settings, train_ids=("seed01", "seed02"), holdout_ids=("seed03",))
    (root / "tsv" / "round32_D150_seed15_2026-11-05_11.00.00.tsv").write_text("unused")
    found = discover_configurations(root / "tsv", root / "exports", settings)
    assert [item.config_id for item in found] == ["seed01", "seed02", "seed03"]
    with pytest.raises(ValueError, match="обучающие.*seed04"):
        discover_configurations(root / "tsv", root / "exports", replace(settings, train_ids=("seed01", "seed04")))
    with pytest.raises(ValueError, match="не должны пересекаться"):
        replace(settings, train_ids=("seed03",))


def test_default_split_has_ten_train_and_four_holdout():
    settings = default_settings()
    assert settings.train_ids == tuple(f"seed{i:02d}" for i in range(1, 11))
    assert settings.holdout_ids == tuple(f"seed{i:02d}" for i in range(11, 15))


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
    settings = Round32Settings(n_neighbors=3, radius_wavelengths=2.0, neighbor_angle_encoding="degrees", include_edge_distance=False)
    xy = np.array([[0, 0], [0.02, 0], [0, 0.03], [-0.065, 0]])
    X, counts = build_environment_features(xy, settings)
    assert settings.neighbor_radius_m == 2 * c / 10e9
    assert counts[0] == 2
    np.testing.assert_allclose(X[0], [0, 0, 50, 0, 1 / 0.03, 90, 0, 0])
    permutation = np.array([2, 0, 3, 1])
    reordered, _ = build_environment_features(xy[permutation], settings)
    np.testing.assert_allclose(reordered[np.argsort(permutation)], X)


def test_nearest_neighbors_truncate_and_reject_coincident_centers():
    X, _ = build_environment_features([[0, 0], [0.03, 0], [0.01, 0]], Round32Settings(n_neighbors=1, neighbor_angle_encoding="degrees", include_edge_distance=False))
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
    assert prepared.X_train.shape == (64, 48)
    assert prepared.y_test.shape == (32, 181)
    assert set(prepared.test_group_ids) == {"seed03"}
    assert set(prepared.train_group_ids) == {"seed01", "seed02"}
    assert all(curve[2] == 0 for curve in prepared.all_curve_ids)
    np.testing.assert_allclose(np.max(prepared.y_all + analytical_pattern_db(prepared.theta_grid), axis=1), 0)
    # Текущий конвейер не сохраняет контрольные суммы в PreparedData.
    assert prepared.source_sha256 == {}
    assert prepared.external_reference_sha256 == {}
    assert summary["n_configurations"] == 3
    from antarray.ml.round32.round32_experiment import PROJECT_ROOT
    for entry in summary["configuration_registry"].values():
        assert set(entry) == {"tsv_path", "farfield_dir"}
        for path in entry.values():
            assert not Path(path).is_absolute()
            assert (PROJECT_ROOT / path).resolve().exists()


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

    monkeypatch.setattr(round32_training, "_build_estimator", lambda *args, **kwargs: Recorder())
    monkeypatch.setattr(round32_training, "clone", lambda estimator: Recorder())
    artifact = round32_training.train_round32_artifact(prepared, summary, settings=settings, progress=False)
    assert artifact["training_info"]["n_fits"] == 5  # 2 ядра × 2 fold + финальный fit.
    assert len(fit_inputs) == 5
    for X in fit_inputs:
        assert set(map(tuple, X)).issubset(set(map(tuple, prepared.X_train)))
        assert set(map(tuple, X)).isdisjoint(set(map(tuple, prepared.X_test)))
    assert len(fit_inputs[-1]) == 64
    info = artifact["training_info"]
    assert info["selection_criterion"] == "min_max_abs_error_across_group_cv_folds_then_mean_mae"
    for result in info["cv_results"]:
        assert result["max_abs_error_db"] == max(result["fold_max_abs_error_db"])
        assert len(result["fold_max_abs_error_db"]) == 2
    assert not {"source_sha256", "external_reference_sha256", "code_sha256", "training_warnings"} & info.keys()
    assert info["dataset_summary"] == summary


def test_round32_cv_selection_prioritizes_worst_error_then_mae():
    choices = [
        {"nu": 1.5, "max_abs_error_db": 5.0, "mean_mae_db": 0.2},
        {"nu": 2.5, "max_abs_error_db": 3.0, "mean_mae_db": 0.5},
    ]
    assert round32_training._select_cv_candidate(choices)["nu"] == 2.5
    choices[0]["max_abs_error_db"] = 3.0
    assert round32_training._select_cv_candidate(choices)["nu"] == 1.5


def test_round32_kernels_pass_explicitly_without_changing_common_settings():
    from antarray.ml.common.train_and_eval import _build_estimator

    kernels = round32_training._round32_kernel_candidates(47)
    assert [kernel.k2.nu for kernel in kernels] == [1.5, 2.5]
    for kernel in kernels:
        assert kernel.k2.length_scale_bounds == (5e-3, 3e2)
        assert kernel.k1.constant_value_bounds == (1e-3, 1e3)
        assert kernel.k2.length_scale.shape == (47,)
        explicit = _build_estimator(47, 42, kernel=kernel).named_steps["gpr"]
        default = _build_estimator(47, 42).named_steps["gpr"]
        assert explicit.kernel is kernel
        assert explicit.alpha == default.alpha == 1e-6
        assert explicit.normalize_y == default.normalize_y is True
        assert explicit.n_restarts_optimizer == default.n_restarts_optimizer == 1
        assert explicit.random_state == default.random_state == 42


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
    monkeypatch.setattr("antarray.ml.round32.round32_experiment.default_settings", lambda: Round32Settings(holdout_ids=("seed03",), phi_cuts_deg=(0.0,)))
    monkeypatch.setattr(sys, "argv", ["train", "round32", "--phi", "0", "--check-data", "--tsv-dir", str(root / "tsv"), "--farfield-root", str(root / "exports")])
    cli.main()


def test_multiple_cuts_have_distinct_features_and_shared_array_groups(tmp_path, monkeypatch):
    for seed in (1, 2, 3):
        _write_configuration(tmp_path, seed, phi_cuts=(0.0, 45.0, 90.0))
    settings = Round32Settings(holdout_ids=("seed03",), phi_cuts_deg=(0.0, 45.0, 90.0))
    prepared, summary = prepare_data_round32(tmp_path / "tsv", tmp_path / "exports", settings=settings)
    assert prepared.X_train.shape == (192, 50)
    assert prepared.X_test.shape == (96, 50)
    assert set(prepared.test_group_ids) == {"seed03"}
    np.testing.assert_allclose(prepared.X_all[0, -2:], [0, 1])
    np.testing.assert_allclose(prepared.X_all[32, -2:], [np.sqrt(0.5), np.sqrt(0.5)])
    np.testing.assert_allclose(prepared.X_all[64, -2:], [1, 0], atol=1e-15)
    assert set(curve[2] for curve in prepared.test_curve_ids) == {0.0, 45.0, 90.0}
    assert set(prepared.train_group_ids).isdisjoint(prepared.test_group_ids)
    assert not np.array_equal(prepared.y_all[0], prepared.y_all[64])
    # Проверяем сводки будущего обучения без вызова настоящего GPR.fit.
    monkeypatch.setattr(round32_training, "_build_estimator", lambda *args, **kwargs: FakePipeline())
    monkeypatch.setattr(round32_training, "clone", lambda estimator: FakePipeline())
    artifact = round32_training.train_round32_artifact(prepared, summary, settings=settings, progress=False)
    info = artifact["training_info"]
    assert set(info["metrics_per_phi"]) == {"0", "45", "90"}
    assert info["worst_case"]["config_id"] == "seed03"
    assert info["worst_case"]["phi_cut_deg"] == 90.0
    assert info["max_abs_error_db"] == info["metrics_per_phi"]["90"]["max_abs_error_db"]
    # Для отдельных моделей берутся только свои ответы и признаки окружения.
    for phi in (45.0, 90.0):
        single, _ = prepare_data_round32(
            tmp_path / "tsv", tmp_path / "exports", settings=replace(settings, phi_cuts_deg=(phi,)),
        )
        assert single.X_train.shape == (64, 48)
        assert single.X_test.shape == (32, 48)
        assert {curve[2] for curve in single.all_curve_ids} == {phi}
        assert set(single.train_group_ids).isdisjoint(single.test_group_ids)


def test_default_model_name_distinguishes_new_experiment_and_old_artifact():
    settings = default_settings()
    assert settings.phi_cuts_deg == (0.0,)
    assert TRAIN_PHI_CUTS_DEG == [45.0, 90.0]
    for phi in (0.0, 45.0, 90.0):
        single = settings_for_cut(phi)
        assert single.phi_cuts_deg == (phi,)
        assert single.holdout_ids == settings.holdout_ids
        assert len(feature_columns(single)) == 48
        assert default_model_filename(single) == f"gpr_corrector_round32_phi{phi:g}_r{single.radius_wavelengths:g}lambda_sincos_with_edge_feature_v1.joblib"
    with pytest.raises(ValueError, match="Поддерживаются"):
        settings_for_cut(30)


@pytest.mark.parametrize("cuts,output", [(None, None), ([90], None), ([0], "phi0_new.joblib")])
def test_cli_separate_models_validate_all_then_fit_sequentially(tmp_path, monkeypatch, cuts, output):
    from antarray.ml import pipeline_launch_and_save_model as cli
    from antarray.ml.round32 import round32_data

    old_path = tmp_path / default_model_filename(settings_for_cut(0))
    old_path.write_bytes(b"existing phi0 must remain intact")
    events = []

    def prepare(*args, settings):
        phi = settings.phi_cuts_deg[0]
        assert len(feature_columns(settings)) == 48
        events.append(("prepare", phi))
        return phi, {"phi_cuts_deg": [phi]}

    def train(prepared, summary, *, settings, progress):
        phi = settings.phi_cuts_deg[0]
        assert prepared == phi == summary["phi_cuts_deg"][0]
        events.append(("fit", phi))
        return {"training_info": {"phi": phi}}

    def save(artifact, filename):
        events.append(("save", artifact["training_info"]["phi"]))
        path = tmp_path / filename
        assert not path.exists()
        path.write_bytes(b"fake model; no GPR training")
        return path

    monkeypatch.setattr(cli, "return_model_path", lambda: tmp_path)
    monkeypatch.setattr(round32_data, "prepare_data_round32", prepare)
    monkeypatch.setattr(round32_training, "train_round32_artifact", train)
    monkeypatch.setattr(cli, "save_model", save)
    arguments = ["train", "round32"]
    if cuts is not None:
        arguments += ["--phi", *map(str, cuts)]
    else:
        arguments += ["--phi", *map(str, TRAIN_PHI_CUTS_DEG)]
    if output:
        arguments += ["--output", output]
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    selected = TRAIN_PHI_CUTS_DEG if cuts is None else cuts
    expected = [("prepare", phi) for phi in selected]
    for phi in selected:
        expected.extend([("fit", phi), ("save", phi)])
        assert (tmp_path / (output or default_model_filename(settings_for_cut(phi)))).is_file()
    assert events == expected
    assert old_path.read_bytes() == b"existing phi0 must remain intact"


def test_cli_batch_check_data_never_fits_or_saves(tmp_path, monkeypatch, capsys):
    from antarray.ml import pipeline_launch_and_save_model as cli
    from antarray.ml.round32 import round32_data

    seen = []

    def prepare(*args, settings):
        seen.append(settings.phi_cuts_deg)
        return None, {"phi_cuts_deg": list(settings.phi_cuts_deg)}

    monkeypatch.setattr(round32_data, "prepare_data_round32", prepare)
    monkeypatch.setattr(round32_training, "train_round32_artifact", lambda *a, **k: pytest.fail("fit запрещён"))
    monkeypatch.setattr(cli, "save_model", lambda *a, **k: pytest.fail("сохранение запрещено"))
    monkeypatch.setattr(sys, "argv", ["train", "round32", "--phi", "45", "90", "--check-data"])
    cli.main()
    assert seen == [(45.0,), (90.0,)]
    assert "Обучение и сохранение модели не выполнялись" in capsys.readouterr().out


def test_cli_existing_second_model_prevents_any_preparation_or_fit(tmp_path, monkeypatch):
    from antarray.ml import pipeline_launch_and_save_model as cli
    from antarray.ml.round32 import round32_data

    existing = tmp_path / default_model_filename(settings_for_cut(90))
    existing.write_bytes(b"preserve")
    monkeypatch.setattr(cli, "return_model_path", lambda: tmp_path)
    monkeypatch.setattr(round32_data, "prepare_data_round32", lambda *a, **k: pytest.fail("подготовка не нужна"))
    monkeypatch.setattr(round32_training, "train_round32_artifact", lambda *a, **k: pytest.fail("fit запрещён"))
    monkeypatch.setattr(sys, "argv", ["train", "round32"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert existing.read_bytes() == b"preserve"


def test_cli_missing_second_cut_prevents_first_fit(tmp_path, monkeypatch):
    from antarray.ml import pipeline_launch_and_save_model as cli
    from antarray.ml.round32 import round32_data

    def prepare(*args, settings):
        if settings.phi_cuts_deg == (90.0,):
            raise ValueError("Неполный FWM phi90")
        return None, {"phi_cuts_deg": list(settings.phi_cuts_deg)}

    monkeypatch.setattr(cli, "return_model_path", lambda: tmp_path)
    monkeypatch.setattr(round32_data, "prepare_data_round32", prepare)
    monkeypatch.setattr(round32_training, "train_round32_artifact", lambda *a, **k: pytest.fail("fit запрещён"))
    monkeypatch.setattr(sys, "argv", ["train", "round32"])
    with pytest.raises(ValueError, match="Неполный FWM"):
        cli.main()


@pytest.mark.parametrize("arguments", [
    ["round32", "--phi", "45", "45"],
    ["round32", "--phi", "45", "90", "--output", "one.joblib"],
    ["round32", "--phi", "30"],
    ["rect1el", "--phi", "45"],
])
def test_invalid_separate_model_arguments_are_rejected(monkeypatch, arguments):
    from antarray.ml import pipeline_launch_and_save_model as cli
    monkeypatch.setattr(sys, "argv", ["train", *arguments])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


@pytest.mark.parametrize("phi", [0.0, 45.0, 90.0])
def test_model_path_selected_by_phi_and_explicit_path_has_priority(phi):
    assert resolve_model_path(phi).name == default_model_filename(settings_for_cut(phi))
    assert resolve_model_path(phi, "custom.joblib").name == "custom.joblib"


def test_unsupported_automatic_model_phi_is_rejected():
    with pytest.raises(ValueError, match="Автовыбор"):
        resolve_model_path(30)


@pytest.mark.parametrize("phi,explicit_model", [(0.0, None), (45.0, None), (90.0, None), (45.0, "custom45.joblib")])
def test_inference_auto_dispatch_without_reference(monkeypatch, phi, explicit_model):
    from antarray.ml.round32 import round32_inference as inference
    from types import SimpleNamespace
    import matplotlib.pyplot as plt

    calls = []
    theta = settings_for_cut(phi).theta_grid
    prediction = SimpleNamespace(
        theta_deg=theta, analytical_db=analytical_pattern_db(theta),
        corrected_db=analytical_pattern_db(theta),
    )

    def corrector(path):
        calls.append(path)
        return SimpleNamespace(
            settings=settings_for_cut(phi),
            predict_from_tsv=lambda tsv, *, phi_cut_deg: {1: prediction} if phi_cut_deg == phi else pytest.fail("неверное phi"),
        )

    monkeypatch.setattr(inference, "Round32PatternCorrector", corrector)
    monkeypatch.setattr(inference, "DEFAULT_MODEL", None)
    monkeypatch.setattr(inference, "DEFAULT_FWM_ELEMENT", 9)
    monkeypatch.setattr(inference, "load_array_geometry", lambda *a: SimpleNamespace(xy_m=np.zeros((32, 2))))
    monkeypatch.setattr(plt, "show", lambda: None)
    arguments = ["infer", "--phi", str(phi), "--element", "1", "--no-fwm"]
    if explicit_model:
        arguments += ["--model", explicit_model]
    monkeypatch.setattr(sys, "argv", arguments)
    try:
        inference.main()
        expected = explicit_model or default_model_filename(settings_for_cut(phi))
        assert calls[0].name == expected
    finally:
        plt.close("all")


def test_explicit_wrong_model_phi_is_rejected_before_prediction(monkeypatch, capsys):
    from antarray.ml.round32 import round32_inference as inference
    from types import SimpleNamespace

    monkeypatch.setattr(inference, "Round32PatternCorrector", lambda *a: SimpleNamespace(
        settings=settings_for_cut(0),
        predict_from_tsv=lambda *a, **kw: pytest.fail("прогноз запрещён для другого phi"),
    ))
    monkeypatch.setattr(sys, "argv", ["infer", "--phi", "45", "--model", "phi0.joblib", "--no-fwm"])
    with pytest.raises(SystemExit) as error:
        inference.main()
    assert error.value.code == 2
    assert "запрошено phi=45" in capsys.readouterr().err


def test_training_metrics_find_single_worst_angle_and_curve():
    theta = np.array([-90.0, 0.0, 90.0])
    reference = np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 0.0]])
    predicted = np.zeros_like(reference)
    metrics = round32_training._metrics(
        theta, reference, predicted, curve_ids=[("seed09", 17, 45.0), ("seed10", 1, 90.0)],
    )
    assert metrics["max_abs_error_db"] == pytest.approx(6.0)
    assert metrics["mae_curve_max_db"] == pytest.approx(2.0)
    assert metrics["worst_case"] == {
        "theta_deg": 90.0, "absolute_error_db": 6.0,
        "reference_db": -34.0, "predicted_db": -40.0,
        "config_id": "seed09", "element_id": 17, "phi_cut_deg": 45.0,
    }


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
        "infer", "--model", "fake.joblib", "--tsv", str(tsv), "--element", "1", "--phi", "0",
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
        assert "Макс. |Δ|=" in output and "theta=" in output
        assert label in plt.gca().texts[0].get_text()
        assert any("Макс. |Δ|=" in line.get_label() for line in plt.gca().lines)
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
    monkeypatch.setattr(sys, "argv", ["infer", "--model", "fake.joblib", "--tsv", str(tsv), "--element", "1", "--phi", "0", "--fwm-txt", str(fwm)])
    with pytest.raises(ValueError, match="соответствующий TSV"):
        inference.main()
